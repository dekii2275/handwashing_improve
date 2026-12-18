"""Step 4 feature-engineering ablation on WiLoR baseline.

Implements integrations/wilor/FEATURE_PROTOCOL.md:
  prepare  - shared window set U, input hashes
  restore  - restore completed runs from a checkpoint ZIP
  train    - fixed paper-best CNN for one feature variant and a subset of seeds
  evaluate - validation-only variant selection, test scoring + bootstrap CI (F1-F3),
             and Step 7 post-processing (Online/Offline) on base vs best_feature.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from integrations.wilor.policy_grid import (
    SEEDS,
    atomic_json,
    bootstrap,
    configuration,
    confusion,
    pct,
    scores,
    universe_ends,
)
from integrations.wilor.postprocess import (
    OFFLINE_CANDIDATES,
    ONLINE_CANDIDATES,
    apply_postprocess,
    candidate_id,
    contiguous_segments,
    estimate_train_transition,
    mean_transitions_per_video,
    per_class_f1,
    select_best,
)
from reproduction.common import LANDMARK_DIR, NUM_CLASSES, ROOT, load_split, sha256_file
from reproduction.data import (
    DIST_PAIRS,
    HAND_BONES,
    SplitData,
    impute,
    norm_loc,
)
from reproduction.train import get_device, run_id, train_one

PROTOCOL = Path(__file__).with_name("FEATURE_PROTOCOL.md")
VARIANTS = ("base", "base_vel", "base_inter", "base_vel_inter", "geom_full")
VARIANT_LABELS = {
    "base": "norm_loc gốc (126d)",
    "base_vel": "norm_loc + vận tốc Δx (240d)",
    "base_inter": "norm_loc + tương tác 2 tay + cờ (148d)",
    "base_vel_inter": "norm_loc + Δx + tương tác 2 tay + Δtương tác + cờ (290d)",
    "geom_full": "norm_loc + bones + dist + Δx + tương tác 2 tay + cờ (418d)",
}
PALM_IDX = (0, 5, 9, 13, 17)
TIP_IDX = (4, 8, 12, 16, 20)


# --------------------------------------------------------------------------- feature extraction


def _impute_per_hand(arr, observed):
    """Linearly interpolate interior missing frames per hand (matches baseline policy)."""
    out = arr.astype(np.float32, copy=True)
    n = len(out)
    t = np.arange(n)
    flat = out.reshape(n, 2, -1)
    dim = flat.shape[2]
    for h in range(2):
        valid = observed[:, h]
        if valid.sum() < 2 or valid.all():
            continue
        first, last = np.flatnonzero(valid)[[0, -1]]
        gap = (~valid) & (t > first) & (t < last)
        if not gap.any():
            continue
        for j in range(dim):
            flat[gap, h, j] = np.interp(t[gap], t[valid], flat[valid, h, j])
    return flat.reshape(out.shape)


def _hand_velocity(hand_feats, presence):
    """1st-order temporal diff per hand; zero unless both t and t-1 have that hand."""
    n = len(hand_feats)
    vel = np.zeros_like(hand_feats, dtype=np.float32)
    if n < 2:
        return vel
    both_t = (presence[1:] > 0) & (presence[:-1] > 0)
    vel[1:] = (hand_feats[1:] - hand_feats[:-1]) * both_t[:, :, None].astype(np.float32)
    return vel


def _pair_velocity(pair_feats, both_present):
    n = len(pair_feats)
    vel = np.zeros_like(pair_feats, dtype=np.float32)
    if n < 2:
        return vel
    valid = both_present[1:] & both_present[:-1]
    vel[1:] = (pair_feats[1:] - pair_feats[:-1]) * valid[:, None].astype(np.float32)
    return vel


def _bbox_iou(box_l, box_r):
    ix1 = np.maximum(box_l[:, 0], box_r[:, 0])
    iy1 = np.maximum(box_l[:, 1], box_r[:, 1])
    ix2 = np.minimum(box_l[:, 2], box_r[:, 2])
    iy2 = np.minimum(box_l[:, 3], box_r[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_l = np.maximum(0.0, box_l[:, 2] - box_l[:, 0]) * np.maximum(0.0, box_l[:, 3] - box_l[:, 1])
    area_r = np.maximum(0.0, box_r[:, 2] - box_r[:, 0]) * np.maximum(0.0, box_r[:, 3] - box_r[:, 1])
    union = area_l + area_r - inter
    return np.where(union > 1e-8, inter / np.where(union > 1e-8, union, 1.0), 0.0).astype(
        np.float32
    )


def _inter_hand_features(k2d_imp, bbox_imp, image_wh, presence):
    """22-dim 2D inter-hand spatial interaction features (zero when <2 hands)."""
    w, h = float(image_wh[0]), float(image_wh[1])
    scale = np.array([max(w, 1.0), max(h, 1.0)], dtype=np.float32)
    k2 = k2d_imp.astype(np.float32) / scale[None, None, None, :]

    palm_l = k2[:, 0, PALM_IDX, :].mean(axis=1)  # (N, 2)
    palm_r = k2[:, 1, PALM_IDX, :].mean(axis=1)
    d_palm = palm_r - palm_l
    dist_palm = np.linalg.norm(d_palm, axis=1, keepdims=True)

    wrist_l = k2[:, 0, 0, :]
    wrist_r = k2[:, 1, 0, :]
    d_wrist = wrist_r - wrist_l
    dist_wrist = np.linalg.norm(d_wrist, axis=1, keepdims=True)

    tips_l = k2[:, 0, TIP_IDX, :]  # (N, 5, 2)
    tips_r = k2[:, 1, TIP_IDX, :]  # (N, 5, 2)
    tip_l_to_palm_r = np.linalg.norm(tips_l - palm_r[:, None, :], axis=2)  # (N, 5)
    tip_r_to_palm_l = np.linalg.norm(tips_r - palm_l[:, None, :], axis=2)  # (N, 5)
    tip_to_tip = np.linalg.norm(tips_r - tips_l, axis=2)  # (N, 5)

    iou = _bbox_iou(bbox_imp[:, 0, :], bbox_imp[:, 1, :])[:, None]  # (N, 1)

    feats = np.concatenate(
        [d_palm, dist_palm, d_wrist, dist_wrist, tip_l_to_palm_r, tip_r_to_palm_l, tip_to_tip, iou],
        axis=1,
    ).astype(np.float32)
    both = (presence[:, 0] > 0) & (presence[:, 1] > 0)
    feats *= both[:, None].astype(np.float32)
    return feats, both


def build_video_features(npz_data, variant):
    """Compute (features, presence_after_impute, labels) for one WiLoR video NPZ."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown feature variant: {variant}")
    coords_raw = np.asarray(npz_data["coords"], dtype=np.float32)
    pres_raw = np.asarray(npz_data["presence"], dtype=np.uint8)
    labels = np.asarray(npz_data["labels"], dtype=np.int64)
    observed = pres_raw > 0

    coords, pres, flags = impute(coords_raw, pres_raw, policy="baseline")
    pres_f = pres.astype(np.float32)
    nl = norm_loc(coords, pres_f)  # (N, 2, 21, 3)

    if variant == "base":
        return np.ascontiguousarray(nl.reshape(len(coords), -1), dtype=np.float32), pres, labels

    # Drop the 6 always-zero wrist coordinates (joint 0 of Left and Right) -> (N, 2, 60)
    nl_no_wrist = nl[:, :, 1:, :].reshape(len(coords), 2, 60)
    nl_flat = nl_no_wrist.reshape(len(coords), 120)

    if variant == "base_vel":
        vel = _hand_velocity(nl_no_wrist, pres).reshape(len(coords), 120)
        out = np.concatenate([nl_flat, vel], axis=1)
        return np.ascontiguousarray(out, dtype=np.float32), pres, labels

    # Variants needing inter-hand 2D features + flags
    k2d_imp = _impute_per_hand(
        np.asarray(npz_data["keypoints_2d_pixels"], dtype=np.float32), observed
    )
    bbox_imp = _impute_per_hand(np.asarray(npz_data["bbox_xyxy"], dtype=np.float32), observed)
    image_wh = np.asarray(npz_data["image_size_wh"], dtype=np.float32)
    inter, both = _inter_hand_features(k2d_imp, bbox_imp, image_wh, pres)

    conf = np.asarray(npz_data["confidence"], dtype=np.float32) * observed.astype(np.float32)
    obs_flags = np.concatenate(
        [observed.astype(np.float32), flags.astype(np.float32), conf], axis=1
    )  # (N, 6)

    if variant == "base_inter":
        out = np.concatenate([nl_flat, inter, obs_flags], axis=1)
        return np.ascontiguousarray(out, dtype=np.float32), pres, labels

    vel = _hand_velocity(nl_no_wrist, pres).reshape(len(coords), 120)
    if variant == "base_vel_inter":
        d_inter = _pair_velocity(inter, both)
        out = np.concatenate([nl_flat, vel, inter, d_inter, obs_flags], axis=1)
        return np.ascontiguousarray(out, dtype=np.float32), pres, labels

    # geom_full: norm_loc(120) + bones(120) + distances(30) + vel(120) + inter(22) + flags(6) = 418
    h = coords.reshape(len(coords), 2, 21, 3)
    bones = np.stack([h[:, :, b] - h[:, :, a] for a, b in HAND_BONES], axis=2)
    bones = (bones * pres_f[:, :, None, None]).reshape(len(coords), 120)
    dists = np.stack(
        [np.linalg.norm(h[:, :, b] - h[:, :, a], axis=-1) for a, b in DIST_PAIRS], axis=2
    )
    dists = (dists * pres_f[:, :, None]).reshape(len(coords), 30)
    out = np.concatenate([nl_flat, bones, dists, vel, inter, obs_flags], axis=1)
    return np.ascontiguousarray(out, dtype=np.float32), pres, labels


def load_feature_dataset(wilor_cache, split, variant):
    """Load all 212 WiLoR videos with the requested feature variant; fit scaler on train only."""
    from sklearn.preprocessing import StandardScaler

    raw = {}
    for part in ("train", "val", "test"):
        stems, feats, pres_list, labs = [], [], [], []
        for rec in split[part]:
            stem = rec["video_stem"]
            with np.load(Path(wilor_cache) / f"{stem}.npz", allow_pickle=False) as d:
                x, p, y = build_video_features(d, variant)
            stems.append(stem)
            feats.append(x)
            pres_list.append(p)
            labs.append(y)
        raw[part] = SplitData(stems, feats, pres_list, labs)

    scaler = StandardScaler().fit(np.concatenate(raw["train"].frames))
    for part in raw.values():
        part.frames = [scaler.transform(x).astype(np.float32) for x in part.frames]
    return raw, scaler


# --------------------------------------------------------------------------- CLI phases


def variant_dir(out, variant):
    return Path(out) / "runs" / variant


def prepare(args):
    split = load_split()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    universe = {}
    for part in ("val", "test"):
        videos, frames, labels = [], [], []
        for rec in split[part]:
            stem = rec["video_stem"]
            with np.load(Path(args.wilor_cache) / f"{stem}.npz", allow_pickle=False) as d:
                y = d["labels"].astype(np.int64)
            ends = universe_ends(y)
            videos.extend([stem] * len(ends))
            frames.append(ends)
            labels.append(y[ends])
        universe[f"{part}_video"] = np.asarray(videos)
        universe[f"{part}_frame"] = np.concatenate(frames)
        universe[f"{part}_y"] = np.concatenate(labels)

    u_dir = out / "universe"
    u_dir.mkdir(exist_ok=True)
    for k, arr in universe.items():
        np.save(u_dir / f"{k}.npy", arr)

    inputs = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "feature_ablation_sha256": sha256_file(Path(__file__)),
        "postprocess_sha256": sha256_file(Path(__file__).with_name("postprocess.py")),
        "wilor_manifest_sha256": sha256_file(Path(args.wilor_cache) / "manifest.json"),
        "split_sha256": sha256_file(ROOT / "data/split_info.json"),
    }
    inp_dir = out / "feature_inputs"
    inp_dir.mkdir(exist_ok=True)
    atomic_json(inp_dir / "manifest.json", inputs)
    print(
        f"Prepared U: val={len(universe['val_y'])}, test={len(universe['test_y'])}, "
        f"protocol={inputs['protocol_sha256'][:16]}",
        flush=True,
    )


def restore(args):
    from integrations.wilor.kaggle_runtime import restore_training

    restore_training(args.archive, args.out, Path(args.out) / "feature_inputs", ROOT)
    done = len(list(Path(args.out).glob("runs/*/*/done.json")))
    print(f"Khôi phục xong: {done} lượt train đã hoàn tất", flush=True)


def train(args):
    from integrations.wilor.kaggle_runtime import save_training

    out = Path(args.out)
    split = load_split()
    seeds = args.seeds or list(SEEDS)
    epochs = args.epochs or 100
    device = get_device(allow_cpu=args.allow_cpu)
    data, _ = load_feature_dataset(args.wilor_cache, split, args.variant)
    directory = variant_dir(out, args.variant)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = out / "feature_inputs"
    for seed in seeds:
        cfg = configuration("baseline", seed, epochs)
        cfg["feature_variant"] = args.variant
        train_one(cfg, data, directory, device, amp=False, evaluate_test=True)
        if args.archive:
            save_training(out, args.archive, inputs, ROOT)


def _load_variant_probs(out, universe, variant, part, epochs=100):
    videos = universe[f"{part}_video"]
    frames = universe[f"{part}_frame"]
    y = universe[f"{part}_y"]
    keys = {(v, int(f)): i for i, (v, f) in enumerate(zip(videos, frames))}
    probs_by_seed = {}
    cov_ref = None
    for seed in SEEDS:
        cfg = configuration("baseline", seed, epochs)
        path = variant_dir(out, variant) / run_id(cfg) / f"probs_{part}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing run: {path}")
        with np.load(path, allow_pickle=False) as d:
            prob = d["prob"].astype(np.float64)
            video, frame, label = d["video"].astype(str), d["frame"].astype(int), d["y"]
        full = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
        cov = np.zeros(len(y), dtype=bool)
        idx = np.fromiter((keys[(v, f)] for v, f in zip(video, frame)), np.int64)
        if not np.array_equal(y[idx], label):
            raise ValueError(f"Label mismatch against U: {path}")
        full[idx] = prob
        cov[idx] = True
        cov_ref = cov if cov_ref is None else cov_ref
        probs_by_seed[seed] = full
    return probs_by_seed, cov_ref


def _raw_preds(probs_by_seed, covered):
    return {
        s: np.where(covered, probs_by_seed[s].argmax(axis=1), -1).astype(np.int64) for s in SEEDS
    }


def _score_seed_preds(y, videos, preds_by_seed):
    accs, f1s, pc_f1s, trans = [], [], [], []
    for s in SEEDS:
        mat = confusion(y, preds_by_seed[s])
        acc, f1 = scores(mat)
        accs.append(float(acc))
        f1s.append(float(f1))
        pc_f1s.append(per_class_f1(mat))
        trans.append(mean_transitions_per_video(videos, preds_by_seed[s]))
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s, ddof=1)),
        "per_seed_accuracy": accs,
        "per_seed_macro_f1": f1s,
        "per_class_f1_mean": np.mean(pc_f1s, axis=0).tolist(),
        "mean_transitions_per_video": float(np.mean(trans)),
    }


def _select_postprocess(val_probs, val_cov, val_videos, val_frames, val_y, log_train_trans):
    segs = contiguous_segments(val_videos, val_frames, val_cov)
    best = {}
    for branch, cands in (("online", ONLINE_CANDIDATES), ("offline", OFFLINE_CANDIDATES)):
        recs = []
        for method, params in cands:
            preds = {
                s: apply_postprocess(val_probs[s], val_cov, segs, method, params, log_train_trans)
                for s in SEEDS
            }
            st = _score_seed_preds(val_y, val_videos, preds)
            recs.append(
                {
                    "id": candidate_id(method, params),
                    "method": method,
                    "params": params,
                    "val": {"strict": st},
                    "preds": preds,
                }
            )
        chosen = select_best(recs)
        best[branch] = chosen
    return best


def evaluate(args):
    out = Path(args.out)
    epochs = args.epochs or 100
    u_dir = out / "universe"
    universe = {
        k: np.load(u_dir / f"{k}.npy", allow_pickle=False)
        for k in ("val_video", "val_frame", "val_y", "test_video", "test_frame", "test_y")
    }
    inputs = json.loads((out / "feature_inputs/manifest.json").read_text(encoding="utf-8"))
    report_dir = out / "report"
    report_dir.mkdir(exist_ok=True)

    # 1. Validation-only selection across all 5 variants
    val_videos, val_frames, val_y = universe["val_video"], universe["val_frame"], universe["val_y"]
    val_probs_all, val_preds_all, val_scores = {}, {}, {}
    val_cov = None
    for v in VARIANTS:
        probs, cov = _load_variant_probs(out, universe, v, "val", epochs)
        val_probs_all[v] = probs
        val_cov = cov if val_cov is None else val_cov
        preds = _raw_preds(probs, cov)
        val_preds_all[v] = preds
        val_scores[v] = _score_seed_preds(val_y, val_videos, preds)

    best_variant = max(
        VARIANTS,
        key=lambda v: (val_scores[v]["macro_f1_mean"], val_scores[v]["accuracy_mean"]),
    )

    # Also select Step 7 post-processing strictly on validation for base and best_variant
    split = load_split()
    _, log_train_trans, _ = estimate_train_transition(args.landmarks, split)
    pp_selected = {}
    for key in dict.fromkeys(("base", best_variant)):
        pp_selected[key] = _select_postprocess(
            val_probs_all[key], val_cov, val_videos, val_frames, val_y, log_train_trans
        )

    selection = {
        "protocol_sha256": inputs["protocol_sha256"],
        "rule": "highest mean validation strict macro-F1 (5 seeds)",
        "best_variant": best_variant,
        "validation_strict_macro_f1": {v: val_scores[v]["macro_f1_mean"] for v in VARIANTS},
        "postprocess_selection": {
            k: {
                br: {
                    "id": pp_selected[k][br]["id"],
                    "method": pp_selected[k][br]["method"],
                    "params": pp_selected[k][br]["params"],
                    "val_strict_macro_f1": pp_selected[k][br]["val"]["strict"]["macro_f1_mean"],
                }
                for br in ("online", "offline")
            }
            for k in pp_selected
        },
        "test_metrics_computed_before_selection": False,
    }
    atomic_json(report_dir / "selection.json", selection)

    # 2. Now evaluate all 5 variants on TEST
    test_videos = universe["test_video"]
    test_frames = universe["test_frame"]
    test_y = universe["test_y"]
    test_probs_all, test_preds_all, test_scores = {}, {}, {}
    test_cov = None
    for v in VARIANTS:
        probs, cov = _load_variant_probs(out, universe, v, "test", epochs)
        test_probs_all[v] = probs
        test_cov = cov if test_cov is None else test_cov
        preds = _raw_preds(probs, cov)
        test_preds_all[v] = preds
        test_scores[v] = _score_seed_preds(test_y, test_videos, preds)

    # Apply selected post-processing on TEST for base and best_variant
    test_segs = contiguous_segments(test_videos, test_frames, test_cov)
    pp_test_preds = {}
    pp_test_scores = {}
    for key in dict.fromkeys(("base", best_variant)):
        pp_test_preds[key] = {}
        pp_test_scores[key] = {}
        for br in ("online", "offline"):
            chosen = pp_selected[key][br]
            preds = {
                s: apply_postprocess(
                    test_probs_all[key][s],
                    test_cov,
                    test_segs,
                    chosen["method"],
                    chosen["params"],
                    log_train_trans,
                )
                for s in SEEDS
            }
            pp_test_preds[key][br] = preds
            pp_test_scores[key][br] = _score_seed_preds(test_y, test_videos, preds)

    # Confirmatory bootstrap comparisons F1, F2, F3
    confirmatory = {}
    for code, label, b_test, a_test, b_val, a_val in (
        (
            "F1",
            f"{best_variant} (Raw) − base (Raw)",
            test_preds_all[best_variant],
            test_preds_all["base"],
            val_preds_all[best_variant],
            val_preds_all["base"],
        ),
        (
            "F2",
            f"{best_variant} + Offline − base + Offline",
            pp_test_preds[best_variant]["offline"],
            pp_test_preds["base"]["offline"],
            pp_selected[best_variant]["offline"]["preds"],
            pp_selected["base"]["offline"]["preds"],
        ),
        (
            "F3",
            f"{best_variant} + Offline − base (Raw)",
            pp_test_preds[best_variant]["offline"],
            test_preds_all["base"],
            pp_selected[best_variant]["offline"]["preds"],
            val_preds_all["base"],
        ),
    ):
        stats = bootstrap(
            test_videos,
            test_y,
            [b_test[s] for s in SEEDS],
            [a_test[s] for s in SEEDS],
            repeats=args.repeats,
            seed=2026,
        )
        val_diff = float(
            np.mean(
                [
                    scores(confusion(val_y, b_val[s]))[1] - scores(confusion(val_y, a_val[s]))[1]
                    for s in SEEDS
                ]
            )
        )
        supported = (
            stats["point_diff_macro_f1"] > 0 and stats["ci95_macro_f1"][0] > 0 and val_diff > 0
        )
        confirmatory[code] = {
            "label": label,
            **stats,
            "val_diff_macro_f1": val_diff,
            "supported": bool(supported),
        }

    # Descriptive 5-seed ensemble for best_variant
    ens_prob = np.mean([test_probs_all[best_variant][s] for s in SEEDS], axis=0)
    ens_raw = np.where(test_cov, ens_prob.argmax(axis=1), -1)
    ens_off = apply_postprocess(
        ens_prob,
        test_cov,
        test_segs,
        pp_selected[best_variant]["offline"]["method"],
        pp_selected[best_variant]["offline"]["params"],
        log_train_trans,
    )
    ens_raw_acc, ens_raw_f1 = scores(confusion(test_y, ens_raw))
    ens_off_acc, ens_off_f1 = scores(confusion(test_y, ens_off))

    results = {
        "protocol_sha256": inputs["protocol_sha256"],
        "inputs": inputs,
        "universe": {"val": int(len(val_y)), "test": int(len(test_y))},
        "coverage": {"val": float(val_cov.mean()), "test": float(test_cov.mean())},
        "selection": selection,
        "validation": val_scores,
        "test": test_scores,
        "postprocess_test": pp_test_scores,
        "confirmatory": confirmatory,
        "descriptive_ensemble_best_variant": {
            "raw": {"accuracy": float(ens_raw_acc), "macro_f1": float(ens_raw_f1)},
            "offline": {"accuracy": float(ens_off_acc), "macro_f1": float(ens_off_f1)},
        },
    }
    atomic_json(report_dir / "results.json", results)
    write_csv(report_dir / "variants.csv", val_scores, test_scores)
    write_report(report_dir / "REPORT.md", results)
    print((report_dir / "REPORT.md").read_text(encoding="utf-8"), flush=True)
    if args.archive:
        from integrations.wilor.kaggle_runtime import save_training

        save_training(out, args.archive, out / "feature_inputs", ROOT)


def write_csv(path, val_scores, test_scores):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant",
                "val_acc_mean",
                "val_acc_std",
                "val_f1_mean",
                "val_f1_std",
                "test_acc_mean",
                "test_acc_std",
                "test_f1_mean",
                "test_f1_std",
            ]
        )
        for v in VARIANTS:
            vs, ts = val_scores[v], test_scores[v]
            w.writerow(
                [
                    v,
                    f"{vs['accuracy_mean']:.6f}",
                    f"{vs['accuracy_std']:.6f}",
                    f"{vs['macro_f1_mean']:.6f}",
                    f"{vs['macro_f1_std']:.6f}",
                    f"{ts['accuracy_mean']:.6f}",
                    f"{ts['accuracy_std']:.6f}",
                    f"{ts['macro_f1_mean']:.6f}",
                    f"{ts['macro_f1_std']:.6f}",
                ]
            )


def write_report(path, results):
    sel = results["selection"]
    best = sel["best_variant"]
    lines = [
        "# Tối ưu đặc trưng đầu vào (Bước 4) trên `wilor__baseline`",
        "",
        f"Giao thức `FEATURE_PROTOCOL.md`, SHA-256 `{results['protocol_sha256'][:16]}…`. "
        "Cố định `PaperCNN`, nội suy `baseline`, 5 seed; chấm trên tập chung `U` "
        f"({results['universe']['val']} val, {results['universe']['test']} test, "
        f"độ phủ {results['coverage']['test']:.1%}).",
        "",
        "## 1. Bảng ablation 5 biến thể đặc trưng (Raw CNN, quy tắc Nghiêm)",
        "",
        "| Biến thể | Mô tả | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for v in VARIANTS:
        vs, ts = results["validation"][v], results["test"][v]
        mark = " **(chọn)**" if v == best else ""
        lines.append(
            f"| `{v}`{mark} | {VARIANT_LABELS[v]} | "
            f"{pct(vs['accuracy_mean'], vs['accuracy_std'])} | "
            f"{pct(vs['macro_f1_mean'], vs['macro_f1_std'])} | "
            f"{pct(ts['accuracy_mean'], ts['accuracy_std'])} | "
            f"{pct(ts['macro_f1_mean'], ts['macro_f1_std'])} |"
        )

    lines += [
        "",
        f"## 2. Kết hợp Bước 4 (`{best}`) + Bước 7 (Hậu xử lý chọn trên validation)",
        "",
        "| Cấu hình | Hậu xử lý chọn | Test Acc (%) | Test Macro-F1 (%) | Đổi nhãn / video |",
        "|---|---|---:|---:|---:|",
    ]
    for key in dict.fromkeys(("base", best)):
        ts_raw = results["test"][key]
        lines.append(
            f"| `{key}` (Raw) | — | {pct(ts_raw['accuracy_mean'], ts_raw['accuracy_std'])} | "
            f"{pct(ts_raw['macro_f1_mean'], ts_raw['macro_f1_std'])} | "
            f"{ts_raw['mean_transitions_per_video']:.1f} |"
        )
        for br, br_label in (("online", "Online"), ("offline", "Offline")):
            chosen_id = sel["postprocess_selection"][key][br]["id"]
            st = results["postprocess_test"][key][br]
            lines.append(
                f"| `{key}` + {br_label} | `{chosen_id}` | "
                f"{pct(st['accuracy_mean'], st['accuracy_std'])} | "
                f"{pct(st['macro_f1_mean'], st['macro_f1_std'])} | "
                f"{st['mean_transitions_per_video']:.1f} |"
            )

    lines += [
        "",
        "## 3. So sánh khẳng định trên test (bootstrap 10.000 lần theo video)",
        "",
        "| Mã | So sánh | Δ Macro-F1 test | CI95 (video) | Δ Acc test | Δ Macro-F1 val | Video tốt / kém | Kết luận |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for code in ("F1", "F2", "F3"):
        c = results["confirmatory"][code]
        verdict = "**ủng hộ**" if c["supported"] else "chưa đủ bằng chứng"
        lines.append(
            f"| {code} | {c['label']} | {100 * c['point_diff_macro_f1']:+.2f} | "
            f"[{100 * c['ci95_macro_f1'][0]:+.2f}; {100 * c['ci95_macro_f1'][1]:+.2f}] | "
            f"{100 * c['point_diff_accuracy']:+.2f} | {100 * c['val_diff_macro_f1']:+.2f} | "
            f"{c['videos_better']} / {c['videos_worse']} (trên {c['videos']}) | {verdict} |"
        )

    lines += [
        "",
        "## 4. F1 theo từng lớp trên test (trung bình 5 seed, %)",
        "",
        "| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, vals in (
        ("`base` (Raw)", results["test"]["base"]["per_class_f1_mean"]),
        (f"`{best}` (Raw)", results["test"][best]["per_class_f1_mean"]),
        (f"`{best}` + Offline", results["postprocess_test"][best]["offline"]["per_class_f1_mean"]),
    ):
        lines.append("| " + label + " | " + " | ".join(f"{100 * v:.2f}" for v in vals) + " |")

    ens = results["descriptive_ensemble_best_variant"]
    lines += [
        "",
        f"## 5. Tham khảo (mô tả): Ensemble 5 seed của `{best}` trên test",
        "",
        f"- Raw Ensemble: **{100 * ens['raw']['accuracy']:.2f}%** Acc / **{100 * ens['raw']['macro_f1']:.2f}%** Macro-F1",
        f"- Offline Ensemble: **{100 * ens['offline']['accuracy']:.2f}%** Acc / **{100 * ens['offline']['macro_f1']:.2f}%** Macro-F1",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("prepare", "restore", "train", "evaluate"), required=True
    )
    parser.add_argument("--wilor-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, default=LANDMARK_DIR)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=10000)
    parser.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        prepare(args)
    elif args.phase == "restore":
        if not args.archive:
            parser.error("restore needs --archive")
        restore(args)
    elif args.phase == "train":
        if not args.variant:
            parser.error("train needs --variant")
        train(args)
    elif args.phase == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()

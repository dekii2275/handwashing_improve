"""Step 6 temporal architecture & augmentation ablation on WiLoR base_vel_inter.

Implements integrations/wilor/ARCH_PROTOCOL.md:
  prepare  - shared window set U, input hashes
  restore  - restore completed runs from a checkpoint ZIP
  train    - train one architecture config for a subset of seeds (with exact mirror aug)
  evaluate - validation-only selection, test scoring + Step 7 post-processing + A1-A4 CI95.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from integrations.wilor.feature_ablation import (
    _raw_preds,
    _score_seed_preds,
    _select_postprocess,
    load_feature_dataset,
)
from integrations.wilor.policy_grid import (
    SEEDS,
    atomic_json,
    bootstrap,
    confusion,
    pct,
    scores,
    universe_ends,
)
from integrations.wilor.postprocess import (
    apply_postprocess,
    contiguous_segments,
    estimate_train_transition,
)
from reproduction.common import LANDMARK_DIR, NUM_CLASSES, ROOT, load_split, sha256_file
from reproduction.train import get_device, metrics, predict, set_seed, write_json

PROTOCOL = Path(__file__).with_name("ARCH_PROTOCOL.md")
FEATURE_VARIANT = "base_vel_inter"
T = 48
ARCHS = ("cnn_base", "cnn_reg", "tcn_reg", "bigru_reg", "tcn_bigru_reg")
ARCH_LABELS = {
    "cnn_base": "PaperCNN gốc (Adam, không Aug)",
    "cnn_reg": "PaperCNN + Aug + AdamW/Cosine/LS",
    "tcn_reg": "Dilated TCN (4 blk, RF=61) + Attn + Reg",
    "bigru_reg": "BiGRU 2 lớp + Attn & Last + Reg",
    "tcn_bigru_reg": "Hybrid TCN-BiGRU + Attn & Last + Reg",
}


# --------------------------------------------------------------------------- exact mirror aug


def base_vel_inter_mirror_spec():
    """Exact permutation & sign flips for horizontally mirroring base_vel_inter (290d).

    Layout of base_vel_inter (290):
      [0:120]   nl_no_wrist: Left [0:60], Right [60:120] (20 joints x XYZ)
      [120:240] vel:         Left [120:180], Right [180:240]
      [240:262] inter (22):  d_palm(3), d_wrist(3), tipL->palmR(5), tipR->palmL(5), tip2tip(5), iou(1)
      [262:284] d_inter(22): temporal diff of inter
      [284:290] flags (6):   obs(L,R), imp(L,R), conf(L,R)
    """
    perm = np.arange(290, dtype=np.int64)
    sign = np.ones(290, dtype=np.float32)

    # Swap Left <-> Right for 3D pose [0:120] and velocity [120:240], negate X (every 3rd)
    for base in (0, 120):
        perm[base : base + 60] = np.arange(base + 60, base + 120)
        perm[base + 60 : base + 120] = np.arange(base, base + 60)
        sign[base : base + 120 : 3] = -1.0

    # Inter-hand (22d) and its velocity (22d):
    # d_palm_x (+1), d_palm_y (-1), dist_palm (+1), d_wrist_x (+1), d_wrist_y (-1), dist_wrist (+1),
    # swap tip_L->palm_R [6:11] <-> tip_R->palm_L [11:16], tip_to_tip (+1), iou (+1).
    for base in (240, 262):
        sign[base + 1] = -1.0  # d_palm_y
        sign[base + 4] = -1.0  # d_wrist_y
        perm[base + 6 : base + 11] = np.arange(base + 11, base + 16)
        perm[base + 11 : base + 16] = np.arange(base + 6, base + 11)

    # Flags: swap (L, R) pairs for observed, imputed, confidence
    for base in (284, 286, 288):
        perm[base], perm[base + 1] = base + 1, base

    return perm, sign


def scaled_mirror_affine(scaler):
    """Affine map (perm, a, b) so x[:, :, perm] * a + b == scale(mirror(unscale(x)))."""
    perm, sign = base_vel_inter_mirror_spec()
    mean = np.asarray(scaler.mean_, dtype=np.float32)
    scale = np.asarray(scaler.scale_, dtype=np.float32)
    safe_scale = np.where(scale > 0, scale, 1.0)
    a = (sign * safe_scale[perm]) / safe_scale
    b = (sign * mean[perm] - mean) / safe_scale
    return perm, a.astype(np.float32), b.astype(np.float32)


# --------------------------------------------------------------------------- models


def build_arch_model(arch_name, input_dim):
    import torch
    from torch import nn

    from reproduction.models import PaperCNN

    if arch_name in ("cnn_base", "cnn_reg"):
        return PaperCNN(input_dim, filters=64, kernel=3, layers=2, pooling="avg")

    class AttentionPool(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

        def forward(self, h):  # h: (B, T, D)
            w = torch.softmax(self.score(h), dim=1)
            return (h * w).sum(dim=1)

    class DilatedResBlock(nn.Module):
        def __init__(self, channels, dilation, dropout=0.25):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            return x + self.net(x)

    class DilatedTCN(nn.Module):
        def __init__(self, in_dim, channels=128, dilations=(1, 2, 4, 8), dropout=0.25):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Conv1d(in_dim, channels, 1),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(*[DilatedResBlock(channels, d, dropout) for d in dilations])
            self.pool = AttentionPool(channels)
            self.head = nn.Sequential(
                nn.Linear(channels, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, NUM_CLASSES)
            )

        def forward(self, x):  # x: (B, T, D)
            h = self.blocks(self.proj(x.transpose(1, 2))).transpose(1, 2)
            return self.head(self.pool(h))

    class BiGRUAttn(nn.Module):
        def __init__(self, in_dim, proj_dim=128, hidden=128, layers=2, dropout=0.25):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(0.2)
            )
            self.rnn = nn.GRU(
                proj_dim,
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            out_dim = hidden * 2
            self.pool = AttentionPool(out_dim)
            self.head = nn.Sequential(
                nn.Linear(out_dim * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, NUM_CLASSES),
            )

        def forward(self, x):
            h, _ = self.rnn(self.proj(x))
            feat = torch.cat([self.pool(h), h[:, -1, :]], dim=1)
            return self.head(feat)

    class TCNBiGRUAttn(nn.Module):
        def __init__(self, in_dim, channels=128, hidden=128, dropout=0.25):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Conv1d(in_dim, channels, 1),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            )
            self.tcn = nn.Sequential(
                DilatedResBlock(channels, 1, dropout),
                DilatedResBlock(channels, 2, dropout),
            )
            self.rnn = nn.GRU(channels, hidden, num_layers=1, batch_first=True, bidirectional=True)
            out_dim = hidden * 2
            self.pool = AttentionPool(out_dim)
            self.head = nn.Sequential(
                nn.Linear(out_dim * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, NUM_CLASSES),
            )

        def forward(self, x):
            h = self.tcn(self.proj(x.transpose(1, 2))).transpose(1, 2)
            h, _ = self.rnn(h)
            feat = torch.cat([self.pool(h), h[:, -1, :]], dim=1)
            return self.head(feat)

    if arch_name == "tcn_reg":
        return DilatedTCN(input_dim)
    if arch_name == "bigru_reg":
        return BiGRUAttn(input_dim)
    if arch_name == "tcn_bigru_reg":
        return TCNBiGRUAttn(input_dim)
    raise ValueError(f"Unknown arch_name: {arch_name}")


# --------------------------------------------------------------------------- training


def arch_run_id(arch_name, seed, epochs=100):
    ep = "" if epochs == 100 else f"_e{epochs}"
    return f"{arch_name}__{FEATURE_VARIANT}_T{T}{ep}__s{seed}"


def arch_dir(out, arch_name):
    return Path(out) / "runs" / arch_name


def train_arch_one(arch_name, seed, datasets, scaler, out_root, device, epochs=100, batch_size=256):
    import torch
    from torch import nn

    from reproduction.data import WindowTensor

    rid = arch_run_id(arch_name, seed, epochs)
    out = Path(out_root) / rid
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    parts = {k: WindowTensor(datasets[k], T, device) for k in ("train", "val", "test")}
    input_dim = parts["train"].frames.shape[1]
    model = build_arch_model(arch_name, input_dim).to(device)
    use_reg = arch_name != "cnn_base"

    if use_reg:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        perm_np, a_np, b_np = scaled_mirror_affine(scaler)
        perm_t = torch.from_numpy(perm_np).to(device)
        a_t = torch.from_numpy(a_np).to(device)
        b_t = torch.from_numpy(b_np).to(device)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = None
        loss_fn = nn.CrossEntropyLoss()
        perm_t = a_t = b_t = None

    cfg = {
        "arch_name": arch_name,
        "feature_variant": FEATURE_VARIANT,
        "T": T,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "use_reg": use_reg,
        "input_dim": int(input_dim),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "device": str(device),
    }
    write_json(out / "config.json", cfg)

    gen = torch.Generator(device=device).manual_seed(seed)
    history = []
    best_f1, best_epoch = -1.0, 0
    best_path = out / "best_model.pt"
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for x, y in parts["train"].batches(batch_size, shuffle=True, generator=gen):
            if use_reg:
                # Exact horizontal mirror on 50% of batch + light Gaussian noise (sigma=0.02)
                flip = torch.rand(len(x), device=device, generator=gen) < 0.5
                if flip.any():
                    x = x.clone()
                    x[flip] = x[flip][:, :, perm_t] * a_t + b_t
                x = x + 0.02 * torch.randn(x.shape, device=device, dtype=x.dtype, generator=gen)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} in {rid}")
            loss.backward()
            if use_reg:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item()) * len(y)
            count += len(y)
        if sched is not None:
            sched.step()

        val_prob = predict(model, parts["val"])
        val_m = metrics(parts["val"].targets.cpu().numpy(), val_prob.argmax(1))
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(count, 1),
                "val_acc": val_m["accuracy"],
                "val_f1": val_m["macro_f1"],
            }
        )
        if val_m["macro_f1"] > best_f1:
            best_f1, best_epoch = val_m["macro_f1"], epoch
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    res = {"best_epoch": best_epoch, "seconds": round(time.time() - t0, 1)}
    for part in ("val", "test"):
        prob = predict(model, parts[part])
        y_np = parts[part].targets.cpu().numpy()
        res[part] = metrics(y_np, prob.argmax(1))
        stems = np.asarray(datasets[part].stems)
        np.savez_compressed(
            out / f"probs_{part}.npz",
            prob=prob.astype(np.float16),
            pred=prob.argmax(1).astype(np.int16),
            video=stems[parts[part].video_index],
            frame=parts[part].local_end.astype(np.int32),
            y=y_np.astype(np.int16),
        )
    write_json(out / "history.json", history, indent=None)
    done = {**cfg, **res}
    write_json(out / "done.json", done)
    print(
        f"[{rid}] best@{best_epoch} val_f1={res['val']['macro_f1']:.4f} "
        f"test_f1={res['test']['macro_f1']:.4f} ({res['seconds']}s)",
        flush=True,
    )
    return done


# --------------------------------------------------------------------------- CLI phases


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
        "arch_ablation_sha256": sha256_file(Path(__file__)),
        "feature_ablation_sha256": sha256_file(Path(__file__).with_name("feature_ablation.py")),
        "postprocess_sha256": sha256_file(Path(__file__).with_name("postprocess.py")),
        "wilor_manifest_sha256": sha256_file(Path(args.wilor_cache) / "manifest.json"),
        "split_sha256": sha256_file(ROOT / "data/split_info.json"),
    }
    inp_dir = out / "arch_inputs"
    inp_dir.mkdir(exist_ok=True)
    atomic_json(inp_dir / "manifest.json", inputs)
    print(
        f"Prepared U: val={len(universe['val_y'])}, test={len(universe['test_y'])}, "
        f"protocol={inputs['protocol_sha256'][:16]}",
        flush=True,
    )


def restore(args):
    from integrations.wilor.kaggle_runtime import restore_training

    restore_training(args.archive, args.out, Path(args.out) / "arch_inputs", ROOT)
    done = len(list(Path(args.out).glob("runs/*/*/done.json")))
    print(f"Khôi phục xong: {done} lượt train đã hoàn tất", flush=True)


def train(args):
    from integrations.wilor.kaggle_runtime import save_training

    out = Path(args.out)
    split = load_split()
    seeds = args.seeds or list(SEEDS)
    epochs = args.epochs or 100
    device = get_device(allow_cpu=args.allow_cpu)
    data, scaler = load_feature_dataset(args.wilor_cache, split, FEATURE_VARIANT)
    directory = arch_dir(out, args.arch)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = out / "arch_inputs"
    for seed in seeds:
        train_arch_one(args.arch, seed, data, scaler, directory, device, epochs=epochs)
        if args.archive:
            save_training(out, args.archive, inputs, ROOT)


def _load_arch_probs(out, universe, arch_name, part, epochs=100):
    videos = universe[f"{part}_video"]
    frames = universe[f"{part}_frame"]
    y = universe[f"{part}_y"]
    keys = {(v, int(f)): i for i, (v, f) in enumerate(zip(videos, frames))}
    probs_by_seed = {}
    cov_ref = None
    for seed in SEEDS:
        path = arch_dir(out, arch_name) / arch_run_id(arch_name, seed, epochs) / f"probs_{part}.npz"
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


def evaluate(args):
    out = Path(args.out)
    epochs = args.epochs or 100
    u_dir = out / "universe"
    universe = {
        k: np.load(u_dir / f"{k}.npy", allow_pickle=False)
        for k in ("val_video", "val_frame", "val_y", "test_video", "test_frame", "test_y")
    }
    inputs = json.loads((out / "arch_inputs/manifest.json").read_text(encoding="utf-8"))
    report_dir = out / "report"
    report_dir.mkdir(exist_ok=True)

    # 1. Validation-only selection across all 5 architectures
    val_videos, val_frames, val_y = universe["val_video"], universe["val_frame"], universe["val_y"]
    val_probs_all, val_preds_all, val_scores = {}, {}, {}
    val_cov = None
    for a in ARCHS:
        probs, cov = _load_arch_probs(out, universe, a, "val", epochs)
        val_probs_all[a] = probs
        val_cov = cov if val_cov is None else val_cov
        preds = _raw_preds(probs, cov)
        val_preds_all[a] = preds
        val_scores[a] = _score_seed_preds(val_y, val_videos, preds)

    best_arch = max(
        ARCHS,
        key=lambda a: (val_scores[a]["macro_f1_mean"], val_scores[a]["accuracy_mean"]),
    )

    split = load_split()
    _, log_train_trans, _ = estimate_train_transition(args.landmarks, split)
    pp_selected = {}
    for key in dict.fromkeys(("cnn_base", best_arch)):
        pp_selected[key] = _select_postprocess(
            val_probs_all[key], val_cov, val_videos, val_frames, val_y, log_train_trans
        )

    selection = {
        "protocol_sha256": inputs["protocol_sha256"],
        "rule": "highest mean validation strict macro-F1 (5 seeds)",
        "best_arch": best_arch,
        "validation_strict_macro_f1": {a: val_scores[a]["macro_f1_mean"] for a in ARCHS},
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

    # 2. Evaluate all 5 architectures on TEST
    test_videos = universe["test_video"]
    test_frames = universe["test_frame"]
    test_y = universe["test_y"]
    test_probs_all, test_preds_all, test_scores = {}, {}, {}
    test_cov = None
    for a in ARCHS:
        probs, cov = _load_arch_probs(out, universe, a, "test", epochs)
        test_probs_all[a] = probs
        test_cov = cov if test_cov is None else test_cov
        preds = _raw_preds(probs, cov)
        test_preds_all[a] = preds
        test_scores[a] = _score_seed_preds(test_y, test_videos, preds)

    test_segs = contiguous_segments(test_videos, test_frames, test_cov)
    pp_test_preds, pp_test_scores = {}, {}
    for key in dict.fromkeys(("cnn_base", best_arch)):
        pp_test_preds[key], pp_test_scores[key] = {}, {}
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

    # Confirmatory bootstrap A1-A4
    confirmatory = {}
    for code, label, b_test, a_test, b_val, a_val in (
        (
            "A1",
            f"{best_arch} (Raw) − cnn_base (Raw)",
            test_preds_all[best_arch],
            test_preds_all["cnn_base"],
            val_preds_all[best_arch],
            val_preds_all["cnn_base"],
        ),
        (
            "A2",
            f"{best_arch} (Raw) − cnn_reg (Raw)",
            test_preds_all[best_arch],
            test_preds_all["cnn_reg"],
            val_preds_all[best_arch],
            val_preds_all["cnn_reg"],
        ),
        (
            "A3",
            f"{best_arch} + Offline − cnn_base + Offline",
            pp_test_preds[best_arch]["offline"],
            pp_test_preds["cnn_base"]["offline"],
            pp_selected[best_arch]["offline"]["preds"],
            pp_selected["cnn_base"]["offline"]["preds"],
        ),
        (
            "A4",
            f"{best_arch} + Offline − cnn_base (Raw)",
            pp_test_preds[best_arch]["offline"],
            test_preds_all["cnn_base"],
            pp_selected[best_arch]["offline"]["preds"],
            val_preds_all["cnn_base"],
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

    ens_prob = np.mean([test_probs_all[best_arch][s] for s in SEEDS], axis=0)
    ens_raw = np.where(test_cov, ens_prob.argmax(axis=1), -1)
    ens_off = apply_postprocess(
        ens_prob,
        test_cov,
        test_segs,
        pp_selected[best_arch]["offline"]["method"],
        pp_selected[best_arch]["offline"]["params"],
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
        "descriptive_ensemble_best_arch": {
            "raw": {"accuracy": float(ens_raw_acc), "macro_f1": float(ens_raw_f1)},
            "offline": {"accuracy": float(ens_off_acc), "macro_f1": float(ens_off_f1)},
        },
    }
    atomic_json(report_dir / "results.json", results)
    write_csv(report_dir / "archs.csv", val_scores, test_scores)
    write_report(report_dir / "REPORT.md", results)
    print((report_dir / "REPORT.md").read_text(encoding="utf-8"), flush=True)
    if args.archive:
        from integrations.wilor.kaggle_runtime import save_training

        save_training(out, args.archive, out / "arch_inputs", ROOT)


def write_csv(path, val_scores, test_scores):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arch",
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
        for a in ARCHS:
            vs, ts = val_scores[a], test_scores[a]
            w.writerow(
                [
                    a,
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
    best = sel["best_arch"]
    lines = [
        "# Nâng cấp kiến trúc thời gian & Augmentation (Bước 6) trên `base_vel_inter`",
        "",
        f"Giao thức `ARCH_PROTOCOL.md`, SHA-256 `{results['protocol_sha256'][:16]}…`. "
        "Cố định WiLoR + nội suy `baseline` + `base_vel_inter` (290d), 5 seed; chấm trên `U` "
        f"({results['universe']['val']} val, {results['universe']['test']} test, "
        f"độ phủ {results['coverage']['test']:.1%}).",
        "",
        "## 1. Bảng ablation 5 cấu hình kiến trúc (Raw, quy tắc Nghiêm)",
        "",
        "| Cấu hình | Mô tả | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for a in ARCHS:
        vs, ts = results["validation"][a], results["test"][a]
        mark = " **(chọn)**" if a == best else ""
        lines.append(
            f"| `{a}`{mark} | {ARCH_LABELS[a]} | "
            f"{pct(vs['accuracy_mean'], vs['accuracy_std'])} | "
            f"{pct(vs['macro_f1_mean'], vs['macro_f1_std'])} | "
            f"{pct(ts['accuracy_mean'], ts['accuracy_std'])} | "
            f"{pct(ts['macro_f1_mean'], ts['macro_f1_std'])} |"
        )

    lines += [
        "",
        f"## 2. Kết hợp Bước 6 (`{best}`) + Bước 7 (Hậu xử lý chọn trên validation)",
        "",
        "| Cấu hình | Hậu xử lý chọn | Test Acc (%) | Test Macro-F1 (%) | Đổi nhãn / video |",
        "|---|---|---:|---:|---:|",
    ]
    for key in dict.fromkeys(("cnn_base", best)):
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
    for code in ("A1", "A2", "A3", "A4"):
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
        ("`cnn_base` (Raw)", results["test"]["cnn_base"]["per_class_f1_mean"]),
        (f"`{best}` (Raw)", results["test"][best]["per_class_f1_mean"]),
        (f"`{best}` + Offline", results["postprocess_test"][best]["offline"]["per_class_f1_mean"]),
    ):
        lines.append("| " + label + " | " + " | ".join(f"{100 * v:.2f}" for v in vals) + " |")

    ens = results["descriptive_ensemble_best_arch"]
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
    parser.add_argument("--arch", choices=ARCHS)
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
        if not args.arch:
            parser.error("train needs --arch")
        train(args)
    elif args.phase == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()

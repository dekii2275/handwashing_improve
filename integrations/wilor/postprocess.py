"""Temporal post-processing on saved wilor__baseline probabilities.

Implements integrations/wilor/POSTPROCESS_PROTOCOL.md without retraining or
changing window coverage. Runs on CPU with NumPy + stdlib only.
"""

import argparse
import csv
import io
import json
import zipfile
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
from reproduction.common import LANDMARK_DIR, NUM_CLASSES, load_split, sha256_file
from reproduction.train import run_id

PROTOCOL = Path(__file__).with_name("POSTPROCESS_PROTOCOL.md")
EPS = 1e-6

# Locked candidate grid matching POSTPROCESS_PROTOCOL.md
ONLINE_CANDIDATES = (
    [("ema", {"alpha": a}) for a in (0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50)]
    + [("causal_ma", {"window": w}) for w in (5, 9, 15, 25, 35, 48)]
    + [("causal_hmm_sticky", {"p_stay": p}) for p in (0.90, 0.95, 0.98, 0.99, 0.995)]
    + [("causal_hmm_train", {"lam": lam}) for lam in (0.5, 1.0, 2.0)]
)

OFFLINE_CANDIDATES = (
    [("centered_ma", {"window": w}) for w in (9, 15, 25, 35, 49, 65, 81)]
    + [("majority_vote", {"window": w}) for w in (9, 15, 25, 35, 49, 65)]
    + [("ema_bidir", {"alpha": a}) for a in (0.05, 0.08, 0.10, 0.15, 0.20, 0.30)]
    + [("viterbi_sticky", {"p_stay": p}) for p in (0.90, 0.95, 0.98, 0.99, 0.995, 0.998)]
    + [("viterbi_train", {"lam": lam}) for lam in (0.5, 1.0, 2.0, 3.0, 5.0)]
)


def candidate_id(method, params):
    if method == "raw":
        return "raw"
    suffix = "_".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{method}__{suffix}"


# --------------------------------------------------------------------------- transitions


def sticky_log_transition(p_stay, num_classes=NUM_CLASSES):
    off = (1.0 - p_stay) / (num_classes - 1)
    mat = np.full((num_classes, num_classes), off, dtype=np.float64)
    np.fill_diagonal(mat, p_stay)
    return np.log(mat)


def estimate_train_transition(landmark_dir, split):
    """Empirical frame-to-frame transition matrix from train videos only (Laplace +1)."""
    counts = np.ones((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    train_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for record in split["train"]:
        stem = record["video_stem"]
        with np.load(Path(landmark_dir) / f"{stem}.npz", allow_pickle=False) as d:
            labels = d["labels"].astype(np.int64)
        ends = universe_ends(labels)
        train_counts += np.bincount(labels[ends], minlength=NUM_CLASSES)
        valid = (labels >= 0) & (labels < NUM_CLASSES)
        pair_ok = valid[:-1] & valid[1:]
        if pair_ok.any():
            np.add.at(counts, (labels[:-1][pair_ok], labels[1:][pair_ok]), 1.0)
    probs = counts / counts.sum(axis=1, keepdims=True)
    majority = int(np.argmax(train_counts))
    return probs, np.log(probs), majority


# --------------------------------------------------------------------------- segment filters


def contiguous_segments(videos, frames, covered):
    """Return list of index arrays for maximal contiguous covered runs within each video."""
    n = len(videos)
    if n == 0:
        return []
    segments = []
    start = None
    for i in range(n):
        if not covered[i]:
            if start is not None:
                segments.append(np.arange(start, i, dtype=np.int64))
                start = None
            continue
        if start is None:
            start = i
        elif videos[i] != videos[i - 1] or frames[i] != frames[i - 1] + 1:
            segments.append(np.arange(start, i, dtype=np.int64))
            start = i
    if start is not None:
        segments.append(np.arange(start, n, dtype=np.int64))
    return segments


def _ema_forward(probs, alpha):
    out = np.empty_like(probs, dtype=np.float64)
    out[0] = probs[0]
    one_minus = 1.0 - alpha
    for t in range(1, len(probs)):
        out[t] = alpha * probs[t] + one_minus * out[t - 1]
    return out


def _causal_ma(probs, window):
    n, c = probs.shape
    csum = np.zeros((n + 1, c), dtype=np.float64)
    np.cumsum(probs, axis=0, out=csum[1:])
    idx = np.arange(n)
    starts = np.maximum(0, idx - window + 1)
    lengths = (idx - starts + 1)[:, None]
    return (csum[idx + 1] - csum[starts]) / lengths


def _centered_ma(probs, window):
    n, c = probs.shape
    half = window // 2
    csum = np.zeros((n + 1, c), dtype=np.float64)
    np.cumsum(probs, axis=0, out=csum[1:])
    idx = np.arange(n)
    starts = np.maximum(0, idx - half)
    stops = np.minimum(n, idx + half + 1)
    return (csum[stops] - csum[starts]) / (stops - starts)[:, None]


def _majority_vote(labels, window):
    n = len(labels)
    half = window // 2
    onehot = np.zeros((n, NUM_CLASSES), dtype=np.int64)
    onehot[np.arange(n), labels] = 1
    csum = np.zeros((n + 1, NUM_CLASSES), dtype=np.int64)
    np.cumsum(onehot, axis=0, out=csum[1:])
    idx = np.arange(n)
    starts = np.maximum(0, idx - half)
    stops = np.minimum(n, idx + half + 1)
    counts = csum[stops] - csum[starts]
    max_counts = counts.max(axis=1)
    center_counts = counts[idx, labels]
    # Keep original center prediction on ties to avoid arbitrary class-index bias
    best = counts.argmax(axis=1)
    return np.where(center_counts == max_counts, labels, best)


def _causal_hmm(probs, log_trans, lam=1.0):
    n, c = probs.shape
    log_emit = np.log(np.clip(probs, EPS, 1.0))
    scaled_trans = lam * log_trans
    belief = np.empty((n, c), dtype=np.float64)
    b = log_emit[0] - np.max(log_emit[0])
    belief[0] = b
    for t in range(1, n):
        # Log-sum-exp over previous state: log(sum_i exp(b[i] + scaled_trans[i, j]))
        scores_ij = b[:, None] + scaled_trans
        m = scores_ij.max(axis=0)
        pred_j = m + np.log(np.exp(scores_ij - m).sum(axis=0))
        b = log_emit[t] + pred_j
        b -= np.max(b)
        belief[t] = b
    return belief.argmax(axis=1)


def _viterbi(probs, log_trans, lam=1.0):
    n, c = probs.shape
    log_emit = np.log(np.clip(probs, EPS, 1.0))
    scaled_trans = lam * log_trans
    dp = np.empty((n, c), dtype=np.float64)
    back = np.empty((n, c), dtype=np.int64)
    dp[0] = log_emit[0]
    back[0] = 0
    for t in range(1, n):
        scores_ij = dp[t - 1][:, None] + scaled_trans
        back[t] = scores_ij.argmax(axis=0)
        dp[t] = log_emit[t] + scores_ij[back[t], np.arange(c)]
    path = np.empty(n, dtype=np.int64)
    path[-1] = int(dp[-1].argmax())
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def apply_postprocess(probs_full, covered, segments, method, params, log_train_trans):
    """Apply a post-processing method to one seed's probabilities over U.

    Uncovered frames stay -1 (ABSTAIN). Never leaks across videos or gaps.
    """
    preds = np.full(len(covered), -1, dtype=np.int64)
    if method == "raw":
        preds[covered] = probs_full[covered].argmax(axis=1)
        return preds

    log_sticky = None
    if method in ("causal_hmm_sticky", "viterbi_sticky"):
        log_sticky = sticky_log_transition(params["p_stay"])

    for seg in segments:
        p = probs_full[seg]
        if method == "ema":
            out = _ema_forward(p, params["alpha"]).argmax(axis=1)
        elif method == "ema_bidir":
            fwd = _ema_forward(p, params["alpha"])
            bwd = _ema_forward(p[::-1], params["alpha"])[::-1]
            out = (0.5 * (fwd + bwd)).argmax(axis=1)
        elif method == "causal_ma":
            out = _causal_ma(p, params["window"]).argmax(axis=1)
        elif method == "centered_ma":
            out = _centered_ma(p, params["window"]).argmax(axis=1)
        elif method == "majority_vote":
            out = _majority_vote(p.argmax(axis=1), params["window"])
        elif method == "causal_hmm_sticky":
            out = _causal_hmm(p, log_sticky, lam=1.0)
        elif method == "causal_hmm_train":
            out = _causal_hmm(p, log_train_trans, lam=params["lam"])
        elif method == "viterbi_sticky":
            out = _viterbi(p, log_sticky, lam=1.0)
        elif method == "viterbi_train":
            out = _viterbi(p, log_train_trans, lam=params["lam"])
        else:
            raise ValueError(f"Unknown post-processing method: {method}")
        preds[seg] = out
    return preds


# --------------------------------------------------------------------------- data loading


def build_universe(landmark_dir, split):
    """Build exact shared window set U for val/test matching POLICY_PROTOCOL.md."""
    out = {}
    for part in ("val", "test"):
        videos, frames, labels = [], [], []
        for record in split[part]:
            stem = record["video_stem"]
            with np.load(Path(landmark_dir) / f"{stem}.npz", allow_pickle=False) as d:
                y = d["labels"].astype(np.int64)
            ends = universe_ends(y)
            videos.extend([stem] * len(ends))
            frames.append(ends)
            labels.append(y[ends])
        out[f"{part}_video"] = np.asarray(videos)
        out[f"{part}_frame"] = np.concatenate(frames)
        out[f"{part}_y"] = np.concatenate(labels)
    return out


def _read_npz_member(source, relative_posix):
    source = Path(source)
    candidates = (f"experiment/{relative_posix}", relative_posix)
    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = set(zf.namelist())
            for member in candidates:
                if member in names:
                    with zf.open(member) as stream:
                        raw = io.BytesIO(stream.read())
                    with np.load(raw, allow_pickle=False) as d:
                        return {k: d[k] for k in d.files}
        raise FileNotFoundError(
            f"Missing probabilities member {relative_posix} (checked {candidates}) in {source}"
        )
    for rel in candidates:
        path = source / rel
        if path.exists():
            with np.load(path, allow_pickle=False) as d:
                return {k: d[k] for k in d.files}
    raise FileNotFoundError(f"Missing probabilities file: {source / relative_posix}")


def load_cell_probs(source, universe, extractor, policy, part, epochs=100):
    """Load per-seed (N_U, 7) float64 probabilities and covered mask over U."""
    videos = universe[f"{part}_video"]
    frames = universe[f"{part}_frame"]
    y = universe[f"{part}_y"]
    keys = {(v, int(f)): i for i, (v, f) in enumerate(zip(videos, frames))}
    probs_by_seed = {}
    covered_ref = None
    for seed in SEEDS:
        cfg = configuration(policy, seed, epochs)
        rel = f"runs/{extractor}__{policy}/{run_id(cfg)}/probs_{part}.npz"
        data = _read_npz_member(source, rel)
        prob = data["prob"].astype(np.float64)
        video = data["video"].astype(str)
        frame = data["frame"].astype(int)
        label = data["y"].astype(np.int64)
        full = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
        cov = np.zeros(len(y), dtype=bool)
        idx = np.fromiter((keys[(v, f)] for v, f in zip(video, frame)), np.int64)
        if not np.array_equal(y[idx], label):
            raise ValueError(f"Label mismatch against U in {rel}")
        full[idx] = prob
        cov[idx] = True
        if covered_ref is None:
            covered_ref = cov
        elif not np.array_equal(covered_ref, cov):
            raise ValueError(f"Coverage mismatch across seeds in {rel}")
        probs_by_seed[seed] = full
    return probs_by_seed, covered_ref


# --------------------------------------------------------------------------- metrics


def per_class_f1(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    tp = np.diagonal(matrix[:NUM_CLASSES, :NUM_CLASSES])
    support = matrix.sum(axis=1)
    predicted = matrix[:, :NUM_CLASSES].sum(axis=0)
    denom = support + predicted
    return np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)


def mean_transitions_per_video(videos, preds):
    """Average number of label changes per video (ignoring uncovered frames)."""
    unique_vids = np.unique(videos)
    total = 0
    for v in unique_vids:
        seq = preds[videos == v]
        seq = seq[seq >= 0]
        if len(seq) > 1:
            total += int(np.sum(seq[1:] != seq[:-1]))
    return total / max(len(unique_vids), 1)


def score_preds(y, videos, preds_by_seed, fallback_by_seed=None, majority=0):
    accs, f1s, transitions, pc_f1s = [], [], [], []
    fb_accs, fb_f1s = [], []
    for seed in SEEDS:
        pred = preds_by_seed[seed]
        mat = confusion(y, pred)
        acc, f1 = scores(mat)
        accs.append(float(acc))
        f1s.append(float(f1))
        pc_f1s.append(per_class_f1(mat))
        transitions.append(mean_transitions_per_video(videos, pred))
        if fallback_by_seed is not None:
            fb = np.where(pred >= 0, pred, fallback_by_seed[seed])
            fb = np.where(fb >= 0, fb, majority)
            fa, ff = scores(confusion(y, fb))
            fb_accs.append(float(fa))
            fb_f1s.append(float(ff))
    out = {
        "strict": {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s, ddof=1)),
            "per_seed_accuracy": accs,
            "per_seed_macro_f1": f1s,
            "per_class_f1_mean": np.mean(pc_f1s, axis=0).tolist(),
        },
        "mean_transitions_per_video": float(np.mean(transitions)),
    }
    if fallback_by_seed is not None:
        out["fallback"] = {
            "accuracy_mean": float(np.mean(fb_accs)),
            "accuracy_std": float(np.std(fb_accs, ddof=1)),
            "macro_f1_mean": float(np.mean(fb_f1s)),
            "macro_f1_std": float(np.std(fb_f1s, ddof=1)),
        }
    return out


def select_best(records):
    """Pick candidate with highest mean val strict macro-F1 (tie-break: accuracy)."""
    return max(
        records,
        key=lambda r: (
            r["val"]["strict"]["macro_f1_mean"],
            r["val"]["strict"]["accuracy_mean"],
        ),
    )


# --------------------------------------------------------------------------- runner


def run_evaluation(source, landmark_dir, out_dir, epochs=100, repeats=10000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha = sha256_file(PROTOCOL)
    split = load_split()
    universe = build_universe(landmark_dir, split)
    train_trans, log_train_trans, majority = estimate_train_transition(landmark_dir, split)

    # 1. Load VALIDATION probabilities only and run selection BEFORE touching test
    val_probs, val_cov = load_cell_probs(source, universe, "wilor", "baseline", "val", epochs)
    val_videos = universe["val_video"]
    val_frames = universe["val_frame"]
    val_y = universe["val_y"]
    val_segments = contiguous_segments(val_videos, val_frames, val_cov)

    def eval_one_val(method, params):
        preds = {
            s: apply_postprocess(
                val_probs[s], val_cov, val_segments, method, params, log_train_trans
            )
            for s in SEEDS
        }
        return {
            "id": candidate_id(method, params),
            "method": method,
            "params": params,
            "val": score_preds(val_y, val_videos, preds),
        }, preds

    raw_val_rec, raw_val_preds = eval_one_val("raw", {})
    online_records = []
    online_val_preds = {}
    for method, params in ONLINE_CANDIDATES:
        rec, preds = eval_one_val(method, params)
        online_records.append(rec)
        online_val_preds[rec["id"]] = preds

    offline_records = []
    offline_val_preds = {}
    for method, params in OFFLINE_CANDIDATES:
        rec, preds = eval_one_val(method, params)
        offline_records.append(rec)
        offline_val_preds[rec["id"]] = preds

    best_online = select_best(online_records)
    best_offline = select_best(offline_records)

    selection = {
        "protocol_sha256": protocol_sha,
        "rule": "highest mean validation macro-F1 under strict rule (5 seeds)",
        "raw_val_strict_macro_f1": raw_val_rec["val"]["strict"]["macro_f1_mean"],
        "best_online": {
            "id": best_online["id"],
            "method": best_online["method"],
            "params": best_online["params"],
            "val_strict_macro_f1": best_online["val"]["strict"]["macro_f1_mean"],
            "val_strict_accuracy": best_online["val"]["strict"]["accuracy_mean"],
        },
        "best_offline": {
            "id": best_offline["id"],
            "method": best_offline["method"],
            "params": best_offline["params"],
            "val_strict_macro_f1": best_offline["val"]["strict"]["macro_f1_mean"],
            "val_strict_accuracy": best_offline["val"]["strict"]["accuracy_mean"],
        },
        "test_metrics_computed_before_selection": False,
    }
    atomic_json(out_dir / "selection.json", selection)

    # Save full validation grid CSV
    with (out_dir / "val_grid.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "branch",
                "id",
                "method",
                "params",
                "val_strict_acc_mean",
                "val_strict_acc_std",
                "val_strict_f1_mean",
                "val_strict_f1_std",
                "val_transitions_per_video",
            ]
        )
        for branch, recs in (
            ("raw", [raw_val_rec]),
            ("online", online_records),
            ("offline", offline_records),
        ):
            for r in recs:
                st = r["val"]["strict"]
                writer.writerow(
                    [
                        branch,
                        r["id"],
                        r["method"],
                        json.dumps(r["params"], sort_keys=True),
                        f"{st['accuracy_mean']:.6f}",
                        f"{st['accuracy_std']:.6f}",
                        f"{st['macro_f1_mean']:.6f}",
                        f"{st['macro_f1_std']:.6f}",
                        f"{r['val']['mean_transitions_per_video']:.2f}",
                    ]
                )

    # 2. Now evaluate on TEST (42,138 windows)
    test_probs, test_cov = load_cell_probs(source, universe, "wilor", "baseline", "test", epochs)
    test_videos = universe["test_video"]
    test_frames = universe["test_frame"]
    test_y = universe["test_y"]
    test_segments = contiguous_segments(test_videos, test_frames, test_cov)

    # Optional fallback reference from mediapipe__baseline
    mp_fallback_test = None
    try:
        mp_probs_test, mp_cov_test = load_cell_probs(
            source, universe, "mediapipe", "baseline", "test", epochs
        )
        mp_fallback_test = {
            s: np.where(mp_cov_test, mp_probs_test[s].argmax(axis=1), -1) for s in SEEDS
        }
    except (FileNotFoundError, KeyError):
        mp_fallback_test = None

    def eval_one_test(method, params):
        preds = {
            s: apply_postprocess(
                test_probs[s], test_cov, test_segments, method, params, log_train_trans
            )
            for s in SEEDS
        }
        return score_preds(test_y, test_videos, preds, mp_fallback_test, majority), preds

    raw_test_scores, raw_test_preds = eval_one_test("raw", {})
    online_test_scores, online_test_preds = eval_one_test(
        best_online["method"], best_online["params"]
    )
    offline_test_scores, offline_test_preds = eval_one_test(
        best_offline["method"], best_offline["params"]
    )

    # Confirmatory bootstrap comparisons P1, P2, P3
    confirmatory = {}
    for code, label, b_name, a_name, b_test, a_test, b_val, a_val in (
        (
            "P1",
            f"Online ({best_online['id']}) − Raw",
            best_online["id"],
            "raw",
            online_test_preds,
            raw_test_preds,
            online_val_preds[best_online["id"]],
            raw_val_preds,
        ),
        (
            "P2",
            f"Offline ({best_offline['id']}) − Raw",
            best_offline["id"],
            "raw",
            offline_test_preds,
            raw_test_preds,
            offline_val_preds[best_offline["id"]],
            raw_val_preds,
        ),
        (
            "P3",
            f"Offline ({best_offline['id']}) − Online ({best_online['id']})",
            best_offline["id"],
            best_online["id"],
            offline_test_preds,
            online_test_preds,
            offline_val_preds[best_offline["id"]],
            online_val_preds[best_online["id"]],
        ),
    ):
        stats = bootstrap(
            test_videos,
            test_y,
            [b_test[s] for s in SEEDS],
            [a_test[s] for s in SEEDS],
            repeats=repeats,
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
            "b": b_name,
            "a": a_name,
            **stats,
            "val_diff_macro_f1": val_diff,
            "supported": bool(supported),
        }

    # Descriptive 5-seed probability ensemble (clearly separated from single-model stats)
    ens_prob_test = np.mean([test_probs[s] for s in SEEDS], axis=0)
    ensemble = {}
    for key, method, params in (
        ("ensemble_raw", "raw", {}),
        ("ensemble_online", best_online["method"], best_online["params"]),
        ("ensemble_offline", best_offline["method"], best_offline["params"]),
    ):
        pred = apply_postprocess(
            ens_prob_test, test_cov, test_segments, method, params, log_train_trans
        )
        acc, f1 = scores(confusion(test_y, pred))
        ensemble[key] = {
            "accuracy": float(acc),
            "macro_f1": float(f1),
            "mean_transitions_per_video": mean_transitions_per_video(test_videos, pred),
        }

    gt_trans_test = mean_transitions_per_video(test_videos, test_y)
    gt_trans_val = mean_transitions_per_video(val_videos, val_y)

    results = {
        "protocol_sha256": protocol_sha,
        "source": str(source),
        "universe": {"val": int(len(val_y)), "test": int(len(test_y))},
        "coverage": {"val": float(val_cov.mean()), "test": float(test_cov.mean())},
        "ground_truth_transitions_per_video": {"val": gt_trans_val, "test": gt_trans_test},
        "train_transition_diagonal": np.diag(train_trans).tolist(),
        "selection": selection,
        "validation_summary": {
            "raw": raw_val_rec["val"],
            "best_online": best_online["val"],
            "best_offline": best_offline["val"],
        },
        "test_summary": {
            "raw": raw_test_scores,
            "best_online": online_test_scores,
            "best_offline": offline_test_scores,
        },
        "confirmatory": confirmatory,
        "descriptive_ensemble_5seed_test": ensemble,
    }
    atomic_json(out_dir / "results.json", results)
    write_report(out_dir / "REPORT.md", results, online_records, offline_records)
    return results


def write_report(path, results, online_records, offline_records):
    sel = results["selection"]
    gt_test = results["ground_truth_transitions_per_video"]["test"]
    lines = [
        "# Hậu xử lý chuỗi thời gian trên `wilor__baseline`",
        "",
        f"Giao thức `POSTPROCESS_PROTOCOL.md`, SHA-256 `{results['protocol_sha256'][:16]}…`. "
        "Áp dụng trên xác suất 5 seed từ notebook 03, không train lại và giữ nguyên độ phủ "
        f"({results['coverage']['val']:.1%} val, {results['coverage']['test']:.1%} test).",
        "",
        "## 1. Lựa chọn trên validation (21.034 cửa sổ, quy tắc Nghiêm)",
        "",
        f"- **Raw (`wilor__baseline` gốc)**: "
        f"{pct(results['validation_summary']['raw']['strict']['accuracy_mean'], results['validation_summary']['raw']['strict']['accuracy_std'])} Acc / "
        f"{pct(results['validation_summary']['raw']['strict']['macro_f1_mean'], results['validation_summary']['raw']['strict']['macro_f1_std'])} Macro-F1",
        f"- **Chọn Online (Causal)**: `{sel['best_online']['id']}` → "
        f"{pct(results['validation_summary']['best_online']['strict']['accuracy_mean'], results['validation_summary']['best_online']['strict']['accuracy_std'])} Acc / "
        f"{pct(results['validation_summary']['best_online']['strict']['macro_f1_mean'], results['validation_summary']['best_online']['strict']['macro_f1_std'])} Macro-F1",
        f"- **Chọn Offline (Non-causal)**: `{sel['best_offline']['id']}` → "
        f"{pct(results['validation_summary']['best_offline']['strict']['accuracy_mean'], results['validation_summary']['best_offline']['strict']['accuracy_std'])} Acc / "
        f"{pct(results['validation_summary']['best_offline']['strict']['macro_f1_mean'], results['validation_summary']['best_offline']['strict']['macro_f1_std'])} Macro-F1",
        "",
        "### Top 5 mỗi nhánh trên validation",
        "",
        "| Nhánh | Ứng viên | Val Nghiêm Acc (%) | Val Nghiêm Macro-F1 (%) | Đổi nhãn / video |",
        "|---|---|---:|---:|---:|",
    ]
    for branch, recs in (("Online", online_records), ("Offline", offline_records)):
        top = sorted(recs, key=lambda r: r["val"]["strict"]["macro_f1_mean"], reverse=True)[:5]
        for r in top:
            st = r["val"]["strict"]
            lines.append(
                f"| {branch} | `{r['id']}` | {pct(st['accuracy_mean'], st['accuracy_std'])} | "
                f"{pct(st['macro_f1_mean'], st['macro_f1_std'])} | "
                f"{r['val']['mean_transitions_per_video']:.1f} |"
            )

    lines += [
        "",
        "## 2. Kết quả trên test (42.138 cửa sổ, quy tắc Nghiêm)",
        "",
        "| Cấu hình | Test Nghiêm Acc (%) | Test Nghiêm Macro-F1 (%) | Dự phòng Acc / F1 (%) | Đổi nhãn / video (GT: "
        f"{gt_test:.1f}) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Raw (`wilor__baseline` gốc)", "raw"),
        (f"Online (`{sel['best_online']['id']}`)", "best_online"),
        (f"Offline (`{sel['best_offline']['id']}`)", "best_offline"),
    ):
        row = results["test_summary"][key]
        st = row["strict"]
        fb = row.get("fallback")
        fb_str = (
            f"{pct(fb['accuracy_mean'], fb['accuracy_std'])} / {pct(fb['macro_f1_mean'], fb['macro_f1_std'])}"
            if fb
            else "—"
        )
        lines.append(
            f"| {label} | {pct(st['accuracy_mean'], st['accuracy_std'])} | "
            f"{pct(st['macro_f1_mean'], st['macro_f1_std'])} | {fb_str} | "
            f"{row['mean_transitions_per_video']:.1f} |"
        )

    lines += [
        "",
        "## 3. So sánh khẳng định trên test (bootstrap 10.000 lần theo video)",
        "",
        "| Mã | So sánh | Δ Macro-F1 test | CI95 (video) | Δ Acc test | Δ Macro-F1 val | Video tốt hơn / kém hơn | Kết luận |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for code in ("P1", "P2", "P3"):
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
        "## 4. F1 theo từng lớp trên test (trung bình 5 seed, quy tắc Nghiêm, %)",
        "",
        "| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Raw", "raw"), ("Online", "best_online"), ("Offline", "best_offline")):
        vals = results["test_summary"][key]["strict"]["per_class_f1_mean"]
        lines.append("| " + label + " | " + " | ".join(f"{100 * v:.2f}" for v in vals) + " |")

    ens = results["descriptive_ensemble_5seed_test"]
    lines += [
        "",
        "## 5. Tham khảo (mô tả): Ensemble trung bình xác suất 5 seed trên test",
        "",
        "| Biến thể Ensemble | Test Nghiêm Acc (%) | Test Nghiêm Macro-F1 (%) | Đổi nhãn / video |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("Ensemble 5 seed (Raw)", "ensemble_raw"),
        (f"Ensemble 5 seed + Online (`{sel['best_online']['id']}`)", "ensemble_online"),
        (f"Ensemble 5 seed + Offline (`{sel['best_offline']['id']}`)", "ensemble_offline"),
    ):
        e = ens[key]
        lines.append(
            f"| {label} | {100 * e['accuracy']:.2f} | {100 * e['macro_f1']:.2f} | "
            f"{e['mean_transitions_per_video']:.1f} |"
        )

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to policy-grid-results.zip or extracted policy_grid directory",
    )
    parser.add_argument(
        "--landmarks",
        type=Path,
        default=LANDMARK_DIR,
        help="Directory with reference landmark NPZs (labels for U and train transitions)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output report directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=10000)
    args = parser.parse_args(argv)
    run_evaluation(args.source, args.landmarks, args.out, args.epochs, args.repeats)
    print((args.out / "REPORT.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

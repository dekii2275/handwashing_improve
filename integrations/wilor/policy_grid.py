"""Extractor × interpolation-policy grid scored on one shared window set.

Implements integrations/wilor/POLICY_PROTOCOL.md (locked before running):
  prepare  - shared labelled window set U (val/test), coverage of every cell, input hashes
  train    - fixed paper-best CNN for one cell (extractor, policy) and a subset of seeds
  evaluate - strict / fallback / covered-only / all-cell intersection scoring on U,
             validation-only policy selection written before any test metric,
             confirmatory comparisons H1-H3 with video-level bootstrap CI.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from reproduction.common import LANDMARK_DIR, NUM_CLASSES, ROOT, load_split, sha256_file
from reproduction.data import impute, load_dataset, window_starts
from reproduction.train import PAPER_BEST, TRAIN_DEFAULTS, get_device, run_id, train_one

EXTRACTORS = ("mediapipe", "wilor")
POLICIES = ("baseline", "single_observed_hand", "short_gap")
SEEDS = (42, 100, 2026, 7, 1234)
T = 48
ABSTAIN = NUM_CLASSES  # prediction column for windows a method cannot produce
PROTOCOL = Path(__file__).with_name("POLICY_PROTOCOL.md")
EXPECTED_TEST_WINDOWS = {("mediapipe", "baseline"): 41276, ("wilor", "single_observed_hand"): 32394}
PREVIOUS = {  # own-window test metrics reported before this grid (%), for reproduction checks
    ("mediapipe", "baseline"): {"source": "laptop baseline", "accuracy": 69.02, "macro_f1": 68.84},
    ("wilor", "single_observed_hand"): {
        "source": "notebook 02",
        "accuracy": 76.98,
        "macro_f1": 77.53,
    },
}
LABELS = {
    "mediapipe": "MediaPipe",
    "wilor": "WiLoR",
    "baseline": "nội suy baseline",
    "single_observed_hand": "chỉ bù khi còn 1 tay",
    "short_gap": "nội suy ≤ 8 khung + cờ",
}


def cells():
    return [(e, p) for e in EXTRACTORS for p in POLICIES]


def cell_name(extractor, policy):
    return f"{extractor}__{policy}"


def cell_dir(out, extractor, policy):
    return Path(out) / "runs" / cell_name(extractor, policy)


def configuration(policy, seed, epochs=100):
    return {
        **TRAIN_DEFAULTS,
        **{k: v for k, v in PAPER_BEST["cnn"].items() if not k.startswith("paper_")},
        "seed": seed,
        "epochs": epochs,
        "imputation_policy": policy,
        "flags_as_features": policy == "short_gap",
    }


def landmark_dir(extractor, wilor_cache):
    return Path(LANDMARK_DIR if extractor == "mediapipe" else wilor_cache)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def load_arrays(directory, stem):
    with np.load(Path(directory) / f"{stem}.npz", allow_pickle=False) as d:
        return d["coords"], d["presence"].astype(np.uint8), d["labels"].astype(np.int64)


def universe_ends(labels):
    t = np.arange(len(labels))
    return t[(t >= T - 1) & (labels >= 0) & (labels < NUM_CLASSES)]


# --------------------------------------------------------------------------- prepare


def prepare(args):
    split = load_split()
    directories = {e: landmark_dir(e, args.wilor_cache) for e in EXTRACTORS}
    universe, coverage = {}, {}
    per_class = {}
    train_counts = np.zeros(NUM_CLASSES, np.int64)
    for part in ("train", "val", "test"):
        video, frame, label = [], [], []
        covered = {cell_name(*c): 0 for c in cells()}
        class_total = np.zeros(NUM_CLASSES, np.int64)
        class_covered = {cell_name(*c): np.zeros(NUM_CLASSES, np.int64) for c in cells()}
        for record in split[part]:
            stem = record["video_stem"]
            loaded = {e: load_arrays(d, stem) for e, d in directories.items()}
            mp_labels, wl_labels = loaded["mediapipe"][2], loaded["wilor"][2]
            if len(mp_labels) != len(wl_labels) or not np.array_equal(mp_labels, wl_labels):
                raise ValueError(
                    f"{stem}: MediaPipe and WiLoR frame labels differ; shared window set undefined"
                )
            ends = universe_ends(mp_labels)
            if part == "train":
                train_counts += np.bincount(mp_labels[ends], minlength=NUM_CLASSES)
                continue
            video += [stem] * len(ends)
            frame.append(ends)
            label.append(mp_labels[ends])
            class_total += np.bincount(mp_labels[ends], minlength=NUM_CLASSES)
            for extractor, policy in cells():
                coords, presence, labels = loaded[extractor]
                _, filled, _ = impute(coords, presence, policy=policy)
                own_ends = window_starts(filled, labels, T) + T - 1
                if not np.isin(own_ends, ends).all():
                    raise ValueError(f"{stem}: produced window outside the shared set")
                name = cell_name(extractor, policy)
                covered[name] += len(own_ends)
                class_covered[name] += np.bincount(labels[own_ends], minlength=NUM_CLASSES)
        if part == "train":
            continue
        universe[part] = {
            "video": np.asarray(video, dtype=str),
            "frame": np.concatenate(frame).astype(np.int64),
            "y": np.concatenate(label).astype(np.int64),
        }
        size = len(universe[part]["y"])
        coverage[part] = {
            name: {"windows": count, "total": size, "coverage": count / size}
            for name, count in covered.items()
        }
        per_class[part] = {
            name: (counts / np.maximum(class_total, 1)).round(4).tolist()
            for name, counts in class_covered.items()
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Plain .npy files are byte-deterministic (an .npz embeds timestamps) and are not part of
    # the checkpoint ZIP, so a resumed session can re-run prepare without restore conflicts.
    (out / "universe").mkdir(exist_ok=True)
    for part, data in universe.items():
        for key, value in data.items():
            np.save(out / "universe" / f"{part}_{key}.npy", value, allow_pickle=False)
    majority = int(np.argmax(train_counts))
    inputs = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "policy_grid_sha256": sha256_file(Path(__file__)),
        "data_py_sha256": sha256_file(ROOT / "reproduction/data.py"),
        "mediapipe_manifest_sha256": sha256_file(directories["mediapipe"] / "manifest.json"),
        "wilor_manifest_sha256": sha256_file(directories["wilor"] / "manifest.json"),
        "split_sha256": sha256_file(ROOT / "data/split_info.json"),
    }
    (out / "grid_inputs").mkdir(exist_ok=True)
    atomic_json(out / "grid_inputs/manifest.json", inputs)
    atomic_json(
        out / "coverage.json",
        {
            "coverage": coverage,
            "per_class_coverage": per_class,
            "train_window_class_counts": train_counts.tolist(),
            "fallback_majority_class": majority,
            "inputs": inputs,
        },
    )
    print("Tập chung U: val", len(universe["val"]["y"]), "| test", len(universe["test"]["y"]))
    for extractor, policy in cells():
        name = cell_name(extractor, policy)
        print(
            f"  {LABELS[extractor]:<9} {LABELS[policy]:<24} phủ val "
            f"{coverage['val'][name]['coverage']:.1%} | test {coverage['test'][name]['coverage']:.1%}"
        )
    print("Lớp đa số (dự phòng cuối):", majority, flush=True)


# --------------------------------------------------------------------------- train


def train(args):
    import torch

    from integrations.wilor.kaggle_runtime import save_training

    out = Path(args.out)
    inputs = out / "grid_inputs"
    current = json.loads((inputs / "manifest.json").read_text())
    if current["protocol_sha256"] != sha256_file(PROTOCOL):
        raise ValueError("Protocol changed after prepare; rerun prepare in a new output")
    seeds = tuple(args.seeds or SEEDS)
    if not set(seeds) <= set(SEEDS):
        raise ValueError(f"Seeds must come from {SEEDS}")
    device = get_device(args.allow_cpu)
    torch.set_num_threads(2)
    flags = args.policy == "short_gap"
    data, scaler = load_dataset(
        landmark_dir(args.extractor, args.wilor_cache),
        load_split(),
        "norm_loc",
        True,
        flags_as_features=flags,
        imputation_policy=args.policy,
    )
    directory = cell_dir(out, args.extractor, args.policy)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"scaler.{os.getpid()}.part.npz"
    np.savez_compressed(temporary, mean=scaler.mean_, scale=scaler.scale_)
    os.replace(temporary, directory / "scaler.npz")
    provenance = {
        "extractor": args.extractor,
        "grid_inputs_sha256": sha256_file(inputs / "manifest.json"),
    }
    for seed in seeds:
        cfg = {**configuration(args.policy, seed, args.epochs or 100), **provenance}
        done = directory / run_id(cfg) / "done.json"
        if done.exists() and json.loads(done.read_text())["config"] != cfg:
            raise ValueError(f"Completed run has a different configuration: {done.parent}")
        print(f"GRID {cell_name(args.extractor, args.policy)} seed={seed}", flush=True)
        train_one(cfg, data, directory, device, amp=False, evaluate_test=True)
        if args.archive:
            save_training(out, args.archive, inputs, ROOT)


# --------------------------------------------------------------------------- evaluate


def confusion(y, pred):
    """7 x 8 matrix; column 7 counts windows left without a prediction."""
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES + 1), np.int64)
    np.add.at(matrix, (y, np.where(pred < 0, ABSTAIN, pred)), 1)
    return matrix


def scores(matrix):
    """accuracy and 7-class macro-F1 from (..., 7, 8) confusion matrices."""
    matrix = np.asarray(matrix, np.float64)
    tp = np.diagonal(matrix[..., :NUM_CLASSES], axis1=-2, axis2=-1)
    support = matrix.sum(-1)
    predicted = matrix[..., :NUM_CLASSES].sum(-2)
    denominator = support + predicted
    f1 = np.where(denominator > 0, 2 * tp / np.where(denominator > 0, denominator, 1), 0.0)
    total = support.sum(-1)
    return tp.sum(-1) / np.where(total > 0, total, 1), f1.mean(-1)


def per_video_confusions(videos, y, preds):
    """Per-seed, per-video confusion matrices -> (n_seeds, n_videos, 7, 8)."""
    names = np.unique(videos)
    index = np.searchsorted(names, videos)
    result = np.zeros((len(preds), len(names), NUM_CLASSES, NUM_CLASSES + 1), np.int64)
    for k, pred in enumerate(preds):
        np.add.at(result[k], (index, y, np.where(pred < 0, ABSTAIN, pred)), 1)
    return names, result


def load_predictions(out, universe, part, epochs=100):
    """{cell: {seed: pred over U (-1 = not covered)}}; checks labels against U."""
    keys = {
        (v, int(f)): i
        for i, (v, f) in enumerate(zip(universe[f"{part}_video"], universe[f"{part}_frame"]))
    }
    y = universe[f"{part}_y"]
    result = {}
    for extractor, policy in cells():
        result[(extractor, policy)] = {}
        for seed in SEEDS:
            cfg = configuration(policy, seed, epochs)
            path = cell_dir(out, extractor, policy) / run_id(cfg) / f"probs_{part}.npz"
            if not path.exists():
                raise FileNotFoundError(f"Missing run: {path.parent} (train every cell/seed first)")
            with np.load(path, allow_pickle=False) as d:
                pred = d["pred"] if "pred" in d.files else d["prob"].argmax(1)
                video, frame, label = d["video"].astype(str), d["frame"].astype(int), d["y"]
            full = np.full(len(y), -1, np.int64)
            index = np.fromiter((keys[(v, f)] for v, f in zip(video, frame)), np.int64)
            if not np.array_equal(y[index], label):
                raise ValueError(f"Label mismatch against the shared set: {path}")
            full[index] = pred
            result[(extractor, policy)][seed] = full
    return result


def apply_rule(pred, rule, fallback, majority, mask=None):
    if rule == "strict":
        return pred, None
    if rule == "fallback":
        out = np.where(pred >= 0, pred, fallback)
        return np.where(out >= 0, out, majority), None
    if rule == "covered":
        return pred, pred >= 0
    if rule == "intersection":
        return pred, mask
    raise ValueError(rule)


RULES = ("strict", "fallback", "covered", "intersection")
RULE_LABELS = {
    "strict": "Nghiêm (không phủ = sai)",
    "fallback": "Dự phòng MediaPipe-baseline",
    "covered": "Chỉ phần phủ",
    "intersection": "Giao chung 6 ô",
}


def cell_table(predictions, y, majority):
    reference = predictions[("mediapipe", "baseline")]
    intersection = np.logical_and.reduce([predictions[c][SEEDS[0]] >= 0 for c in cells()])
    table = {}
    for cell in cells():
        table[cell] = {}
        for rule in RULES:
            accs, f1s = [], []
            for seed in SEEDS:
                pred, mask = apply_rule(
                    predictions[cell][seed], rule, reference[seed], majority, intersection
                )
                keep = slice(None) if mask is None else mask
                acc, f1 = scores(confusion(y[keep], pred[keep]))
                accs.append(acc)
                f1s.append(f1)
            table[cell][rule] = {
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs, ddof=1)),
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s, ddof=1)),
                "per_seed_macro_f1": [float(v) for v in f1s],
                "per_seed_accuracy": [float(v) for v in accs],
            }
        table[cell]["coverage"] = float((predictions[cell][SEEDS[0]] >= 0).mean())
    return table, int(intersection.sum())


def bootstrap(videos, y, preds_b, preds_a, repeats=10000, seed=2026):
    """Resample test videos; each replicate scores every seed and averages over seeds,
    so the point estimate (mean of per-seed metrics) and the CI use the same statistic."""
    names, conf_b = per_video_confusions(videos, y, preds_b)
    _, conf_a = per_video_confusions(videos, y, preds_a)
    n_seeds, n_videos = conf_b.shape[:2]
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_videos, size=(repeats, n_videos))
    weights = np.zeros((repeats, n_videos), np.int64)
    np.add.at(weights, (np.arange(repeats)[:, None], picks), 1)
    shape = (repeats, NUM_CLASSES, NUM_CLASSES + 1)
    diff_acc = np.zeros(repeats)
    diff_f1 = np.zeros(repeats)
    for k in range(n_seeds):
        acc_b, f1_b = scores((weights @ conf_b[k].reshape(n_videos, -1)).reshape(shape))
        acc_a, f1_a = scores((weights @ conf_a[k].reshape(n_videos, -1)).reshape(shape))
        diff_acc += (acc_b - acc_a) / n_seeds
        diff_f1 += (f1_b - f1_a) / n_seeds
    point_acc = np.mean(
        [scores(conf_b[k].sum(0))[0] - scores(conf_a[k].sum(0))[0] for k in range(n_seeds)]
    )
    point_f1 = np.mean(
        [scores(conf_b[k].sum(0))[1] - scores(conf_a[k].sum(0))[1] for k in range(n_seeds)]
    )
    pooled_b, pooled_a = conf_b.sum(0), conf_a.sum(0)

    def video_accuracy(c):
        return np.trace(c[:, :NUM_CLASSES]) / max(c.sum(), 1)

    better = sum(video_accuracy(b) > video_accuracy(a) + 1e-12 for b, a in zip(pooled_b, pooled_a))
    worse = sum(video_accuracy(b) < video_accuracy(a) - 1e-12 for b, a in zip(pooled_b, pooled_a))
    return {
        "point_diff_macro_f1": float(point_f1),
        "point_diff_accuracy": float(point_acc),
        "ci95_macro_f1": np.percentile(diff_f1, [2.5, 97.5]).tolist(),
        "ci95_accuracy": np.percentile(diff_acc, [2.5, 97.5]).tolist(),
        "videos": int(n_videos),
        "videos_better": int(better),
        "videos_worse": int(worse),
    }


def comparison_predictions(predictions, cell_b, cell_a, rule, majority):
    reference = predictions[("mediapipe", "baseline")]
    out_b, out_a = [], []
    for seed in SEEDS:
        out_b.append(apply_rule(predictions[cell_b][seed], rule, reference[seed], majority)[0])
        out_a.append(apply_rule(predictions[cell_a][seed], rule, reference[seed], majority)[0])
    return out_b, out_a


def mean_diff(table, cell_b, cell_a, rule, metric):
    b = np.asarray(table[cell_b][rule][f"per_seed_{metric}"])
    a = np.asarray(table[cell_a][rule][f"per_seed_{metric}"])
    return float((b - a).mean())


def pct(value, std=None):
    text = f"{100 * value:.2f}"
    return text if std is None else f"{text} ± {100 * std:.2f}"


def markdown_table(table, rules, part):
    lines = [
        "| Extractor | Chính sách | Phủ | "
        + " | ".join(f"{RULE_LABELS[r]}: Acc / F1" for r in rules)
        + " |",
        "|---|---|---:|" + "---:|" * len(rules),
    ]
    for extractor, policy in cells():
        row = table[(extractor, policy)]
        values = [
            f"{pct(row[r]['accuracy_mean'], row[r]['accuracy_std'])} / "
            f"{pct(row[r]['macro_f1_mean'], row[r]['macro_f1_std'])}"
            for r in rules
        ]
        lines.append(
            f"| {LABELS[extractor]} | {LABELS[policy]} | {row['coverage']:.1%} | "
            + " | ".join(values)
            + " |"
        )
    return "\n".join(lines)


def evaluate(args):
    out = Path(args.out)
    universe = {
        path.stem: np.load(path, allow_pickle=False) for path in (out / "universe").glob("*.npy")
    }
    meta = json.loads((out / "coverage.json").read_text())
    protocol_sha = sha256_file(PROTOCOL)
    if meta["inputs"]["protocol_sha256"] != protocol_sha:
        raise ValueError("Protocol changed after prepare")
    majority = meta["fallback_majority_class"]
    report = out / "report"
    report.mkdir(exist_ok=True)

    # 1) Validation only: score every cell, select one policy per extractor, write it down.
    epochs = args.epochs or 100
    val_pred = load_predictions(out, universe, "val", epochs)
    val_table, val_common = cell_table(val_pred, universe["val_y"], majority)
    selection = {}
    for extractor in EXTRACTORS:
        best = max(POLICIES, key=lambda p: val_table[(extractor, p)]["strict"]["macro_f1_mean"])
        selection[extractor] = best
    selection_record = {
        "rule": "highest mean validation macro-F1 under the strict rule (protocol)",
        "selected": selection,
        "validation_strict_macro_f1": {
            cell_name(*c): val_table[c]["strict"]["macro_f1_mean"] for c in cells()
        },
        "protocol_sha256": protocol_sha,
        "test_metrics_computed_before_selection": False,
    }
    atomic_json(report / "selection.json", selection_record)
    print("Chọn theo validation:", selection, flush=True)

    # 2) Test, after the selection file exists.
    test_pred = load_predictions(out, universe, "test", epochs)
    y, videos = universe["test_y"], universe["test_video"]
    test_table, test_common = cell_table(test_pred, y, majority)
    wilor, mediapipe = ("wilor", selection["wilor"]), ("mediapipe", selection["mediapipe"])
    mp_base = ("mediapipe", "baseline")
    hypotheses = [
        ("H1", "WiLoR[chọn] − MediaPipe[chọn]", wilor, mediapipe, "strict"),
        ("H2", "WiLoR[chọn] − MediaPipe[baseline]", wilor, mp_base, "strict"),
        ("H3", "WiLoR[chọn]+dự phòng − MediaPipe[baseline]", wilor, mp_base, "fallback"),
    ]
    confirmatory = []
    for code, label, cell_b, cell_a, rule in hypotheses:
        preds_b, preds_a = comparison_predictions(test_pred, cell_b, cell_a, rule, majority)
        boot = bootstrap(videos, y, preds_b, preds_a)
        test_diff = mean_diff(test_table, cell_b, cell_a, rule, "macro_f1")
        val_diff = mean_diff(val_table, cell_b, cell_a, rule, "macro_f1")
        same_cell = cell_b == cell_a
        supported = (
            not same_cell
            and test_diff > 0
            and boot["ci95_macro_f1"][0] > 0
            and np.sign(val_diff) == np.sign(test_diff)
        )
        confirmatory.append(
            {
                "code": code,
                "comparison": label,
                "B": cell_name(*cell_b),
                "A": cell_name(*cell_a),
                "rule": rule,
                "test_diff_macro_f1_mean_over_seeds": test_diff,
                "test_diff_accuracy_mean_over_seeds": mean_diff(
                    test_table, cell_b, cell_a, rule, "accuracy"
                ),
                "val_diff_macro_f1_mean_over_seeds": val_diff,
                **boot,
                "supported": bool(supported),
            }
        )

    checks = []
    for cell, expected in EXPECTED_TEST_WINDOWS.items():
        produced = int((test_pred[cell][SEEDS[0]] >= 0).sum())
        previous = PREVIOUS[cell]
        row = test_table[cell]["covered"]
        checks.append(
            {
                "cell": cell_name(*cell),
                "test_windows": produced,
                "expected_windows": expected,
                "windows_match": produced == expected,
                "covered_accuracy": row["accuracy_mean"],
                "covered_macro_f1": row["macro_f1_mean"],
                "previous": previous,
            }
        )

    results = {
        "protocol_sha256": protocol_sha,
        "inputs": meta["inputs"],
        "selection": selection_record,
        "universe": {"val": int(len(universe["val_y"])), "test": int(len(y))},
        "common_windows_all_cells": {"val": val_common, "test": test_common},
        "fallback_majority_class": majority,
        "validation": {cell_name(*c): v for c, v in val_table.items()},
        "test": {cell_name(*c): v for c, v in test_table.items()},
        "confirmatory": confirmatory,
        "reproduction_checks": checks,
        "per_class_coverage": meta["per_class_coverage"],
    }
    atomic_json(report / "results.json", results)
    write_csv(report / "cells.csv", val_table, test_table)
    write_report(report / "REPORT.md", results, val_table, test_table, selection)
    print((report / "REPORT.md").read_text(encoding="utf-8"), flush=True)
    if args.archive:
        from integrations.wilor.kaggle_runtime import save_training

        save_training(out, args.archive, out / "grid_inputs", ROOT)


def restore(args):
    """Resume: restore finished runs from an earlier session's checkpoint ZIP (after prepare)."""
    from integrations.wilor.kaggle_runtime import restore_training

    restore_training(args.archive, args.out, Path(args.out) / "grid_inputs", ROOT)
    done = len(list(Path(args.out).glob("runs/*/*/done.json")))
    print(f"Khôi phục xong: {done} lượt train đã hoàn tất", flush=True)


def write_csv(path, val_table, test_table):
    header = ["part", "extractor", "policy", "coverage"]
    for rule in RULES:
        header += [f"{rule}_acc_mean", f"{rule}_acc_std", f"{rule}_f1_mean", f"{rule}_f1_std"]
    lines = [",".join(header)]
    for part, table in (("val", val_table), ("test", test_table)):
        for extractor, policy in cells():
            row = table[(extractor, policy)]
            values = [part, extractor, policy, f"{row['coverage']:.6f}"]
            for rule in RULES:
                r = row[rule]
                values += [
                    f"{r['accuracy_mean']:.6f}",
                    f"{r['accuracy_std']:.6f}",
                    f"{r['macro_f1_mean']:.6f}",
                    f"{r['macro_f1_std']:.6f}",
                ]
            lines.append(",".join(values))
    temporary = path.with_name(path.name + ".part")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_report(path, results, val_table, test_table, selection):
    u = results["universe"]
    common = results["common_windows_all_cells"]
    lines = [
        "# Chính sách nội suy × extractor trên cùng tập cửa sổ",
        "",
        f"Giao thức `POLICY_PROTOCOL.md`, SHA-256 `{results['protocol_sha256'][:16]}…`. "
        "CNN cấu hình bài báo, 5 seed, mọi ô train lại trong cùng phiên. "
        "Giá trị: trung bình ± độ lệch chuẩn mẫu qua 5 seed, đơn vị %.",
        "",
        f"Tập chung U: **{u['val']}** cửa sổ validation, **{u['test']}** cửa sổ test "
        f"(mọi khung cuối có nhãn, không phụ thuộc có tay). Giao chung cả 6 ô: "
        f"{common['val']} (val), {common['test']} (test). Lớp đa số dùng làm dự phòng cuối: "
        f"{results['fallback_majority_class']}.",
        "",
        "## 1. Validation — dùng để chọn chính sách",
        "",
        markdown_table(val_table, ("strict", "fallback"), "val"),
        "",
        f"**Chọn (macro-F1 Nghiêm cao nhất trên validation):** "
        f"WiLoR → {LABELS[selection['wilor']]}; MediaPipe → {LABELS[selection['mediapipe']]}.",
        "",
        "## 2. Test — so sánh khẳng định",
        "",
        "| Mã | So sánh | Quy tắc | Δ macro-F1 test | CI95 (video) | Δ accuracy test | "
        "Δ macro-F1 val | Video tốt hơn / kém hơn | Kết luận |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    for c in results["confirmatory"]:
        lo, hi = c["ci95_macro_f1"]
        verdict = "**ủng hộ**" if c["supported"] else "không đủ bằng chứng"
        if c["A"] == c["B"]:
            verdict = "cùng một ô (không so sánh)"
        lines.append(
            f"| {c['code']} | {c['comparison']} | {RULE_LABELS[c['rule']]} | "
            f"{100 * c['test_diff_macro_f1_mean_over_seeds']:+.2f} | "
            f"[{100 * lo:+.2f}; {100 * hi:+.2f}] | "
            f"{100 * c['test_diff_accuracy_mean_over_seeds']:+.2f} | "
            f"{100 * c['val_diff_macro_f1_mean_over_seeds']:+.2f} | "
            f"{c['videos_better']} / {c['videos_worse']} (trên {c['videos']}) | {verdict} |"
        )
    lines += [
        "",
        "Ủng hộ khi Δ test > 0, CI95 test không chứa 0 và Δ validation cùng dấu. "
        "CI bootstrap theo video, gộp 5 seed; có điều kiện theo các model đã train.",
        "",
        "## 3. Test — mọi ô, mọi quy tắc (mô tả)",
        "",
        markdown_table(test_table, RULES, "test"),
        "",
        "Chỉ cột **Nghiêm** và **Dự phòng** chấm mọi phương pháp trên cùng toàn bộ U. "
        "Cột *Chỉ phần phủ* mỗi ô có mẫu số riêng, không dùng để xếp hạng. "
        "Cột *Giao chung 6 ô* so chất lượng bộ phân loại trên cửa sổ mọi ô đều có.",
        "",
        "## 4. Kiểm tra tái lập",
        "",
        "| Ô | Cửa sổ test | Kỳ vọng | Chỉ phần phủ Acc / F1 (lần này) | Số cũ |",
        "|---|---:|---:|---|---|",
    ]
    for check in results["reproduction_checks"]:
        prev = check["previous"]
        mark = "" if check["windows_match"] else " ⚠"
        lines.append(
            f"| {check['cell']} | {check['test_windows']}{mark} | {check['expected_windows']} | "
            f"{pct(check['covered_accuracy'])} / {pct(check['covered_macro_f1'])} | "
            f"{prev['accuracy']:.2f} / {prev['macro_f1']:.2f} ({prev['source']}) |"
        )
    lines += [
        "",
        "## 5. Độ phủ theo lớp trên test",
        "",
        "| Ô | " + " | ".join(f"Lớp {k}" for k in range(NUM_CLASSES)) + " |",
        "|---|" + "---:|" * NUM_CLASSES,
    ]
    for extractor, policy in cells():
        values = results["per_class_coverage"]["test"][cell_name(extractor, policy)]
        lines.append(
            f"| {LABELS[extractor]} — {LABELS[policy]} | "
            + " | ".join(f"{v:.0%}" for v in values)
            + " |"
        )
    lines += [
        "",
        "## Giới hạn",
        "",
        "- Test đã được xem một lần ở notebook 02; đây là bằng chứng tiếp theo trên cùng chia video.",
        "- `short_gap` đổi cả giới hạn khoảng trống và thêm cờ nội suy.",
        "- WiLoR (tọa độ 3D model) và MediaPipe (tọa độ ảnh): so sánh pipeline hoàn chỉnh.",
        "- Checkpoint chọn trên cửa sổ validation của từng ô, không trên U.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("prepare", "restore", "train", "evaluate"), required=True
    )
    parser.add_argument("--wilor-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extractor", choices=EXTRACTORS)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--archive", type=Path, help="Checkpoint ZIP updated after each seed")
    parser.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args)
    elif args.phase == "restore":
        if not args.archive:
            parser.error("restore needs --archive")
        restore(args)
    elif args.phase == "train":
        if not (args.extractor and args.policy):
            parser.error("train needs --extractor and --policy")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

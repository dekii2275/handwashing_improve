"""Fixed CNN experiment: validation-only smoke, five fixed seeds, paired comparison."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from integrations.wilor.export_cache import atomic_json
from reproduction.common import LANDMARK_DIR, RESULTS_DIR, SPLIT_FILE, load_split, sha256_file
from reproduction.data import WindowTensor, load_dataset, resolve_imputation_policy
from reproduction.train import (
    PAPER_BEST,
    TRAIN_DEFAULTS,
    get_device,
    metrics,
    predict,
    run_id,
    train_one,
)

SEEDS = (42, 100, 2026, 7, 1234)


def configuration(seed=42, epochs=100):
    return {
        **TRAIN_DEFAULTS,
        **{k: v for k, v in PAPER_BEST["cnn"].items() if not k.startswith("paper_")},
        "seed": seed,
        "epochs": epochs,
        "imputation_policy": "single_observed_hand",
    }


def prediction_keys(video, frame):
    keys = list(zip(np.asarray(video).astype(str).tolist(), np.asarray(frame).astype(int).tolist()))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (video, frame) prediction keys")
    return keys


def paired_indices(first, second):
    lookup = {key: i for i, key in enumerate(second)}
    first_indices = [i for i, key in enumerate(first) if key in lookup]
    return np.asarray(first_indices, dtype=np.int64), np.asarray(
        [lookup[first[i]] for i in first_indices], dtype=np.int64
    )


def smoke_gate(history):
    losses = np.asarray([row["train_loss"] for row in history], dtype=float)
    if len(losses) < 2 or not np.isfinite(losses).all() or losses[-1] >= losses[0]:
        raise RuntimeError("Smoke gate failed: expected finite loss decreasing over the short run")
    return {"passed": True, "train_losses": losses.tolist(), "test_evaluated": False}


def run_training(cache, out, stage, split_path=None, seeds=None):
    import torch

    if resolve_imputation_policy(cache) != "single_observed_hand":
        raise ValueError(
            "This experiment requires observed-only WiLoR caches and the single-hand policy"
        )
    split = json.loads(split_path.read_text(encoding="utf-8")) if split_path else load_split()
    evaluate_test = stage == "train"
    if seeds is not None:
        seeds = tuple(int(seed) for seed in seeds)
        if not evaluate_test or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("A seed subset is only valid for the fixed 100-epoch training stage")
        if not set(seeds) <= set(SEEDS):
            raise ValueError(f"Seeds must come from the fixed list {SEEDS}")
    device = get_device(False)
    torch.set_num_threads(2)
    if not evaluate_test:
        split = {"train": split["train"], "val": split["val"], "test": []}
    data, scaler = load_dataset(cache, split, "norm_loc", True)
    if any(not np.isfinite(x).all() for part in data.values() for x in part.frames):
        raise ValueError("Nonfinite standardized features")
    stage_out = out / ("runs" if evaluate_test else "smoke")
    stage_out.mkdir(parents=True, exist_ok=True)
    # Atomic: several GPU workers may write the same (train-only) scaler concurrently.
    temporary = stage_out / f"scaler.{os.getpid()}.part.npz"
    np.savez_compressed(temporary, mean=scaler.mean_, scale=scaler.scale_)
    os.replace(temporary, stage_out / "scaler.npz")
    provenance = {
        "data_manifest_sha256": sha256_file(cache / "manifest.json"),
        "split_sha256": sha256_file(split_path or SPLIT_FILE),
        "data_source": "WiLoR_3D",
        "test_evaluation": evaluate_test,
    }
    selected_seeds = (seeds or SEEDS) if evaluate_test else (42,)
    for seed in selected_seeds:
        cfg = {**configuration(seed, 100 if evaluate_test else 3), **provenance}
        directory = stage_out / run_id(cfg)
        done = directory / "done.json"
        if done.exists():
            previous = json.loads(done.read_text(encoding="utf-8"))
            if previous["config"] != cfg:
                raise ValueError("Completed experiment has different source/configuration")
        print(f"CNN {stage}: seed={seed}, epochs={cfg['epochs']}, test={evaluate_test}", flush=True)
        train_one(cfg, data, stage_out, device, amp=False, evaluate_test=evaluate_test)
        if not evaluate_test:
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            gate = {**smoke_gate(history), "config": cfg, "test_data_loaded": False}
            if (directory / "probs_test.npz").exists():
                raise ValueError("Validation-only smoke unexpectedly wrote test predictions")
            atomic_json(out / "smoke_gate.json", gate)
            print("SMOKE PASSED: finite decreasing training loss; test untouched", flush=True)


def compare(cache, out):
    import torch

    from reproduction.models import build_model

    torch.set_num_threads(2)
    device = get_device(False)
    split = load_split()
    baseline_manifest = json.loads((LANDMARK_DIR / "manifest.json").read_text(encoding="utf-8"))
    for part in ("train", "val", "test"):
        for record in split[part]:
            stem = record["video_stem"]
            if (
                sha256_file(LANDMARK_DIR / f"{stem}.npz")
                != baseline_manifest["videos"][stem]["landmarks_sha256"]
            ):
                raise ValueError("Reference landmark cache changed before comparison")
    baseline_data, _ = load_dataset(
        LANDMARK_DIR, split, "norm_loc", True, imputation_policy="baseline"
    )
    baseline_test = WindowTensor(baseline_data["test"], 48, device)
    baseline_videos = np.asarray(baseline_data["test"].stems)[baseline_test.video_index]
    baseline_keys = prediction_keys(baseline_videos, baseline_test.local_end)
    baseline_y = baseline_test.targets.cpu().numpy()
    total_possible = sum(max(0, len(y) - 47) for y in baseline_data["test"].labels)
    per_seed = []
    for seed in SEEDS:
        wilor_dir = out / "runs" / run_id(configuration(seed))
        result = json.loads((wilor_dir / "done.json").read_text(encoding="utf-8"))
        if result["config"]["data_manifest_sha256"] != sha256_file(cache / "manifest.json"):
            raise ValueError("WiLoR training cache changed before comparison")
        with np.load(wilor_dir / "probs_test.npz", allow_pickle=False) as wilor:
            wilor_keys = prediction_keys(wilor["video"], wilor["frame"])
            wilor_y = wilor["y"].copy()
            wilor_pred = wilor["pred"].copy()
        reference_cfg = {**configuration(seed), "imputation_policy": "baseline"}
        reference_dir = RESULTS_DIR / run_id(reference_cfg)
        reference_result = json.loads((reference_dir / "done.json").read_text(encoding="utf-8"))
        with np.load(reference_dir / "probs_test.npz", allow_pickle=False) as saved:
            if prediction_keys(saved["video"], saved["frame"]) != baseline_keys:
                raise ValueError("Reconstructed reference windows differ from saved baseline")
            np.testing.assert_array_equal(saved["y"], baseline_y)
        checkpoint_path = reference_dir / "best_model.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = build_model(reference_cfg, checkpoint["info"]["input_dim"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        baseline_pred = predict(model, baseline_test).argmax(axis=1)
        wi, bi = paired_indices(wilor_keys, baseline_keys)
        if len(wi) == 0:
            raise ValueError("No common test windows for comparison")
        np.testing.assert_array_equal(wilor_y[wi], baseline_y[bi])
        per_seed.append(
            {
                "seed": seed,
                "common_windows": len(wi),
                "wilor_own_windows": metrics(wilor_y, wilor_pred),
                "mediapipe_own_windows": metrics(baseline_y, baseline_pred),
                "mediapipe_saved_reference": reference_result["test"],
                "wilor_common_windows": metrics(wilor_y[wi], wilor_pred[wi]),
                "mediapipe_common_windows": metrics(baseline_y[bi], baseline_pred[bi]),
                "baseline_checkpoint_sha256": sha256_file(checkpoint_path),
            }
        )
        print(f"COMPARE seed={seed}: common={len(wi)}", flush=True)
        del model, checkpoint
        torch.cuda.empty_cache()
    aggregate = {}
    for method in ("wilor", "mediapipe"):
        for scope in ("own_windows", "common_windows"):
            name = f"{method}_{scope}"
            aggregate[name] = {
                metric: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
                for metric in ("accuracy", "macro_f1")
                for values in ([r[name][metric] for r in per_seed],)
            }
    summary = {
        "seeds": list(SEEDS),
        "config": configuration(),
        "per_seed": per_seed,
        "wilor_manifest_sha256": sha256_file(cache / "manifest.json"),
        "aggregate": aggregate,
        "possible_test_windows": total_possible,
        "test_window_coverage": {
            "wilor": per_seed[0]["wilor_own_windows"]["n_windows"] / total_possible,
            "mediapipe": per_seed[0]["mediapipe_own_windows"]["n_windows"] / total_possible,
            "common": per_seed[0]["common_windows"] / total_possible,
        },
        "checkpoint_selection": "validation_macro_f1",
        "test_used_for_configuration_selection": False,
        "comparison_scope": "complete pipelines; coordinate systems and imputation policies differ",
        "reference_predictions": "recomputed FP32 from original checkpoints, not rounded probability argmax",
    }
    atomic_json(out / "comparison.json", summary)
    rows = []
    for name, item in aggregate.items():
        rows.append(
            f"| {name} | {100 * item['accuracy']['mean']:.2f} ± {100 * item['accuracy']['std']:.2f} | {100 * item['macro_f1']['mean']:.2f} ± {100 * item['macro_f1']['std']:.2f} |"
        )
    (out / "REPORT.md").write_text(
        "# CNN từ landmark WiLoR: kết quả so sánh\n\n"
        "Cấu hình cố định trước khi đánh giá test: norm_loc, 48 khung, 2 Conv1D, 64 filters, kernel 3, "
        "average pooling, Adam 0,001, batch 256, 100 epoch, 5 seed. Chọn checkpoint theo validation Macro-F1.\n\n"
        "| Phương pháp/phạm vi | Accuracy (%) | Macro-F1 (%) |\n|---|---:|---:|\n"
        + "\n".join(rows)
        + f"\n\nSố cửa sổ test có thể tạo: {total_possible}; giao hai phương pháp: {per_seed[0]['common_windows']}. "
        "Thống kê là trung bình ± độ lệch chuẩn mẫu qua 5 seed trên cùng chia video.\n\n"
        "`own_windows` đánh giá trên cửa sổ riêng của mỗi pipeline; `common_windows` dùng cùng video/khung cuối và nhãn. "
        "So sánh hai pipeline hoàn chỉnh, không tách riêng ảnh hưởng extractor: WiLoR dùng 3D model và chỉ nội suy khi "
        "có một tay quan sát; MediaPipe giữ tọa độ ảnh và nội suy baseline. Không có ground truth khớp để suy ra độ chính xác xương.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "compare"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split",
        type=Path,
        help="Optional technical self-check split; production uses fixed canonical split",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        compare(args.cache, args.out)
    else:
        run_training(args.cache, args.out, args.stage, args.split)

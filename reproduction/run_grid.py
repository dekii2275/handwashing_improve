"""Bước 5 - Chạy lưới thí nghiệm của bài báo (Mục 3.6: 96 cấu hình / kiến trúc).

Lưới mỗi kiến trúc = 6 biểu diễn x 2 (có/không nội suy) x siêu tham số x độ dài cửa sổ:
  LSTM: hidden {64,128} x layers {2,3}   x T {15,30}  -> 96
  GRU : hidden {128,256} x layers {1,2}  x T {24,48}  -> 96
  CNN : filters {64,128} x kernel {3,5}  x T {24,48}, layers = 2 -> 96
        (Bảng 3 ghi layers {2,3}, nhưng văn bản ghi 2 lớp và chỉ 2 lớp mới cho đúng 96;
         thêm --cnn-layers 2 3 nếu muốn đủ 192.)

Có thể dừng bất kỳ lúc nào; lần chạy sau bỏ qua cấu hình đã xong (có done.json).

Ví dụ:
    python -m reproduction.run_grid --stage paper-best --seeds 42 100 2026 7 1234   # nên chạy trước
    python -m reproduction.run_grid --stage full --arch cnn                          # lưới CNN
    python -m reproduction.run_grid --stage full                                     # cả 288 cấu hình
    python -m reproduction.run_grid --stage full --dry-run                           # chỉ liệt kê
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.common import LANDMARK_DIR, RESULTS_DIR, load_split  # noqa: E402
from reproduction.data import FEATURE_SETS, resolve_imputation_policy  # noqa: E402
from reproduction.train import PAPER_BEST, TRAIN_DEFAULTS, get_device, run_id, train_one  # noqa: E402


def full_grid(archs, seed, cnn_layers=(2,), epochs=100):
    cfgs = []
    for feat, imp in itertools.product(FEATURE_SETS, (True, False)):
        base = {**TRAIN_DEFAULTS, "feature": feat, "impute": imp, "seed": seed, "epochs": epochs}
        if "lstm" in archs:
            for hidden, layers, window_size in itertools.product((64, 128), (2, 3), (15, 30)):
                cfgs.append(
                    {**base, "arch": "lstm", "hidden": hidden, "layers": layers, "T": window_size}
                )
        if "gru" in archs:
            for hidden, layers, window_size in itertools.product((128, 256), (1, 2), (24, 48)):
                cfgs.append(
                    {**base, "arch": "gru", "hidden": hidden, "layers": layers, "T": window_size}
                )
        if "cnn" in archs:
            for filters, kernel, window_size, layers in itertools.product(
                (64, 128), (3, 5), (24, 48), cnn_layers
            ):
                cfgs.append(
                    {
                        **base,
                        "arch": "cnn",
                        "filters": filters,
                        "kernel": kernel,
                        "T": window_size,
                        "layers": layers,
                    }
                )
    return cfgs


def paper_best(archs, seeds, epochs=100):
    out = []
    for a in archs:
        for s in seeds:
            c = {k: v for k, v in PAPER_BEST[a].items() if not k.startswith("paper_")}
            out.append({**TRAIN_DEFAULTS, **c, "seed": s, "epochs": epochs})
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stage", choices=["paper-best", "full"], required=True)
    ap.add_argument(
        "--arch", nargs="+", default=["cnn", "gru", "lstm"], choices=["cnn", "gru", "lstm"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--cnn-layers", nargs="+", type=int, default=[2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--landmarks", type=Path, default=LANDMARK_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.stage == "paper-best":
        cfgs = paper_best(a.arch, a.seeds, a.epochs)
    else:
        cfgs = [c for s in a.seeds for c in full_grid(a.arch, s, tuple(a.cnn_layers), a.epochs)]
    policy = resolve_imputation_policy(a.landmarks)
    if policy != "baseline":
        for cfg in cfgs:
            cfg["imputation_policy"] = policy
    # gom theo (biểu diễn, nội suy) để chỉ nạp dữ liệu một lần cho mỗi nhóm
    cfgs.sort(key=lambda c: (c["feature"], c["impute"], c["arch"], c["T"]))
    todo = [c for c in cfgs if not (a.out / run_id(c) / "done.json").exists()]
    print(f"{len(cfgs)} cấu hình, đã xong {len(cfgs) - len(todo)}, còn {len(todo)}", flush=True)
    if a.dry_run:
        for c in todo:
            print(" ", run_id(c))
        return

    from reproduction.data import load_dataset

    device = get_device(a.allow_cpu)
    split = load_split()
    cache_key, data = None, None
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        key = (c["feature"], c["impute"], c.get("flags_as_features", False))
        if key != cache_key:
            data, _ = load_dataset(a.landmarks, split, *key)
            cache_key = key
        print(f"\n[{i}/{len(todo)}] ({(time.time() - t0) / 60:.0f} phút)", flush=True)
        try:
            train_one(c, data, a.out, device, amp=a.amp)
        except RuntimeError as e:  # vd. tập rỗng: ghi lại rồi chạy tiếp
            print(f"  [!] bỏ qua {run_id(c)}: {e}", flush=True)
    print(
        f"\nXong sau {(time.time() - t0) / 3600:.1f} giờ. Tổng hợp: python -m reproduction.summarize"
    )


if __name__ == "__main__":
    main()

"""Bước 6 - Tổng hợp kết quả, so sánh với Bảng 4 bài báo.

    python -m reproduction.summarize

Ghi results_repro/all_runs.csv và in ba bảng:
  (a) cấu hình tốt nhất của bài báo, trung bình ± độ lệch chuẩn theo seed;
  (b) cấu hình tốt nhất mỗi kiến trúc khi CHỌN THEO VALIDATION (cách làm đúng);
  (c) cấu hình tốt nhất mỗi kiến trúc khi chọn theo test - chỉ để đối chiếu,
      không dùng làm kết luận hoặc suy đoán tiêu chí chọn mô hình của tác giả.
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.common import RESULTS_DIR  # noqa: E402
from reproduction.train import PAPER_BEST  # noqa: E402


def load_runs(root: Path):
    import pandas as pd

    rows = []
    for f in sorted(Path(root).glob("*/done.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        rows.append(
            {
                "run_id": r["run_id"],
                "arch": c["arch"],
                "feature": c["feature"],
                "impute": c["impute"],
                "T": c["T"],
                "hidden": c.get("hidden"),
                "filters": c.get("filters"),
                "kernel": c.get("kernel"),
                "layers": c["layers"],
                "seed": c["seed"],
                "epochs": c["epochs"],
                "selected_epoch": r["selected_epoch"],
                "train_windows": r["windows"]["train"],
                "test_windows": r["windows"]["test"],
                "val_f1": 100 * r["val"]["macro_f1"],
                "val_acc": 100 * r["val"]["accuracy"],
                "test_f1": 100 * r["test"]["macro_f1"],
                "test_acc": 100 * r["test"]["accuracy"],
                "config_key": r["run_id"].rsplit("__s", 1)[0],
            }
        )
    return pd.DataFrame(rows)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR
    df = load_runs(root)
    if df.empty:
        print(f"Chưa có kết quả trong {root}")
        return
    df.to_csv(root / "all_runs.csv", index=False)
    pd_fmt = lambda x: f"{x:.2f}"  # noqa: E731

    print("(a) Cấu hình tốt nhất của bài báo (trung bình ± std theo seed)")
    for arch, pb in PAPER_BEST.items():
        mask = (
            (df.arch == arch)
            & (df.feature == pb["feature"])
            & (df.impute == pb["impute"])
            & (df["T"] == pb["T"])
            & (df.layers == pb["layers"])
            & (df.epochs == 100)
        )
        mask &= (
            (df.hidden == pb["hidden"])
            if arch != "cnn"
            else ((df.filters == pb["filters"]) & (df.kernel == pb["kernel"]))
        )
        s = df[mask]
        if s.empty:
            print(f"  {arch:4s}: chưa chạy")
            continue
        print(
            f"  {arch:4s}: test F1 {s.test_f1.mean():.2f} ± {s.test_f1.std(ddof=1) if len(s) > 1 else 0:.2f}"
            f" | acc {s.test_acc.mean():.2f} ± {s.test_acc.std(ddof=1) if len(s) > 1 else 0:.2f}"
            f" | n={len(s)} seed | bài báo: F1 {pb['paper_f1']}, acc {pb['paper_acc']}"
        )

    g = (
        df.groupby(["arch", "config_key"])
        .agg(
            n=("seed", "size"),
            val_f1=("val_f1", "mean"),
            test_f1=("test_f1", "mean"),
            test_acc=("test_acc", "mean"),
            test_f1_std=("test_f1", "std"),
        )
        .reset_index()
    )
    print("\n(b) Tốt nhất mỗi kiến trúc khi chọn theo VALIDATION")
    print(g.loc[g.groupby("arch").val_f1.idxmax()].to_string(index=False, float_format=pd_fmt))
    print("\n(c) Tốt nhất mỗi kiến trúc khi chọn theo TEST (chỉ để đối chiếu với bài báo)")
    print(g.loc[g.groupby("arch").test_f1.idxmax()].to_string(index=False, float_format=pd_fmt))
    print("\nSố cấu hình đã chạy theo kiến trúc:", g.groupby("arch").size().to_dict())
    print(f"Đã ghi {root / 'all_runs.csv'}")


if __name__ == "__main__":
    main()

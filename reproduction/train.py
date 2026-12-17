"""Bước 4 - Huấn luyện / đánh giá một cấu hình (Mục 3.6 bài báo).

Adam lr=1e-3, batch 256, 100 epoch, CrossEntropy không trọng số, không weight decay,
không scheduler. Chọn checkpoint có macro-F1 cao nhất trên validation, rồi đánh giá test.

Chạy một cấu hình tốt nhất của bài báo:
    python -m reproduction.train --preset cnn --seed 42
Chạy cấu hình tùy ý:
    python -m reproduction.train --arch gru --feature norm_zoom --no-impute --T 48 --hidden 128 --layers 2
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.common import LANDMARK_DIR, NUM_CLASSES, RESULTS_DIR, load_split  # noqa: E402

# Cấu hình tốt nhất từng kiến trúc theo Mục 4.1-4.3 và Bảng 4.
PAPER_BEST = {
    "lstm": dict(
        arch="lstm",
        feature="raw",
        impute=True,
        T=30,
        hidden=64,
        layers=2,
        paper_acc=65.9,
        paper_f1=65.7,
    ),
    "gru": dict(
        arch="gru",
        feature="norm_zoom",
        impute=False,
        T=48,
        hidden=128,
        layers=2,
        paper_acc=69.7,
        paper_f1=68.1,
    ),
    "cnn": dict(
        arch="cnn",
        feature="norm_loc",
        impute=True,
        T=48,
        filters=64,
        kernel=3,
        layers=2,
        paper_acc=70.3,
        paper_f1=70.5,
    ),
}
TRAIN_DEFAULTS = dict(
    epochs=100, lr=1e-3, batch_size=256, seed=42, pooling="avg", flags_as_features=False
)


def write_json(path, value, indent=2):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=indent, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_id(cfg: dict) -> str:
    imp = "imp" if cfg["impute"] else "noimp"
    if cfg["arch"] == "cnn":
        arch = f"cnn_f{cfg['filters']}_k{cfg['kernel']}_l{cfg['layers']}"
        if cfg.get("pooling", "avg") != "avg":
            arch += f"_{cfg['pooling']}"
    else:
        arch = f"{cfg['arch']}_h{cfg['hidden']}_l{cfg['layers']}"
    extra = "_flags" if cfg.get("flags_as_features") else ""
    if cfg["impute"] and cfg.get("imputation_policy", "baseline") != "baseline":
        extra += "_" + cfg["imputation_policy"]
    ep = "" if cfg["epochs"] == 100 else f"_e{cfg['epochs']}"
    return f"{arch}__{cfg['feature']}_{imp}_T{cfg['T']}{extra}{ep}__s{cfg['seed']}"


def set_seed(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y, p):
    import warnings

    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

    labels = list(range(NUM_CLASSES))
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "per_class_f1": f1_score(y, p, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
        "n_windows": int(len(y)),
    }


def predict(model, wt, batch_size=1024):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in wt.batches(batch_size):
            prob = torch.softmax(model(x).float(), dim=1)
            if not torch.isfinite(prob).all():
                raise FloatingPointError("Nonfinite prediction probabilities")
            out.append(prob)
    return torch.cat(out).cpu().numpy()


def train_one(
    cfg: dict, datasets: dict, out_root: Path, device, amp=False, verbose=True, evaluate_test=True
):
    """datasets: kết quả load_dataset cho đúng (feature, impute) của cfg."""
    import torch
    from torch import nn

    from reproduction.data import WindowTensor
    from reproduction.models import build_model

    out = Path(out_root) / run_id(cfg)
    if (out / "done.json").exists():
        previous = json.loads((out / "done.json").read_text(encoding="utf-8"))
        if previous.get("evaluate_test", True) != evaluate_test:
            raise ValueError("Completed run uses a different test-evaluation mode")
        return previous
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    selected_parts = ("train", "val", "test") if evaluate_test else ("train", "val")
    parts = {k: WindowTensor(datasets[k], cfg["T"], device) for k in selected_parts}
    if min(len(w) for w in parts.values()) == 0:
        raise RuntimeError(f"Tập con rỗng sau khi lọc cửa sổ: {run_id(cfg)}")
    input_dim = parts["train"].frames.shape[1]
    model = build_model(cfg, input_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "config": cfg,
        "run_id": run_id(cfg),
        "input_dim": int(input_dim),
        "n_params": int(n_params),
        "windows": {k: len(v) for k, v in parts.items()},
        "device": str(device),
        "torch": torch.__version__,
        "amp": amp,
        "evaluate_test": evaluate_test,
    }
    write_json(out / "config.json", info)
    if verbose:
        print(f"== {run_id(cfg)} | windows {info['windows']} | params {n_params}", flush=True)

    best_f1, best_epoch, best_state, history = -1.0, 0, None, []
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in parts["train"].batches(cfg["batch_size"], shuffle=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        val_pred = predict(model, parts["val"]).argmax(1)
        vm = metrics(parts["val"].targets.cpu().numpy(), val_pred)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tot / n,
                "val_accuracy": vm["accuracy"],
                "val_macro_f1": vm["macro_f1"],
                "time_s": round(time.time() - t0, 1),
            }
        )
        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch = vm["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == cfg["epochs"]):
            print(
                f"  ep {epoch:3d} loss {tot / n:.4f} val_f1 {vm['macro_f1']:.4f} "
                f"best {best_f1:.4f}@{best_epoch} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        write_json(out / "history.json", history, indent=1)

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "epoch": best_epoch, "info": info}, out / "best_model.pt")
    result = {
        "run_id": run_id(cfg),
        "config": cfg,
        "selected_epoch": best_epoch,
        "train_time_s": round(time.time() - t0, 1),
        "windows": info["windows"],
        "n_params": n_params,
        "evaluate_test": evaluate_test,
    }
    for part in ("val", "test") if evaluate_test else ("val",):
        w = parts[part]
        prob = predict(model, w)
        y = w.targets.cpu().numpy()
        result[part] = metrics(y, prob.argmax(1))
        stems = np.array(datasets[part].stems)
        np.savez_compressed(
            out / f"probs_{part}.npz",
            prob=prob.astype(np.float16),
            pred=prob.argmax(1).astype(np.int16),
            y=y,
            video=stems[w.video_index],
            frame=w.local_end,
        )
    write_json(out / "done.json", result)
    if verbose:
        test_message = (
            f" | TEST acc {result['test']['accuracy']:.4f} F1 {result['test']['macro_f1']:.4f}"
            if evaluate_test
            else " | validation only; test not evaluated"
        )
        print(
            f"  -> chọn epoch {best_epoch}: val F1 {result['val']['macro_f1']:.4f}{test_message}",
            flush=True,
        )
    del parts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def get_device(allow_cpu: bool):
    import torch

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if not allow_cpu:
        raise SystemExit(
            "Không thấy GPU CUDA. Thêm --allow-cpu nếu thật sự muốn chạy CPU (rất chậm)."
        )
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--preset", choices=list(PAPER_BEST))
    ap.add_argument("--arch", choices=["lstm", "gru", "cnn"])
    ap.add_argument("--feature", default="norm_loc")
    ap.add_argument("--no-impute", action="store_true")
    ap.add_argument("--T", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--pooling", choices=["avg", "max"], default="avg")
    ap.add_argument("--flags-as-features", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--landmarks", type=Path, default=LANDMARK_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--amp", action="store_true", help="mixed precision (nhanh hơn, lệch bài báo)")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()

    if a.preset:
        cfg = {k: v for k, v in PAPER_BEST[a.preset].items() if not k.startswith("paper_")}
    elif a.arch:
        cfg = dict(arch=a.arch, feature=a.feature, impute=not a.no_impute, T=a.T, layers=a.layers)
        if a.arch == "cnn":
            cfg.update(filters=a.filters, kernel=a.kernel)
        else:
            cfg.update(hidden=a.hidden)
    else:
        ap.error("cần --preset hoặc --arch")
    cfg = {**TRAIN_DEFAULTS, **cfg, "epochs": a.epochs, "seed": a.seed}
    if cfg["arch"] == "cnn":
        cfg["pooling"] = a.pooling
    cfg["flags_as_features"] = a.flags_as_features

    from reproduction.data import load_dataset, resolve_imputation_policy

    policy = resolve_imputation_policy(a.landmarks)
    if policy != "baseline":
        cfg["imputation_policy"] = policy

    device = get_device(a.allow_cpu)
    data, _ = load_dataset(
        a.landmarks, load_split(), cfg["feature"], cfg["impute"], cfg["flags_as_features"]
    )
    train_one(cfg, data, a.out, device, amp=a.amp)


if __name__ == "__main__":
    main()

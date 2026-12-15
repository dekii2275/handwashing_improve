"""Export WiLoR skeletons for an image or sampled video frames, without mesh rendering."""

import argparse
import gc
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party" / "WiLoR"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
os.environ.setdefault("PYOPENGL_PLATFORM", "win32" if os.name == "nt" else "egl")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".venv-wilor" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv-wilor" / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from integrations.wilor.manage import SPEC, sha256, verified  # noqa: E402

BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def load_models(device):
    for asset in SPEC["assets"].values():
        if not verified(SOURCE / asset["path"], asset):
            raise RuntimeError(f"Missing or invalid official weight: {asset['path']}")
    mano = SOURCE / SPEC["manual_asset"]["path"]
    if not mano.is_file():
        raise FileNotFoundError(mano)
    import pyglet

    pyglet.options["shadow_window"] = False
    from ultralytics import YOLO
    from wilor.configs import get_config
    from wilor.models import WiLoR

    # These are the verified official model files. Limit pickle compatibility to loading them.
    with patch("torch.load", partial(torch.load, weights_only=False)):
        detector = YOLO(str(SOURCE / SPEC["assets"]["detector"]["path"])).to(device)
    cfg = get_config(str(SOURCE / "pretrained_models" / "model_config.yaml"))
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    cfg.MANO.DATA_DIR = str(mano.parent)
    cfg.MANO.MODEL_PATH = str(mano.parent)
    cfg.MANO.MEAN_PARAMS = str(mano.parent / "mano_mean_params.npz")
    cfg.freeze()
    print("Loading full WiLoR; mesh renderer disabled; batch size 1", flush=True)
    checkpoint = torch.load(
        SOURCE / SPEC["assets"]["model"]["path"],
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    model = WiLoR(cfg, init_renderer=False)
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=False, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint/model mismatch: {incompatible}")
    del checkpoint
    gc.collect()
    model = model.eval().to(device)
    return model, cfg, detector, sha256(mano)


def predict(frame, model, cfg, detector, device, threshold):
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils.renderer import cam_crop_to_full

    detection = detector.predict(frame, conf=threshold, verbose=False, device=device)[0]
    boxes = detection.boxes.xyxy.cpu().numpy()
    sides = detection.boxes.cls.cpu().numpy()
    scores = detection.boxes.conf.cpu().numpy()
    if len(boxes) == 0:
        return []
    dataset = ViTDetDataset(cfg, frame, boxes, sides, rescale_factor=2.0, fp16=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    hands = []
    for index, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.inference_mode():
            output = model(batch)
        side = float(batch["right"][0].item())
        camera = output["pred_cam"].clone()
        camera[:, 1] *= 2 * batch["right"] - 1
        focal = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * batch["img_size"][0].max()
        translation = (
            cam_crop_to_full(
                camera,
                batch["box_center"].float(),
                batch["box_size"].float(),
                batch["img_size"].float(),
                focal,
            )[0]
            .cpu()
            .numpy()
        )
        joints = output["pred_keypoints_3d"][0].cpu().numpy().copy()
        joints[:, 0] *= 2 * side - 1
        camera_joints = joints + translation
        xy = camera_joints[:, :2] / camera_joints[:, 2:3] * float(focal.item())
        xy += np.array([frame.shape[1] / 2, frame.shape[0] / 2])
        if joints.shape != (21, 3) or not np.isfinite(joints).all() or not np.isfinite(xy).all():
            raise RuntimeError("Invalid 21-joint prediction")
        hands.append(
            {
                "side": "Right" if side > 0.5 else "Left",
                "detector_score": float(scores[index]),
                "bbox_xyxy": boxes[index].tolist(),
                "joints_3d_model": joints.tolist(),
                "camera_translation_estimated": translation.tolist(),
                "keypoints_2d_pixels": xy.tolist(),
            }
        )
    return hands


def draw(frame, hands):
    overlay = frame.copy()
    for hand in hands:
        color = (65, 190, 60) if hand["side"] == "Right" else (235, 110, 40)
        points = np.rint(hand["keypoints_2d_pixels"]).astype(int)
        for a, b in BONES:
            cv2.line(overlay, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(overlay, tuple(point), 3, color, -1, cv2.LINE_AA)
        x, y = np.rint(hand["bbox_xyxy"][:2]).astype(int)
        cv2.putText(
            overlay,
            f"{hand['side']} {hand['detector_score']:.2f}",
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if min(args.frames, args.stride) < 1 or args.start_frame < 0:
        parser.error("frames/stride must be positive and start-frame nonnegative")
    if not 0 < args.threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    if not args.input.is_file():
        parser.error(f"Input does not exist: {args.input}")
    if args.out.exists():
        parser.error("Output path already exists; choose a new --out")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required for this smoke test")
    torch.set_num_threads(2)
    device = "cuda:0"
    start = time.perf_counter()
    model, cfg, detector, mano_hash = load_models(device)
    torch.cuda.reset_peak_memory_stats()
    load_s = time.perf_counter() - start
    args.out.mkdir(parents=True)
    records = []
    is_image = args.input.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    cap = None if is_image else cv2.VideoCapture(str(args.input))
    try:
        for number in range(1 if is_image else args.frames):
            index = 0 if is_image else args.start_frame + number * args.stride
            if is_image:
                frame = cv2.imread(str(args.input))
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    break
            if frame is None:
                raise RuntimeError("Could not decode input frame")
            torch.cuda.synchronize()
            tick = time.perf_counter()
            hands = predict(frame, model, cfg, detector, device, args.threshold)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            cv2.imwrite(str(args.out / f"frame_{index:06d}.jpg"), draw(frame, hands))
            records.append({"frame": index, "inference_seconds": elapsed, "hands": hands})
            print(f"Frame {index}: {len(hands)} hands; {elapsed:.3f}s", flush=True)
    finally:
        if cap is not None:
            cap.release()
    result = {
        "input": str(args.input.resolve()),
        "source_commit": SPEC["commit"],
        "weights_sha256": {name: asset["sha256"] for name, asset in SPEC["assets"].items()},
        "detector_class_names": detector.names,
        "mano_sha256": mano_hash,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "model_load_seconds": load_s,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "mode": "full model, fp32, batch 1, no mesh rendering",
        "detector_threshold": args.threshold,
        "rescale_factor": 2.0,
        "sampling": {
            "start_frame": args.start_frame,
            "stride": args.stride,
            "requested_frames": args.frames,
        },
        "frames": records,
        "note": "Sampled frames only; no temporal hand tracking or baseline feature adapter yet.",
    }
    (args.out / "predictions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError("No frames were decoded")
    print(f"Saved {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()

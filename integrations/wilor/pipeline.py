"""Durable local WiLoR -> full audit -> smoke -> five CNN seeds -> paired report.

Run with Python 3.11. The extractor runs in the isolated WiLoR Python 3.10.
State and logs persist on disk. Completed videos/seeds are verified and reused.
"""

import argparse
import html
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from integrations.wilor.export_cache import atomic_json, validate_cache
from reproduction.common import LANDMARK_DIR, ROOT, SPLIT_FILE, load_split, sha256_file, video_paths

FROZEN_FILES = (
    "integrations/wilor/pipeline.py",
    "integrations/wilor/export_cache.py",
    "integrations/wilor/infer.py",
    "integrations/wilor/hand_filter.py",
    "integrations/wilor/full_cache_audit.py",
    "integrations/wilor/cnn_experiment.py",
    "integrations/wilor/audit_cache.py",
    "reproduction/data.py",
    "reproduction/models.py",
    "reproduction/train.py",
    "reproduction/common.py",
)
SEEDS = [42, 100, 2026, 7, 1234]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def within_workspace(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT.resolve()) or resolved == ROOT.resolve():
        raise ValueError(f"Output must be a dedicated directory inside the workspace: {resolved}")
    return resolved


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def exclusive_lock(path):
    stream = path.open("a+b")
    try:
        stream.seek(0)
        stream.write(b"1")
        stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("Another pipeline already holds this job lock") from None
    try:
        yield
    finally:
        stream.close()


def verify_record(cache, meta, record):
    stem = record["video_stem"]
    video, annotation = video_paths(record)
    for path, digest in (
        (cache / f"{stem}.npz", meta["landmarks_sha256"]),
        (cache / f"{stem}.audit.json", meta["audit_sha256"]),
        (video, meta["video_sha256"]),
        (annotation, meta["annotation_sha256"]),
    ):
        if sha256_file(path) != digest:
            raise ValueError(f"Checksum changed; refusing to reuse {path}")
    labels = np.array([int(row["code"]) for row in read_json(annotation)["labels"]], dtype=np.int64)
    with np.load(cache / f"{stem}.npz", allow_pickle=False) as arrays:
        validate_cache(arrays, labels)


def quarantine_incomplete(cache, expected, registered):
    """Keep interrupted unregistered outputs; redo only their video on resume."""
    moved = []
    cache = within_workspace(cache)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = cache / ".incomplete" / stamp
    for stem in expected - registered:
        for name in (
            f"{stem}.npz",
            f"{stem}.npz.part",
            f"{stem}.audit.json",
            f"{stem}.audit.json.part",
        ):
            source = cache / name
            if not source.exists():
                continue
            target = destination / name
            if source.resolve().parent != cache or not target.resolve().is_relative_to(cache):
                raise ValueError("Refusing an incomplete-file move outside the cache directory")
            destination.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            moved.append(str(target.relative_to(cache)))
    return moved


def prepare_cache(cache, reuse, records):
    source = read_json(reuse / "manifest.json")
    for name, digest in source["settings"]["code_sha256"].items():
        if sha256_file(ROOT / "integrations/wilor" / name) != digest:
            raise ValueError("Pilot extraction code changed; cannot silently reuse its cache")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "manifest.json"
    manifest = (
        read_json(path)
        if path.exists()
        else {
            "settings": source["settings"],
            "videos": {},
            "reused_from": str(reuse),
        }
    )
    if manifest["settings"] != source["settings"]:
        raise ValueError("Target and pilot cache settings differ")
    lookup = {r["video_stem"]: r for _, r in records}
    if not set(manifest["videos"]).issubset(lookup):
        raise ValueError("Target cache contains videos outside the fixed split")
    moved = quarantine_incomplete(cache, set(lookup), set(manifest["videos"]))
    for stem, meta in manifest["videos"].items():
        verify_record(cache, meta, lookup[stem])
    for stem, meta in source["videos"].items():
        if stem not in lookup:
            raise ValueError("Pilot video is outside the fixed split")
        verify_record(reuse, meta, lookup[stem])
        if stem in manifest["videos"]:
            continue
        for name in (f"{stem}.npz", f"{stem}.audit.json"):
            temporary = cache / (name + ".part")
            shutil.copy2(reuse / name, temporary)
            temporary.replace(cache / name)
        verify_record(cache, meta, lookup[stem])
        manifest["videos"][stem] = {**meta, "reused_cache_from": str(reuse)}
        atomic_json(path, manifest)
    atomic_json(path, manifest)
    return manifest, moved


def preflight(records, reuse):
    import cv2

    baseline = read_json(LANDMARK_DIR / "manifest.json")["videos"]
    pilot = read_json(reuse / "manifest.json")["videos"]
    frames = 0
    remaining = 0
    for index, (_, record) in enumerate(records, 1):
        stem = record["video_stem"]
        video, annotation = video_paths(record)
        expected = baseline[stem]
        for path, digest in (
            (video, expected["video_sha256"]),
            (annotation, expected["annotation_sha256"]),
            (LANDMARK_DIR / f"{stem}.npz", expected["landmarks_sha256"]),
        ):
            if sha256_file(path) != digest:
                raise ValueError(f"Preflight checksum mismatch: {path}")
        labels = read_json(annotation)["labels"]
        capture = cv2.VideoCapture(str(video))
        n, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if n != len(labels) or n != expected["saved_frames"] or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{stem}: frame/label/FPS mismatch before extraction")
        if any(int(row["code"]) not in range(7) for row in labels):
            raise ValueError(f"{stem}: invalid source action labels")
        frames += n
        if stem not in pilot:
            remaining += n
        if index % 20 == 0:
            print(f"PREFLIGHT {index}/{len(records)} source videos verified", flush=True)
    for seed in SEEDS:
        directory = ROOT / "results_repro" / f"cnn_f64_k3_l2__norm_loc_imp_T48__s{seed}"
        for name in ("done.json", "best_model.pt", "probs_test.npz"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing reference artifact: {directory / name}")
    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise RuntimeError("Need at least 2 GiB of free space for cache and experiment artifacts")
    fresh = [m for m in pilot.values() if m["inference_source"] == "fresh_gpu_inference"]
    rate = sum(m["inference_seconds"] for m in fresh) / sum(m["frames"] for m in fresh)
    return {
        "videos": len(records),
        "frames": frames,
        "pilot_videos": len(pilot),
        "remaining_frames_after_pilot": remaining,
        "pilot_seconds_per_frame": rate,
        "estimated_extraction_hours": remaining * rate / 3600,
        "source_hashes_verified": True,
        "fixed_split_sha256": sha256_file(SPLIT_FILE),
    }


class Job:
    def __init__(self, directory, cache, plan):
        self.directory, self.cache, self.plan = directory, cache, plan
        self.state = {
            "pid": os.getpid(),
            "started_utc": utc_now(),
            "state": "running",
            "stage": "preflight",
        }
        self.tail = deque(maxlen=12)
        self.export_started = None
        self.base_frames = 0
        self.current_frame = 0
        self.current_stem = None

    def update(self, **values):
        self.state.update(values)
        self.state["updated_utc"] = utc_now()
        manifest_path = self.cache / "manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            videos = manifest["videos"]
            completed = sum(meta["frames"] for meta in videos.values())
            active = self.current_frame if self.current_stem not in videos else 0
            self.state.update(
                completed_videos=len(videos),
                completed_frames=completed,
                processed_frames=completed + active,
            )
            total = self.state.get("total_frames", 0)
            if total and self.state["stage"] == "extract":
                fresh = completed + active - self.base_frames
                rate = self.state["pilot_seconds_per_frame"]
                if self.export_started and fresh >= 1000:
                    rate = (time.monotonic() - self.export_started) / fresh
                remaining_seconds = max(0, total - completed - active) * rate
                self.state["estimated_extraction_remaining_hours"] = remaining_seconds / 3600
                self.state["estimated_extraction_finish_utc"] = (
                    datetime.now(timezone.utc) + timedelta(seconds=remaining_seconds)
                ).isoformat()
        self.state["recent_log"] = list(self.tail)
        atomic_json(self.directory / "status.json", self.state)
        progress = f"{self.state.get('completed_videos', 0)}/{self.plan['videos']} video · {self.state.get('processed_frames', 0):,}/{self.state.get('total_frames', 0):,} khung"
        eta = self.state.get("estimated_extraction_remaining_hours")
        eta_text = (
            f"Ước tính trích xuất còn {eta:.2f} giờ (cập nhật theo tốc độ thực tế)."
            if eta is not None and self.state["stage"] == "extract"
            else ""
        )
        tail = html.escape("\n".join(self.tail))
        page = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>WiLoR → CNN — tiến độ</title><style>body{{font:16px system-ui;max-width:1100px;margin:28px auto;padding:0 18px;line-height:1.6;background:#f5f7fa;color:#203047}}pre{{white-space:pre-wrap;background:white;padding:16px}}a{{color:#1760a8}}</style>
<h1>WiLoR → CNN</h1><p><strong>{html.escape(self.state["state"])} · {html.escape(self.state["stage"])}</strong></p>
<p>{progress}</p><p>{eta_text}</p><p>Cập nhật UTC: {self.state["updated_utc"]}</p>
<p>Trình tự: kiểm tra nguồn → tái dùng pilot → trích xuất đủ 212 video → kiểm tra cache → train thử 3 epoch chỉ train/validation → CNN 100 epoch × 5 seed → so sánh trên cùng cửa sổ.</p>
<p>0 tay giữ trống; 1 tay chỉ nội suy ô thiếu khi đủ hai mốc; 2 tay giữ nguyên. Chọn checkpoint theo validation Macro-F1.</p>
<p><a href="status.json">Trạng thái chi tiết</a> · <a href="plan.json">Cấu hình cố định</a> · <a href="logs/">Log</a> · <a href="experiment/REPORT.md">Kết quả cuối (khi hoàn tất)</a></p>
<pre>{tail}</pre><p id="age"></p><script>let age=(Date.now()-Date.parse('{self.state["updated_utc"]}'))/1000;if(age>120)document.getElementById('age').textContent='Không có cập nhật gần đây; kiểm tra tiến trình hoặc log.';</script></html>"""
        temporary = self.directory / "index.html.part"
        temporary.write_text(page, encoding="utf-8")
        temporary.replace(self.directory / "index.html")

    def frozen_check(self):
        for name, digest in self.plan["code_sha256"].items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError(
                    f"Code changed during this fixed experiment: {name}; resume with an explicitly reviewed new plan"
                )

    def child(self, stage, command):
        self.frozen_check()
        self.current_frame, self.current_stem = 0, None
        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1",
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
            HW_ROOT=str(ROOT),
            MPLBACKEND="Agg",
            PYOPENGL_PLATFORM="win32" if os.name == "nt" else "egl",
        )
        env["YOLO_CONFIG_DIR"] = str(ROOT / ".venv-wilor/ultralytics")
        env["MPLCONFIGDIR"] = str(ROOT / ".venv-wilor/matplotlib")
        env["TORCH_HOME"] = str(ROOT / ".venv-wilor/torch-cache")
        env["HF_HOME"] = str(ROOT / ".venv-wilor/huggingface")
        log_path = self.directory / "logs" / f"{stage}.log"
        log_path.parent.mkdir(exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            log.write(f"\n=== {utc_now()} {json.dumps(command)} ===\n")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            lines = queue.Queue()

            def reader():
                try:
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            thread = threading.Thread(target=reader, daemon=True)
            thread.start()
            self.update(stage=stage, child_pid=process.pid, child_command=command)
            try:
                ended = False
                while not ended:
                    if (self.directory / "STOP").exists():
                        process.terminate()
                        raise InterruptedError(
                            "STOP requested; current incomplete video/seed will restart on resume"
                        )
                    try:
                        line = lines.get(timeout=5)
                    except queue.Empty:
                        line = ""
                    if line is None:
                        ended = True
                    elif line:
                        log.write(line)
                        print(line.rstrip(), flush=True)
                        self.tail.append(line.rstrip())
                        match = re.match(r"^([^:]+): (\d+)/(\d+) frames$", line.strip())
                        if match:
                            self.current_stem, self.current_frame = (
                                match.group(1),
                                int(match.group(2)),
                            )
                    self.update()
                code = process.wait()
                if code:
                    raise RuntimeError(
                        f"Stage {stage} failed with exit code {code}; inspect {log_path}"
                    )
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                self.update(child_pid=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=ROOT / "results_wilor/cnn_pipeline")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/landmarks_wilor")
    parser.add_argument("--reuse", type=Path, default=ROOT / "data/landmarks_wilor_pilot")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    job_dir, cache, reuse = map(within_workspace, (args.job, args.cache, args.reuse))
    if cache in (LANDMARK_DIR.resolve(), reuse):
        parser.error("Full cache must be separate from the baseline and pilot directories")
    job_dir.mkdir(parents=True, exist_ok=True)
    if args.stop:
        (job_dir / "STOP").write_text(utc_now(), encoding="utf-8")
        print("Stop requested", flush=True)
        return
    with exclusive_lock(job_dir / "pipeline.lock"):
        if (job_dir / "STOP").exists():
            if args.resume:
                (job_dir / "STOP").unlink()
            else:
                raise RuntimeError("STOP marker exists; use --resume when ready")
        split = load_split()
        records = [(part, record) for part in ("train", "val", "test") for record in split[part]]
        plan = {
            "schema_version": 1,
            "videos": len(records),
            "cache": str(cache),
            "reuse": str(reuse),
            "split_sha256": sha256_file(SPLIT_FILE),
            "seeds": SEEDS,
            "epochs": 100,
            "smoke_epochs": 3,
            "smoke_uses_test": False,
            "preset": "cnn",
            "feature": "norm_loc",
            "T": 48,
            "filters": 64,
            "kernel": 3,
            "layers": 2,
            "pooling": "avg",
            "batch_size": 256,
            "lr": 0.001,
            "amp": False,
            "imputation_policy": "single_observed_hand",
            "code_sha256": {name: sha256_file(ROOT / name) for name in FROZEN_FILES},
            "baseline_manifest_sha256": sha256_file(LANDMARK_DIR / "manifest.json"),
        }
        plan_path = job_dir / "plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(
                "Existing job has a different plan/code; choose a new reviewed job directory"
            )
        atomic_json(plan_path, plan)
        job = Job(job_dir, cache, plan)
        try:
            job.update()
            print("Starting source preflight", flush=True)
            checked = preflight(records, reuse)
            atomic_json(job_dir / "preflight.json", checked)
            manifest, moved = prepare_cache(cache, reuse, records)
            job.base_frames = sum(meta["frames"] for meta in manifest["videos"].values())
            job.update(
                total_frames=checked["frames"],
                total_videos=checked["videos"],
                pilot_seconds_per_frame=checked["pilot_seconds_per_frame"],
                quarantined_files=moved,
            )
            job.export_started = time.monotonic()
            job.child(
                "extract",
                [
                    str(ROOT / ".venv-wilor/python.exe"),
                    "-B",
                    "-m",
                    "integrations.wilor.export_cache",
                    "--out",
                    str(cache),
                    "--stems",
                    *[r["video_stem"] for _, r in records],
                ],
            )
            audit_result = job_dir / "audit/summary.json"
            cached_audit = read_json(audit_result) if audit_result.exists() else {}
            if not (
                cached_audit.get("complete")
                and cached_audit.get("verified_pixels")
                and cached_audit.get("manifest_sha256") == sha256_file(cache / "manifest.json")
            ):
                job.child(
                    "audit",
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "integrations.wilor.full_cache_audit",
                        "--cache",
                        str(cache),
                        "--out",
                        str(job_dir / "audit"),
                    ],
                )
            experiment = job_dir / "experiment"
            for stage in ("smoke", "train", "compare"):
                job.child(
                    stage,
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "integrations.wilor.cnn_experiment",
                        "--stage",
                        stage,
                        "--cache",
                        str(cache),
                        "--out",
                        str(experiment),
                    ],
                )
                if stage == "smoke":
                    gate = read_json(experiment / "smoke_gate.json")
                    if (
                        not gate.get("passed")
                        or gate.get("test_evaluated")
                        or gate.get("test_data_loaded")
                    ):
                        raise RuntimeError("Smoke gate did not pass without test access")
            job.frozen_check()
            job.update(state="complete", stage="complete", finished_utc=utc_now())
        except InterruptedError as exc:
            job.update(state="stopped", error=str(exc))
        except BaseException as exc:
            (job_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            job.update(state="failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()

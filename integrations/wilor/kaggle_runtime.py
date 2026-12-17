"""Portable Kaggle shard/checkpoint controller; never starts models off Kaggle."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path, PurePosixPath


def require_kaggle():
    if (
        os.name == "nt"
        or not Path("/kaggle/input").is_dir()
        or not Path("/kaggle/working").is_dir()
    ):
        raise RuntimeError("Kaggle runtime only: refusing model execution on this computer")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def balanced_shards(records, frame_counts, count):
    if count < 1:
        raise ValueError("Shard count must be positive")
    groups, loads = [[] for _ in range(count)], [0] * count
    for record in sorted(records, key=lambda r: (-frame_counts[r["video_stem"]], r["video_stem"])):
        index = min(range(count), key=lambda i: (loads[i], i))
        groups[index].append(record)
        loads[index] += frame_counts[record["video_stem"]]
    return groups, loads


def validate_settings(settings, project):
    from integrations.wilor.hand_filter import FilterConfig

    spec = json.loads((project / "integrations/wilor/upstream.json").read_text())
    bundle = json.loads((project / "bundle_manifest.json").read_text())
    if settings != bundle["cache_settings"]:
        raise ValueError("Checkpoint does not match the complete reviewed cache definition")
    expected = {
        "coordinate_source": "joints_3d_model",
        "interpolation": False,
        "selection_policy": "highest_confidence_per_side_then_geometry_on_overflow",
        "threshold": 0.3,
        "filter": asdict(FilterConfig()),
        "upstream_commit": spec["commit"],
        "mano_sha256": bundle["mano_sha256"],
        "split_sha256": digest(project / "data/split_info.json"),
        "model_config_sha256": digest(
            project / "third_party/WiLoR/pretrained_models/model_config.yaml"
        ),
        "weight_sha256": {k: v["sha256"] for k, v in spec["assets"].items()},
        "code_sha256": {
            name: digest(project / "integrations/wilor" / name)
            for name in ("export_cache.py", "hand_filter.py", "infer.py")
        },
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Checkpoint settings differ from the reviewed bundle: {key}")


def checkpoint(cache, archive, metadata):
    cache, archive = Path(cache), Path(archive)
    manifest_path = cache / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    temporary = archive.with_name(archive.name + ".part")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as target:
        target.writestr(
            "checkpoint_metadata.json",
            json.dumps(
                {
                    "format": "wilor_cache_checkpoint_v1",
                    **metadata,
                    "videos": len(manifest["videos"]),
                    "manifest_sha256": digest(manifest_path),
                },
                indent=2,
            ),
        )
        target.write(manifest_path, "cache/manifest.json")
        for stem, meta in sorted(manifest["videos"].items()):
            for filename, expected in (
                (f"{stem}.npz", meta["landmarks_sha256"]),
                (f"{stem}.audit.json", meta["audit_sha256"]),
            ):
                source = cache / filename
                if digest(source) != expected:
                    raise ValueError(f"Cannot checkpoint a corrupted cache: {filename}")
                target.write(source, "cache/" + filename)
    temporary.replace(archive)


def restore_source(source, target, project, allowed):
    """Read only named cache members; no general-purpose ZIP extraction or pickle."""
    source, target = Path(source), Path(target)
    archive = zipfile.ZipFile(source) if source.is_file() else None
    try:

        def read(name):
            if archive:
                info = archive.getinfo(name)
                if info.file_size > 256 * 1024 * 1024:
                    raise ValueError("Checkpoint member exceeds the per-file size limit")
                return archive.read(name)
            return (source / name).read_bytes()

        metadata = json.loads(read("checkpoint_metadata.json"))
        if metadata.get("format") != "wilor_cache_checkpoint_v1":
            raise ValueError("Not a WiLoR checkpoint archive")
        manifest_bytes = read("cache/manifest.json")
        if hashlib.sha256(manifest_bytes).hexdigest() != metadata["manifest_sha256"]:
            raise ValueError("Checkpoint manifest checksum mismatch")
        incoming = json.loads(manifest_bytes)
        validate_settings(incoming["settings"], project)
        target.mkdir(parents=True, exist_ok=True)
        path = target / "manifest.json"
        current = (
            json.loads(path.read_text())
            if path.exists()
            else {"settings": incoming["settings"], "videos": {}}
        )
        if current["settings"] != incoming["settings"]:
            raise ValueError("Cannot merge caches from different extraction definitions")
        restored = 0
        for stem, meta in incoming["videos"].items():
            if stem not in allowed:
                continue
            if stem in current["videos"]:
                previous = current["videos"][stem]
                if any(previous[key] != meta[key] for key in ("landmarks_sha256", "audit_sha256")):
                    raise ValueError(
                        f"Conflicting checkpoint results for {stem}; do not mix separate reruns"
                    )
            for filename, expected in (
                (f"{stem}.npz", meta["landmarks_sha256"]),
                (f"{stem}.audit.json", meta["audit_sha256"]),
            ):
                destination = target / filename
                if destination.exists():
                    if digest(destination) != expected:
                        raise ValueError(f"Local cache conflict: {filename}")
                    continue
                contents = read("cache/" + filename)
                if hashlib.sha256(contents).hexdigest() != expected:
                    raise ValueError(f"Checkpoint member checksum mismatch: {filename}")
                temporary = destination.with_name(filename + ".part")
                temporary.write_bytes(contents)
                temporary.replace(destination)
            current["videos"][stem] = meta
            restored += 1
            atomic_json(path, current)
        origins = target / "restore_sources.json"
        history = json.loads(origins.read_text()) if origins.exists() else []
        history.append({"source": str(source), "metadata": metadata})
        atomic_json(origins, history)
        return restored
    finally:
        if archive:
            archive.close()


def discover_checkpoints(input_root):
    input_root = Path(input_root)
    sources = list(input_root.rglob("wilor-cache-*.zip"))
    for marker in input_root.rglob("checkpoint_metadata.json"):
        if (marker.parent / "cache/manifest.json").is_file():
            sources.append(marker.parent)
    return sorted(set(sources))


def quarantine_partial(cache, allowed):
    cache = Path(cache).resolve()
    path = cache / "manifest.json"
    registered = set(json.loads(path.read_text())["videos"]) if path.exists() else set()
    destination = cache / ".incomplete" / str(time.time_ns())
    for stem in allowed - registered:
        for filename in (
            f"{stem}.npz",
            f"{stem}.npz.part",
            f"{stem}.audit.json",
            f"{stem}.audit.json.part",
        ):
            source = cache / filename
            if source.exists():
                if source.resolve().parent != cache or not (
                    destination / filename
                ).resolve().is_relative_to(cache):
                    raise ValueError("Unsafe incomplete-file path")
                destination.mkdir(parents=True, exist_ok=True)
                source.replace(destination / filename)


def extract(args):
    require_kaggle()
    from integrations.wilor import export_cache
    from reproduction.common import LANDMARK_DIR, ROOT

    groups, loads = shard_plan(ROOT, args.num_shards)
    if not 0 <= args.shard_index < args.num_shards or not 0.25 <= args.hours <= 11.5:
        raise ValueError("Use a valid shard index and a budget between 0.25 and 11.5 hours")
    records = groups[args.shard_index]
    allowed = {r["video_stem"] for r in records}
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)
    archive = args.out / f"wilor-cache-part-{args.shard_index:02d}.zip"
    quarantine_partial(cache, allowed)
    for source in discover_checkpoints(args.inputs):
        restore_source(source, cache, ROOT, allowed)
    if args.reuse_pilot:
        pilot = ROOT / "data/landmarks_wilor_pilot"
        pilot_manifest = json.loads((pilot / "manifest.json").read_text())
        validate_settings(pilot_manifest["settings"], ROOT)
        path = cache / "manifest.json"
        current = (
            json.loads(path.read_text())
            if path.exists()
            else {"settings": pilot_manifest["settings"], "videos": {}}
        )
        for stem in allowed & set(pilot_manifest["videos"]):
            meta = pilot_manifest["videos"][stem]
            if stem in current["videos"]:
                continue
            for name, expected in (
                (f"{stem}.npz", meta["landmarks_sha256"]),
                (f"{stem}.audit.json", meta["audit_sha256"]),
            ):
                if digest(pilot / name) != expected:
                    raise ValueError("Pilot checksum mismatch")
                shutil.copy2(pilot / name, cache / name)
            current["videos"][stem] = {
                **meta,
                "reused_from": "Windows pilot; see bundled original manifest runtime",
            }
        atomic_json(path, current)
    quarantine_partial(cache, allowed)
    metadata = {
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "selected_stems": sorted(allowed),
        "selected_frames": loads[args.shard_index],
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "opencv-python", "scikit-learn")
        },
        "reuse_pilot": args.reuse_pilot,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    atomic_json(args.out / "shard_plan.json", {"frames_by_shard": loads, **metadata})
    baseline = json.loads((LANDMARK_DIR / "manifest.json").read_text())["videos"]
    started = time.monotonic()
    # Wall-clock deadline shared by every worker of one Kaggle session (several shards can run
    # one after another on the same GPU slot; each must stop before the session ends).
    deadline_wall = time.time() + args.hours * 3600
    if args.deadline_unix:
        deadline_wall = min(deadline_wall, args.deadline_unix)
    original_export, original_json = export_cache.export_video, export_cache.atomic_json
    new_videos = 0

    class BudgetReached(Exception):
        pass

    def bounded_export(record, *positional, **keywords):
        nonlocal new_videos
        if args.limit_new_videos and new_videos >= args.limit_new_videos:
            raise BudgetReached(
                "Technical one-video check complete; run the next notebook cell for the rest"
            )
        if time.time() > deadline_wall - 600:
            raise BudgetReached("Stopped before the next video to leave time for saving outputs")
        result = original_export(record, *positional, **keywords)
        new_videos += 1
        return result

    def checkpointed_json(path, value):
        original_json(path, value)
        if Path(path).resolve() == (cache / "manifest.json").resolve():
            checkpoint(cache, archive, metadata)

    export_cache.export_video, export_cache.atomic_json = bounded_export, checkpointed_json
    old_argv = sys.argv
    try:
        sys.argv = [
            "export_cache",
            "--out",
            str(cache),
            "--stems",
            *[r["video_stem"] for r in records],
        ]
        checkpoint(cache, archive, metadata)
        export_cache.main()
    except BudgetReached as error:
        print(str(error), flush=True)
    finally:
        sys.argv = old_argv
        export_cache.export_video, export_cache.atomic_json = original_export, original_json
        checkpoint(cache, archive, metadata)
        manifest = (
            json.loads((cache / "manifest.json").read_text())
            if (cache / "manifest.json").exists()
            else {"videos": {}}
        )
        missing = sorted(allowed - set(manifest["videos"]))
        atomic_json(
            args.out / "status.json",
            {
                "complete": not missing,
                "completed_videos": len(allowed & set(manifest["videos"])),
                "selected_videos": len(allowed),
                "remaining_stems": missing,
                "seconds": time.monotonic() - started,
                "checkpoint": archive.name,
                "remaining_frames": sum(baseline[stem]["saved_frames"] for stem in missing),
            },
        )
        print(
            f"Shard {args.shard_index}: missing {len(missing)} video(s). Save this notebook version and attach its outputs to resume.",
            flush=True,
        )


def shard_plan(project, count):
    split = json.loads((project / "data/split_info.json").read_text())
    records = [r for part in ("train", "val", "test") for r in split[part]]
    manifest = json.loads((project / "data/landmarks_repro/manifest.json").read_text())["videos"]
    return balanced_shards(
        records, {stem: r["saved_frames"] for stem, r in manifest.items()}, count
    )


def merge(args):
    require_kaggle()
    from reproduction.common import ROOT, load_split

    allowed = {r["video_stem"] for part in ("train", "val", "test") for r in load_split()[part]}
    sources = discover_checkpoints(args.inputs)
    if not sources:
        raise FileNotFoundError(
            "Attach saved extraction notebook outputs containing wilor-cache-part-*.zip"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    quarantine_partial(args.out, allowed)
    for source in sources:
        restore_source(source, args.out, ROOT, allowed)
    manifest = json.loads((args.out / "manifest.json").read_text())
    missing = sorted(allowed - set(manifest["videos"]))
    if missing:
        raise RuntimeError(
            f"Cache incomplete: missing {len(missing)} videos. Finish extraction before training. First missing: {missing[:5]}"
        )
    # Stable across input mount names, shard order and repeated notebook sessions.
    atomic_json(
        args.out / "manifest.json", {"settings": manifest["settings"], "videos": manifest["videos"]}
    )
    atomic_json(
        args.out / "merge_status.json",
        {"complete": True, "videos": len(allowed), "source_count": len(sources)},
    )
    print(f"Merged complete cache: {len(allowed)} videos", flush=True)


def probe():
    require_kaggle()
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Kaggle GPU accelerator is not enabled or this CUDA runtime is incompatible"
        )
    gpus = []
    for index in range(torch.cuda.device_count()):
        x = torch.ones(2, device=f"cuda:{index}")
        assert x.sum().item() == 2
        free, total = torch.cuda.mem_get_info(index)
        gpus.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": torch.cuda.get_device_capability(index),
                "memory_total_mib": round(total / 1024**2),
                "memory_free_mib": round(free / 1024**2),
            }
        )
    print(
        json.dumps(
            {
                "python": sys.version,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu_count": len(gpus),
                "gpus": gpus,
            },
            indent=2,
        ),
        flush=True,
    )
    if len(gpus) < 2:
        print(
            "CẢNH BÁO: chỉ thấy 1 GPU; chọn Accelerator = GPU T4 x2 để chạy song song.", flush=True
        )


TRAINING_FILES = (
    "reproduction/data.py",
    "reproduction/models.py",
    "reproduction/train.py",
    "integrations/wilor/cnn_experiment.py",
)


def finished_training_files(experiment):
    """Files safe to checkpoint: top-level/scaler files and only run folders with done.json.

    Several GPU workers write into the same experiment; an unfinished seed is restarted from
    epoch 1 on resume, so its moving files are never archived.
    """
    experiment = Path(experiment)
    selected = []
    for path in sorted(experiment.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".npz", ".pt", ".md"):
            continue
        if path.name.endswith(".part") or ".part." in path.name:
            continue
        # A run folder is any folder train_one writes config.json into; keep it only once
        # done.json exists. Works for runs/<run_id>/ and runs/<cell>/<run_id>/ layouts.
        unfinished = False
        folder = path.parent
        while folder != experiment and experiment in folder.parents:
            if (folder / "config.json").is_file() or (folder / "history.json").is_file():
                unfinished = not (folder / "done.json").is_file()
                break
            folder = folder.parent
        if unfinished:
            continue
        selected.append(path)
    return selected


def save_training(experiment, archive, cache, project):
    import fcntl

    experiment, archive = Path(experiment), Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path("/tmp") / (
        "hw-train-" + hashlib.sha256(str(archive.resolve()).encode()).hexdigest()[:16] + ".lock"
    )
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        contents = {}
        for path in finished_training_files(experiment):
            try:
                contents[path.relative_to(experiment).as_posix()] = path.read_bytes()
            except FileNotFoundError:
                continue
        meta = {
            "format": "wilor_cnn_checkpoint_v1",
            "cache_manifest_sha256": digest(Path(cache) / "manifest.json"),
            "training_code_sha256": {name: digest(project / name) for name in TRAINING_FILES},
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
        }
        temporary = archive.with_name(f"{archive.name}.{os.getpid()}.part")
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as target:
            target.writestr("training_checkpoint.json", json.dumps(meta, sort_keys=True, indent=2))
            for name, data in contents.items():
                target.writestr("experiment/" + name, data)
        temporary.replace(archive)


def restore_training(archive, experiment, cache, project):
    experiment = Path(experiment).resolve()
    with zipfile.ZipFile(archive) as source:
        meta = json.loads(source.read("training_checkpoint.json"))
        if meta.get("format") != "wilor_cnn_checkpoint_v1" or meta[
            "cache_manifest_sha256"
        ] != digest(Path(cache) / "manifest.json"):
            raise ValueError("Training checkpoint belongs to a different cache")
        if meta["training_code_sha256"] != {
            name: digest(project / name) for name in TRAINING_FILES
        }:
            raise ValueError(
                "Training code changed; choose a new experiment instead of silently resuming"
            )
        for name, expected in meta["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError("Unsafe training checkpoint path")
            destination = experiment / name
            if not destination.resolve().is_relative_to(experiment) or destination.suffix not in (
                ".json",
                ".npz",
                ".pt",
                ".md",
            ):
                raise ValueError("Invalid training checkpoint member")
            content = source.read("experiment/" + name)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Training checkpoint checksum mismatch")
            if destination.exists() and digest(destination) != expected:
                raise ValueError(
                    "Existing experiment conflicts with the selected training checkpoint"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)


def training(args):
    require_kaggle()
    from integrations.wilor import cnn_experiment
    from reproduction.common import ROOT

    if not args.cache or not (args.cache / "merge_status.json").exists():
        raise ValueError("Merge and verify all 212 caches before training")
    audit_path = args.out.parent / "audit/summary.json"
    audited = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    if not (
        audited.get("complete")
        and audited.get("verified_pixels")
        and audited.get("manifest_sha256") == digest(args.cache / "manifest.json")
    ):
        raise ValueError(
            "Full cache audit must pass for this exact merged manifest before training"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out.parent / "wilor-cnn-results.zip"
    if args.stage == "smoke" and not (args.out / "smoke_gate.json").exists():
        sources = (
            [args.results_archive]
            if args.results_archive
            else list(args.inputs.rglob("wilor-cnn-results.zip"))
        )
        if len(sources) > 1:
            raise ValueError(
                "Several training checkpoints found; set RESULTS_RESUME_ARCHIVE explicitly"
            )
        if sources:
            restore_training(sources[0], args.out, args.cache, ROOT)
    if args.stage in ("train", "compare"):
        gate = json.loads((args.out / "smoke_gate.json").read_text())
        if not gate.get("passed") or gate.get("test_evaluated") or gate.get("test_data_loaded"):
            raise ValueError("Validation-only smoke gate must pass first")
    original = cnn_experiment.train_one

    def saved_run(*positional, **keywords):
        result = original(*positional, **keywords)
        save_training(args.out, archive, args.cache, ROOT)
        return result

    cnn_experiment.train_one = saved_run
    try:
        if args.stage == "compare":
            cnn_experiment.compare(args.cache, args.out)
        else:
            cnn_experiment.run_training(args.cache, args.out, args.stage, seeds=args.seeds)
    finally:
        cnn_experiment.train_one = original
        save_training(args.out, archive, args.cache, ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("probe", "extract", "merge", "train"), required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/wilor-output"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument(
        "--deadline-unix",
        type=float,
        default=None,
        help="Shared session deadline (time.time()); stop before starting a video after it",
    )
    parser.add_argument("--reuse-pilot", action="store_true")
    parser.add_argument("--limit-new-videos", type=int, default=0)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--stage", choices=("smoke", "train", "compare"))
    parser.add_argument("--results-archive", type=Path)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None, help="Subset of the fixed seeds (GPU worker)"
    )
    args = parser.parse_args()
    if args.phase == "probe":
        probe()
    elif args.phase == "extract":
        extract(args)
    elif args.phase == "merge":
        merge(args)
    else:
        if not args.stage:
            parser.error("Training requires --stage")
        training(args)

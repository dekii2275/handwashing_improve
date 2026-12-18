"""Kaggle-only setup helpers. Uses stdlib in the host kernel; models run in a venv."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_kaggle():
    if (
        os.name == "nt"
        or not Path("/kaggle/input").is_dir()
        or not Path("/kaggle/working").is_dir()
    ):
        raise RuntimeError(
            "Notebook này chỉ chạy trên Kaggle; không cài môi trường hoặc chạy model trên laptop."
        )


def safe_extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            path = PurePosixPath(item.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in item.filename
                or (path.parts and ":" in path.parts[0])
            ):
                raise ValueError(f"Unsafe archive member: {item.filename}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Archive symlinks are not accepted")
            destination = (target / item.filename).resolve()
            if not destination.is_relative_to(target):
                raise ValueError("Archive member escaped destination")
        source.extractall(target)


def one_path(paths, description):
    paths = sorted({Path(path).resolve() for path in paths})
    if len(paths) != 1:
        raise RuntimeError(
            f"Cần đúng một {description}, tìm thấy {len(paths)}: {paths}. Kiểm tra Input của notebook."
        )
    return paths[0]


def input_root(marker, override=None, archive_name=None):
    require_kaggle()
    if override:
        root = Path(override)
        if not (root / marker).exists():
            raise FileNotFoundError(root / marker)
        return root
    files = list(Path("/kaggle/input").rglob(marker))
    if files:
        return one_path([path.parent for path in files], marker)
    if archive_name:
        archive = one_path(Path("/kaggle/input").rglob(archive_name), archive_name)
        root = Path(tempfile.gettempdir()) / "handwashing-inputs" / archive.stem
        root.mkdir(parents=True, exist_ok=True)
        stamp = root / ".archive.sha256"
        digest = sha256(archive)
        if not stamp.exists() or stamp.read_text() != digest:
            if any(path.name != ".archive.sha256" for path in root.iterdir()):
                raise RuntimeError(
                    "Input archive changed in this session; restart the session for a clean extraction"
                )
            safe_extract(archive, root)
            stamp.write_text(digest)
        if not (root / marker).exists():
            raise FileNotFoundError(f"{marker} missing inside {archive}")
        return root
    raise FileNotFoundError(f"Missing input marker: {marker}")


def symlink_checked(source, target):
    source, target = Path(source).resolve(), Path(target)
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f"Input link changed: {target}; restart the session")
    elif target.exists():
        raise FileExistsError(f"Refusing to overwrite project input: {target}")
    else:
        target.symlink_to(source, target_is_directory=source.is_dir())


def mount_inputs(
    project,
    stage,
    data_override=None,
    reference_override=None,
    mano_override=None,
    weights_override=None,
):
    require_kaggle()
    project = Path(project)
    bundle = json.loads((project / "bundle_manifest.json").read_text())
    reference = input_root(
        "reference_package.json", reference_override, "handwashing_reference.zip"
    )
    if (
        sha256(reference / "data/landmarks_repro/manifest.json")
        != bundle["baseline_manifest_sha256"]
    ):
        raise ValueError("Reference manifest does not match the code/notebook bundle")
    for name, expected in bundle["reference_files"].items():
        if sha256(reference / name) != expected:
            raise ValueError(f"Reference file differs from the packaged version: {name}")
    raw_root = None
    if stage != "postprocess":
        raw_root = input_root("data_package.json", data_override, "handwashing_data.zip")
        symlink_checked(raw_root / "data/raw", project / "data/raw")
    symlink_checked(reference / "data/landmarks_repro", project / "data/landmarks_repro")
    symlink_checked(reference / "results_repro", project / "results_repro")
    symlink_checked(
        reference / "data/landmarks_wilor_pilot", project / "data/landmarks_wilor_pilot"
    )
    if stage == "extract":
        mano = (
            Path(mano_override)
            if mano_override
            else one_path(
                Path("/kaggle/input").rglob("MANO_RIGHT.pkl"),
                "MANO_RIGHT.pkl trong dataset riêng của bạn",
            )
        )
        if sha256(mano) != bundle["mano_sha256"]:
            raise ValueError("MANO differs from the file used for the reviewed pilot")
        symlink_checked(mano, project / "third_party/WiLoR/mano_data/MANO_RIGHT.pkl")
        weights = input_root("weights_package.json", weights_override, "wilor_weights.zip")
        spec = json.loads((project / "integrations/wilor/upstream.json").read_text())
        for asset in spec["assets"].values():
            source = weights / asset["path"]
            if source.stat().st_size != asset["bytes"] or sha256(source) != asset["sha256"]:
                raise ValueError(f"Invalid WiLoR weight: {source.name}")
            symlink_checked(source, project / "third_party/WiLoR" / asset["path"])
    return {
        "raw_root": str(raw_root) if raw_root is not None else None,
        "reference_root": str(reference),
        "stage": stage,
    }


SYSTEM_PACKAGES = ("libglu1-mesa", "libgl1", "libegl1", "libopengl0")


def ensure_system_libraries():
    """pyrender -> pyglet loads libGLU at import time; Kaggle's Linux image lacks it."""
    import ctypes.util

    require_kaggle()
    if ctypes.util.find_library("GLU") and ctypes.util.find_library("EGL"):
        return
    print("Cài thư viện hệ thống cho pyrender/pyglet:", " ".join(SYSTEM_PACKAGES), flush=True)
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    subprocess.run(["apt-get", "update", "-qq"], env=env, check=True)
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", *SYSTEM_PACKAGES],
        env=env,
        check=True,
    )
    if not ctypes.util.find_library("GLU"):
        raise RuntimeError("Vẫn thiếu libGLU sau khi cài; kiểm tra Internet của notebook")


def check_wilor_import(python, project):
    """Fail in seconds (not after model loading in every GPU worker) if imports break."""
    code = (
        "import pyglet; pyglet.options['shadow_window'] = False; "
        "import pyrender; from wilor.models import WiLoR; print('Import WiLoR OK', flush=True)"
    )
    subprocess.run(
        [str(python), "-c", code],
        cwd=Path(project) / "third_party/WiLoR",
        env=child_environment(project),
        check=True,
    )


def setup_environment(project):
    require_kaggle()
    project = Path(project)
    ensure_system_libraries()
    python = _setup_venv(project)
    if (project / "third_party/WiLoR/wilor").is_dir():
        check_wilor_import(python, project)
    return python


def _setup_venv(project):
    project = Path(project)
    work = Path(tempfile.gettempdir()) / "handwashing-runtime"
    work.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(UV_PYTHON_INSTALL_DIR=str(work / "python"), UV_CACHE_DIR=str(work / "uv-cache"))
    uv = shutil.which("uv")
    if not uv:
        bootstrap = work / "bootstrap"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(bootstrap), "uv"],
            check=True,
        )
        uv = str(bootstrap / "bin/uv")
    venv = work / "venv"
    python = venv / "bin/python"
    requirements = project / "kaggle/requirements-kaggle.txt"
    signature = sha256(requirements)
    stamp = venv / ".requirements.sha256"
    if python.exists() and stamp.exists() and stamp.read_text() == signature:
        return python
    if not python.exists():
        subprocess.run([uv, "python", "install", "3.10"], env=env, check=True)
        subprocess.run([uv, "venv", "--python", "3.10", str(venv)], env=env, check=True)
    commands = [
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-cache",
            "pip==25.3",
            "setuptools==69.5.1",
            "wheel==0.43.0",
        ],
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-cache",
            "--index-strategy",
            "unsafe-best-match",
            "-r",
            str(requirements),
        ],
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-build-isolation",
            "chumpy==0.70",
        ],
        [str(python), "-m", "pip", "check"],
    ]
    for command in commands:
        subprocess.run(command, env=env, check=True)
    stamp.write_text(signature)
    return python


def child_environment(project):
    env = os.environ.copy()
    temp = Path(tempfile.gettempdir()) / "handwashing-runtime"
    env.update(
        HW_ROOT=str(project),
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        PYOPENGL_PLATFORM="egl",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=str(temp / "ultralytics"),
        MPLCONFIGDIR=str(temp / "matplotlib"),
        TORCH_HOME=str(temp / "torch"),
        HF_HOME=str(temp / "huggingface"),
    )
    return env


def run_module(python, project, module, *arguments):
    require_kaggle()
    command = [str(python), "-u", "-m", module, *map(str, arguments)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=project, env=child_environment(project), check=True)


# ---------------------------------------------------------------------------
# Multi-GPU helpers (T4 x2): one subprocess per worker, pinned by CUDA_VISIBLE_DEVICES.
# The host kernel only launches/monitors; every model runs inside the isolated venv.
# ---------------------------------------------------------------------------


def gpu_count():
    require_kaggle()
    try:
        output = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0
    return sum(1 for line in output.splitlines() if line.startswith("GPU "))


def gpu_usage():
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "nvidia-smi không khả dụng"
    parts = []
    for line in output.strip().splitlines():
        index, util, used, total = [value.strip() for value in line.split(",")]
        parts.append(f"GPU{index} {util}% {int(used) / 1024:.1f}/{int(total) / 1024:.0f} GiB")
    return " | ".join(parts)


def assign_slots(items, gpus, workers_per_gpu):
    """Round-robin items over gpus*workers_per_gpu slots; slot k runs on GPU k % gpus."""
    gpus, workers_per_gpu = max(1, int(gpus)), max(1, int(workers_per_gpu))
    slots = [[] for _ in range(gpus * workers_per_gpu)]
    for index, item in enumerate(items):
        slots[index % len(slots)].append(item)
    return [(k % gpus, chunk) for k, chunk in enumerate(slots) if chunk]


def launch(python, project, jobs, logdir, stagger_seconds=20):
    """jobs: [(name, gpu, [args_for_module_call, ...])]; each job runs its commands in order.

    Every args list is (module, *arguments) executed with the isolated venv Python.
    Starts are staggered to spread model loading (RAM/disk) and first-import file writes.
    """
    import shlex
    import time

    require_kaggle()
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    processes = []
    for position, (name, gpu, commands) in enumerate(jobs):
        if position and stagger_seconds:
            time.sleep(stagger_seconds)
        script = " && ".join(
            shlex.join([str(python), "-u", "-m", str(module), *map(str, arguments)])
            for module, *arguments in commands
        )
        env = child_environment(project)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = logdir / f"{name}.log"
        stream = log.open("w", encoding="utf-8")
        process = subprocess.Popen(
            ["bash", "-c", script], cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
        processes.append(
            {"name": name, "gpu": gpu, "process": process, "log": log, "stream": stream}
        )
        print(f"Bắt đầu {name} trên GPU {gpu} → {log}", flush=True)
    return processes


def _tail(log, count=1):
    try:
        lines = [line for line in Path(log).read_text(errors="ignore").splitlines() if line.strip()]
    except FileNotFoundError:
        return []
    return lines[-count:]


def wait(processes, every=300, progress=None):
    """Poll until all workers exit; prints GPU usage, per-worker state and optional progress."""
    import time

    started = time.time()
    while True:
        alive = [item for item in processes if item["process"].poll() is None]
        print(
            f"--- {time.strftime('%H:%M:%S')} | {(time.time() - started) / 60:.0f} phút"
            f" | còn {len(alive)}/{len(processes)} tiến trình | {gpu_usage()}",
            flush=True,
        )
        if progress:
            try:
                print(progress(), flush=True)
            except Exception as error:  # progress is informative only
                print(f"(không đọc được tiến độ: {error})", flush=True)
        for item in processes:
            code = item["process"].poll()
            state = "đang chạy" if code is None else f"xong (mã {code})"
            last = " ".join(_tail(item["log"]))[:150]
            print(f"  {item['name']:<14} GPU{item['gpu']} {state:<12} {last}", flush=True)
        if not alive:
            break
        time.sleep(every)
    failed = [item for item in processes if item["process"].returncode != 0]
    for item in processes:
        item["stream"].close()
    for item in failed:
        print(f"\n!!! {item['name']} lỗi (mã {item['process'].returncode}); 40 dòng cuối:")
        print("\n".join(_tail(item["log"], 40)), flush=True)
    return not failed

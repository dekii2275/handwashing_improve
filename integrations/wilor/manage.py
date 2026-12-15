"""Fetch verified public WiLoR weights and inspect prerequisites without installing packages."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads(Path(__file__).with_name("upstream.json").read_text(encoding="utf-8"))
SOURCE = ROOT / SPEC["source_directory"]
DEPENDENCIES = (
    "torch",
    "torchvision",
    "numpy",
    "cv2",
    "smplx",
    "timm",
    "einops",
    "yacs",
    "ultralytics",
    "pytorch_lightning",
    "pyrender",
    "trimesh",
    "chumpy",
    "skimage",
    "hydra",
    "webdataset",
    "rich",
    "dill",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path, asset):
    return (
        path.is_file() and path.stat().st_size == asset["bytes"] and sha256(path) == asset["sha256"]
    )


def download(name):
    asset = SPEC["assets"][name]
    path = SOURCE / asset["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if verified(path, asset):
        print(f"{name}: already downloaded and SHA-256 verified", flush=True)
        return
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite an unexpected file: {path}")
    partial = path.with_suffix(path.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > asset["bytes"]:
        raise RuntimeError(f"Partial file is larger than expected: {partial}")
    if offset < asset["bytes"]:
        headers = {"User-Agent": "handwashing-baseline-wilor-integration/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(asset["url"], headers=headers)
        print(f"Downloading {name}: {offset}/{asset['bytes']} bytes", flush=True)
        with urllib.request.urlopen(request, timeout=60) as response:
            if offset and response.status != 206:
                raise RuntimeError("Server did not honor resume; existing partial file was kept")
            if offset and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise RuntimeError("Unexpected Content-Range; partial file was kept")
            with partial.open("ab" if partial.exists() else "xb") as stream:
                previous = offset // (256 * 1024 * 1024)
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    stream.write(chunk)
                    offset += len(chunk)
                    if offset > asset["bytes"]:
                        raise RuntimeError("Server returned more data than expected")
                    progress = offset // (256 * 1024 * 1024)
                    if progress != previous:
                        print(f"  {name}: {offset / 1024**2:.0f} MiB", flush=True)
                        previous = progress
    if not verified(partial, asset):
        raise RuntimeError(f"Size or SHA-256 mismatch; retained partial file: {partial}")
    partial.rename(path)
    print(f"{name}: complete; SHA-256 verified", flush=True)


def check():
    revision = None
    if (SOURCE / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
        ).strip()
    assets = {
        name: verified(SOURCE / asset["path"], asset) for name, asset in SPEC["assets"].items()
    }
    mano_present = (SOURCE / SPEC["manual_asset"]["path"]).is_file()
    missing = [name for name in DEPENDENCIES if importlib.util.find_spec(name) is None]
    status = {
        "upstream_commit": revision,
        "matches_pinned_commit": revision == SPEC["commit"],
        "public_assets_sha256_verified": assets,
        "mano_right_present": mano_present,
        "python": sys.version.split()[0],
        "upstream_documented_python": SPEC["upstream_python"],
        "missing_imports_in_current_interpreter": missing,
        "prerequisites_present": (
            revision == SPEC["commit"] and all(assets.values()) and mano_present and not missing
        ),
        "inference_performed_by_this_check": False,
    }
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0 if status["prerequisites_present"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    download_parser = subparsers.add_parser("download")
    download_parser.add_argument("--asset", choices=["detector", "model", "all"], required=True)
    args = parser.parse_args()
    if args.command == "check":
        return check()
    if not (SOURCE / ".git").exists():
        parser.error("Initialize third_party/WiLoR with git submodule update --init first")
    names = list(SPEC["assets"]) if args.asset == "all" else [args.asset]
    for name in names:
        download(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

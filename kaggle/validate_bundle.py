"""Static/byte-level bundle review; no notebook cells, models or training executed."""

import ast
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dist/kaggle_bundle"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate():
    built = json.loads((OUT / "BUILD_MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in built["artifacts"].items():
        path = OUT / name
        assert path.stat().st_size == info["bytes"], name
        assert digest(path) == info["sha256"], name
    with zipfile.ZipFile(OUT / "handwashing_code.zip") as archive:
        manifest_bytes = archive.read("bundle_manifest.json")
        assert hashlib.sha256(manifest_bytes).hexdigest() == built["code_manifest_sha256"]
        manifest = json.loads(manifest_bytes)
        assert set(archive.namelist()) == set(manifest["files"]) | {"bundle_manifest.json"}
        for name, expected in manifest["files"].items():
            content = archive.read(name)
            assert hashlib.sha256(content).hexdigest() == expected, name
            assert not name.endswith(".pkl") and ".venv" not in name and "/.git/" not in name
            if name.endswith(".py"):
                ast.parse(content.decode("utf-8-sig"), filename=name, feature_version=(3, 10))
        split = json.loads(archive.read("data/split_info.json"))
    cell_count = 0
    for name in (
        "01_extract_wilor.ipynb",
        "02_train_cnn.ipynb",
        "03_policy_grid.ipynb",
        "04_postprocess.ipynb",
        "05_feature_ablation.ipynb",
        "06_arch_ablation.ipynb",
    ):
        notebook = json.loads((OUT / name).read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
        all_code = []
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and cell["outputs"] == []
                source = "".join(cell["source"])
                compile(source, f"{name}:{index}", "exec")
                all_code.append(source)
                cell_count += 1
        joined = "\n".join(all_code)
        assert built["code_manifest_sha256"] in joined
        assert 'Path("/kaggle/input").is_dir()' in joined
        assert "tempfile.gettempdir()" in joined
        if name != "04_postprocess.ipynb" and (
            name != "02_train_cnn.ipynb" or 'B["launch"]' in joined
        ):
            assert 'B["launch"]' in joined and 'B["assign_slots"]' in joined, "multi-GPU launcher"
    with zipfile.ZipFile(OUT / "handwashing_code.zip") as archive:
        assert "integrations/wilor/POLICY_PROTOCOL.md" in archive.namelist()
        assert "integrations/wilor/policy_grid.py" in archive.namelist()
        assert "integrations/wilor/POSTPROCESS_PROTOCOL.md" in archive.namelist()
        assert "integrations/wilor/postprocess.py" in archive.namelist()
        assert "integrations/wilor/FEATURE_PROTOCOL.md" in archive.namelist()
        assert "integrations/wilor/feature_ablation.py" in archive.namelist()
        assert "integrations/wilor/ARCH_PROTOCOL.md" in archive.namelist()
        assert "integrations/wilor/arch_ablation.py" in archive.namelist()
    for filename in ("handwashing_data.zip", "handwashing_reference.zip", "wilor_weights.zip"):
        with zipfile.ZipFile(OUT / filename) as archive:
            assert archive.testzip() is None, filename
            assert not any(name.endswith(".pkl") for name in archive.namelist())
            if filename == "handwashing_reference.zip":
                assert set(archive.namelist()) == set(manifest["reference_files"]) | {
                    "reference_package.json"
                }
                for name, expected in manifest["reference_files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name
                baseline = json.loads(archive.read("data/landmarks_repro/manifest.json"))["videos"]
            if filename == "handwashing_data.zip":
                expected = {"data_package.json"}
                for part in ("train", "val", "test"):
                    for record in split[part]:
                        prefix = f"data/raw/{record['location']}"
                        expected |= {
                            f"{prefix}/Videos/{record['filename']}",
                            f"{prefix}/Annotations/Annotator_1/{record['video_stem']}.json",
                        }
                assert set(archive.namelist()) == expected
    from integrations.wilor.kaggle_runtime import balanced_shards

    records = [r for part in ("train", "val", "test") for r in split[part]]
    shards, loads = balanced_shards(
        records, {stem: meta["saved_frames"] for stem, meta in baseline.items()}, 4
    )
    assert len({r["video_stem"] for shard in shards for r in shard}) == 212
    assert sum(loads) == 221923
    report = {
        "status": "passed",
        "validation_type": "static_and_file_integrity_only",
        "code_cells_compiled": cell_count,
        "shard_frames": loads,
        "shard_video_counts": [len(s) for s in shards],
        "notebook_cells_executed": 0,
        "gpu_jobs_started": 0,
        "multi_gpu_launcher": True,
        "mano_in_archives": False,
        "kaggle_runtime_executed": False,
    }
    (OUT / "VALIDATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    validate()

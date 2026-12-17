"""Build uploadable archives/notebooks with stdlib only; never runs training/inference."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 100, 2026, 7, 1234)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_archive(path, files, marker_name, metadata):
    temporary = path.with_name(path.name + ".part")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        archive.writestr(
            marker_name,
            json.dumps(metadata, ensure_ascii=False, indent=2),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        for source, name in sorted(files, key=lambda item: item[1]):
            if source.name == "MANO_RIGHT.pkl" or source.suffix == ".pkl":
                raise ValueError("MANO/private pickle assets must not enter upload bundles")
            compression = (
                zipfile.ZIP_DEFLATED
                if source.suffix in (".py", ".json", ".md", ".yaml", ".txt")
                else zipfile.ZIP_STORED
            )
            archive.write(source, name, compress_type=compression)
    temporary.replace(path)


def markdown(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
    }


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(keepends=True),
    }


def loader(manifest_hash):
    return f'''
import hashlib
import json
import os
import runpy
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
assert os.name != "nt" and Path("/kaggle/input").is_dir(), "Chỉ chạy notebook này trên Kaggle, không chạy trên laptop."
PROJECT = Path(tempfile.gettempdir()) / "handwashing-project"
EXPECTED_MANIFEST_SHA256 = "{manifest_hash}"
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()
candidates = [p for p in Path("/kaggle/input").rglob("bundle_manifest.json") if file_sha(p) == EXPECTED_MANIFEST_SHA256]
if not candidates:
    archives = sorted(Path("/kaggle/input").rglob("handwashing_code.zip"))
    for archive_path in archives:
        with zipfile.ZipFile(archive_path) as z:
            raw = z.read("bundle_manifest.json")
            if hashlib.sha256(raw).hexdigest() != EXPECTED_MANIFEST_SHA256:
                continue
            expected_members = set(json.loads(raw)["files"]) | {{"bundle_manifest.json"}}
            assert {{i.filename for i in z.infolist() if not i.is_dir()}} == expected_members, "Gói mã có thành viên không được khai báo."
            for item in z.infolist():
                p = PurePosixPath(item.filename)
                assert not p.is_absolute() and ".." not in p.parts and "\\\\" not in item.filename
                assert not stat.S_ISLNK(item.external_attr >> 16)
                assert (PROJECT / item.filename).resolve().is_relative_to(PROJECT.resolve())
            z.extractall(PROJECT)
            candidates = [PROJECT / "bundle_manifest.json"]
            break
assert candidates, "Thêm dataset handwashing_code.zip đúng phiên bản vào Input."
source = sorted(candidates)[0].parent
manifest = json.loads((source / "bundle_manifest.json").read_text())
for name, expected in manifest["files"].items():
    assert file_sha(source / name) == expected, f"Sai hash gói mã: {{name}}"
    target = PROJECT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if source != PROJECT:
        target.write_bytes((source / name).read_bytes())
    assert file_sha(target) == expected
if source != PROJECT:
    (PROJECT / "bundle_manifest.json").write_bytes((source / "bundle_manifest.json").read_bytes())
B = runpy.run_path(str(PROJECT / "kaggle/bootstrap.py"))
print("Mã đã xác minh:", PROJECT)
'''


def notebooks(manifest_hash, destination):
    intro = """# WiLoR → CNN trên Kaggle

Notebook chỉ chạy trên Kaggle. Chọn **GPU T4 x2** và bật **Internet** trong Session options.
Mã, virtualenv, weights và liên kết MANO nằm trong scratch `/tmp`; chỉ cache/checkpoint/kết quả nằm trong `/kaggle/working`.
Dùng **Save Version → Save & Run All** để lưu outputs cho notebook tiếp theo.
"""
    common_setup = """
mounted = B["mount_inputs"](PROJECT, STAGE, data_override=DATA_ROOT, reference_override=REFERENCE_ROOT,
    mano_override=MANO_FILE, weights_override=WEIGHTS_ROOT)
PYTHON = B["setup_environment"](PROJECT)
def run(module, *args):
    return B["run_module"](PYTHON, PROJECT, module, *args)
print("Input:", mounted)
print("Isolated Python:", PYTHON)
"""
    extract_cells = [
        markdown(
            intro
            + """
## 01 — Trích xuất WiLoR song song trên GPU T4 x2
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Add Input: code, data, reference, weights và dataset riêng chứa `MANO_RIGHT.pkl`.

Một phiên chạy **cả 4 phần** cùng lúc: mỗi T4 chạy `WORKERS_PER_GPU` tiến trình WiLoR độc lập (ghim bằng `CUDA_VISIBLE_DEVICES`), mỗi phần ghi vào thư mục riêng `wilor_part_XX`. Tất cả dùng chung một hạn chót của phiên, nên dừng trước video mới khi sắp hết giờ và lưu checkpoint sau từng video.
Cách chia 4 phần cân bằng theo số khung giữ nguyên; không chia lại train/val/test. Mô hình, ngưỡng 0,3, FP32, batch 1 không đổi, nên cache tương thích hoàn toàn với gói trước.

Chạy bằng **Save Version → Save & Run All (Commit)**. Nếu `status` báo chưa đủ, gắn output của phiên này làm Input rồi chạy lại y nguyên.
"""
        ),
        code("""
import time

SESSION_START = time.time()
NUM_SHARDS = 4  # cố định: cách chia đã cân bằng theo số khung
SHARDS = [0, 1, 2, 3]  # chạy hết trong một phiên; phiên tiếp theo giữ nguyên để chạy tiếp
WORKERS_PER_GPU = 2  # 2 tiến trình WiLoR/T4 (~2,7 GiB VRAM mỗi tiến trình); đặt 1 nếu thiếu RAM
TIME_BUDGET_HOURS = 10.0  # tính từ lúc bắt đầu phiên; Kaggle giới hạn 12 giờ/phiên
REUSE_PILOT = False  # True: tái dùng 3 cache Windows cũ (trộn môi trường, có ghi nguồn gốc)
DATA_ROOT = None  # tự tìm qua data_package.json
REFERENCE_ROOT = None  # tự tìm qua reference_package.json
WEIGHTS_ROOT = None  # tự tìm qua weights_package.json
MANO_FILE = None  # tự tìm MANO_RIGHT.pkl trong Input private; đặt đường dẫn nếu có nhiều file
STAGE = "extract"
assert len(set(SHARDS)) == len(SHARDS) and all(0 <= s < NUM_SHARDS for s in SHARDS)
assert 1 <= TIME_BUDGET_HOURS <= 11 and 1 <= WORKERS_PER_GPU <= 3
SESSION_DEADLINE = SESSION_START + TIME_BUDGET_HOURS * 3600
"""),
        code(loader(manifest_hash)),
        markdown(
            "## Môi trường riêng và kiểm tra GPU\nKhông cài requirements vào kernel Kaggle. Bước này cài Python 3.10 và thư viện trong scratch `/tmp`, kiểm tra hash data/reference/weights/MANO, rồi kiểm tra **từng GPU**."
        ),
        code(
            common_setup
            + """
N_GPU = B["gpu_count"]()
print("Số GPU:", N_GPU, "|", B["gpu_usage"]())
if N_GPU < 2:
    print("CẢNH BÁO: chưa chọn GPU T4 x2; notebook vẫn chạy nhưng chỉ dùng", max(N_GPU, 1), "GPU.")
"""
        ),
        code('run("integrations.wilor.kaggle_runtime", "--phase", "probe")'),
        markdown(
            "## Kiểm tra một video trên mỗi GPU\nMỗi GPU xử lý một video chưa hoàn tất (phần 0 trên GPU0, phần 1 trên GPU1) để bắt lỗi môi trường/model sớm và đo tốc độ. Video đã xong được giữ trong cache; bước sau bỏ qua chúng."
        ),
        code("""
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"


def shard_out(index):
    return WORK / f"wilor_part_{index:02d}"


def shard_command(index, *extra):
    command = ["integrations.wilor.kaggle_runtime", "--phase", "extract",
               "--shard-index", index, "--num-shards", NUM_SHARDS,
               "--hours", TIME_BUDGET_HOURS, "--deadline-unix", SESSION_DEADLINE,
               "--out", shard_out(index)]
    if REUSE_PILOT:
        command.append("--reuse-pilot")
    return [*command, *extra]


def read_manifest(index):
    path = shard_out(index) / "cache/manifest.json"
    return json.loads(path.read_text())["videos"] if path.exists() else {}


def progress():
    parts = []
    for index in SHARDS:
        plan = shard_out(index) / "shard_plan.json"
        selected = len(json.loads(plan.read_text())["selected_stems"]) if plan.exists() else "?"
        parts.append(f"phần {index}: {len(read_manifest(index))}/{selected} video")
    return "Tiến độ: " + " | ".join(parts)


check_jobs = [(f"check_gpu{gpu}", gpu, [shard_command(shard, "--limit-new-videos", 1)])
              for gpu, shard in zip(range(max(N_GPU, 1)), SHARDS)]
procs = B["launch"](PYTHON, PROJECT, check_jobs, LOGS, stagger_seconds=10)
assert B["wait"](procs, every=60, progress=progress), "Kiểm tra lỗi: xem log ở trên trước khi chạy toàn bộ."
for _, gpu, commands in check_jobs:
    shard = commands[0][commands[0].index("--shard-index") + 1]
    videos = read_manifest(shard)
    speeds = [v["mean_inference_ms"] for v in videos.values() if "mean_inference_ms" in v]
    if speeds:
        print(f"GPU{gpu} (phần {shard}): {sum(speeds) / len(speeds):.0f} ms/khung khi chạy 1 tiến trình/GPU")
print(progress())
"""),
        markdown(
            "## Trích toàn bộ — song song trên mọi GPU\nGPU0 và GPU1 mỗi bên chạy `WORKERS_PER_GPU` tiến trình; với mặc định, 4 phần chạy đồng thời. Ô theo dõi in tiến độ, % GPU và VRAM mỗi 5 phút; log đầy đủ ở `/kaggle/working/logs`. Không có lỗi nhưng chưa đủ video nghĩa là đã chạm hạn thời gian: lưu phiên rồi chạy tiếp."
        ),
        code("""
from IPython.display import FileLink, display

slots = B["assign_slots"](SHARDS, max(N_GPU, 1), WORKERS_PER_GPU)
jobs = [(f"gpu{gpu}_" + "_".join(f"p{s}" for s in chunk), gpu, [shard_command(s) for s in chunk])
        for gpu, chunk in slots]
for name, gpu, commands in jobs:
    print(f"{name}: GPU{gpu}, phần {[c[c.index('--shard-index') + 1] for c in commands]}")
procs = B["launch"](PYTHON, PROJECT, jobs, LOGS, stagger_seconds=20)
all_ok = B["wait"](procs, every=300, progress=progress)

summary = []
for index in SHARDS:
    status_path = shard_out(index) / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"complete": False}
    summary.append({"phần": index, "xong": status.get("complete"),
                    "video": f"{status.get('completed_videos', 0)}/{status.get('selected_videos', '?')}",
                    "khung còn lại": status.get("remaining_frames")})
    archive = shard_out(index) / f"wilor-cache-part-{index:02d}.zip"
    if archive.exists():
        display(FileLink(str(archive)))
print(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"Thời gian phiên: {(time.time() - SESSION_START) / 3600:.2f} giờ")
if not all_ok:
    print("CÓ TIẾN TRÌNH LỖI — xem log ở trên. Checkpoint của các video đã xong vẫn được giữ.")
elif all(row["xong"] for row in summary):
    print("ĐỦ 4 PHẦN. Dùng output của phiên này làm Input cho notebook 02.")
else:
    print("Chưa đủ: Save & Run All để lưu output, gắn output này làm Input rồi chạy lại notebook y nguyên.")
"""),
        markdown(
            "## Bước tiếp theo\nKhi cả 4 phần `xong`, thêm output của (các) phiên trích xuất làm Input của notebook 02. Checkpoint không chứa video gốc, WiLoR weights, MANO hoặc virtualenv. Nếu RAM/CPU quá tải (log báo `Killed`), đặt `WORKERS_PER_GPU = 1` và chạy lại: video đã xong được xác minh hash và bỏ qua."
        ),
    ]
    train_cells = [
        markdown(
            intro
            + """
## 02 — Gộp cache, train CNN song song trên T4 x2, so sánh
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Add Input: code, data, reference và output của (các) phiên notebook 01. Notebook này **không cần weights WiLoR hoặc MANO**.

Chỉ train khi gộp được đúng 212 video và audit qua. 5 seed được chia cho các GPU và chạy song song; mỗi seed vẫn dùng đúng cấu hình đã chốt và seed riêng.
"""
        ),
        code("""
DATA_ROOT = None
REFERENCE_ROOT = None
MANO_FILE = None
WEIGHTS_ROOT = None
RESULTS_RESUME_ARCHIVE = None  # đường dẫn wilor-cnn-results.zip của phiên train cũ nếu cần
TRAIN_WORKERS_PER_GPU = 2  # số seed train đồng thời trên mỗi GPU (CNN nhỏ, GPU còn dư nhiều)
STAGE = "train"
assert 1 <= TRAIN_WORKERS_PER_GPU <= 3
"""),
        code(loader(manifest_hash)),
        code(
            common_setup
            + """
N_GPU = B["gpu_count"]()
print("Số GPU:", N_GPU, "|", B["gpu_usage"]())
"""
        ),
        code('run("integrations.wilor.kaggle_runtime", "--phase", "probe")'),
        markdown(
            "## Gộp và kiểm tra đủ 212 video\nGộp theo hash; trùng video nhưng khác kết quả sẽ bị chặn. Thiếu bất kỳ video nào thì không train. Manifest được chuẩn hóa để hash ổn định giữa các phiên."
        ),
        code("""
CACHE = Path("/kaggle/working/wilor_cache")
EXPERIMENT = Path("/kaggle/working/experiment")
LOGS = Path("/kaggle/working/logs")
run("integrations.wilor.kaggle_runtime", "--phase", "merge", "--out", CACHE)
run("integrations.wilor.full_cache_audit", "--cache", CACHE, "--out", "/kaggle/working/audit")
print(Path("/kaggle/working/audit/REPORT.md").read_text())
"""),
        markdown(
            "## Train thử 3 epoch — chỉ train/validation\nGiữ quy tắc: 0 tay trống; 1 tay chỉ bù tay thiếu nếu đủ hai mốc; 2 tay giữ nguyên. Scaler chỉ fit train. Cell này không đọc dữ liệu test cho model hoặc tính metric test."
        ),
        code("""
TRAIN_ARGS = ["--phase", "train", "--cache", CACHE, "--out", EXPERIMENT]
if RESULTS_RESUME_ARCHIVE:
    TRAIN_ARGS += ["--results-archive", RESULTS_RESUME_ARCHIVE]
run("integrations.wilor.kaggle_runtime", *TRAIN_ARGS, "--stage", "smoke")
print((EXPERIMENT / "smoke_gate.json").read_text())
"""),
        markdown(
            "## CNN cố định — 100 epoch × 5 seed, song song trên các GPU\nnorm_loc, T=48, 2 Conv1D, 64 filters, kernel 3, average pooling, dropout 0,2; Adam 0,001, batch 256, FP32. Chọn checkpoint theo validation Macro-F1. Cấu hình đã chốt; không điều chỉnh theo test.\n\nMỗi tiến trình train một nhóm seed trên một GPU. ZIP kết quả chỉ ghi seed **đã hoàn tất** (có khóa, nên các tiến trình không ghi đè lẫn nhau). Sau đó một lượt tuần tự xác minh đủ 5 seed (seed đã xong được bỏ qua) và ghi ZIP cuối."
        ),
        code("""
SEEDS = [42, 100, 2026, 7, 1234]
slots = B["assign_slots"](SEEDS, max(N_GPU, 1), TRAIN_WORKERS_PER_GPU)
jobs = [(f"train_gpu{gpu}_s" + "_".join(map(str, chunk)), gpu,
         [["integrations.wilor.kaggle_runtime", *TRAIN_ARGS, "--stage", "train", "--seeds", *chunk]])
        for gpu, chunk in slots]


def train_progress():
    done = sorted(p.parent.name.rsplit("__s", 1)[-1] for p in (EXPERIMENT / "runs").glob("*/done.json"))
    return f"Seed đã xong: {len(done)}/5 {done}"


procs = B["launch"](PYTHON, PROJECT, jobs, LOGS, stagger_seconds=5)
assert B["wait"](procs, every=60, progress=train_progress), "Có seed lỗi — xem log ở trên."
run("integrations.wilor.kaggle_runtime", *TRAIN_ARGS, "--stage", "train")
print(train_progress())
"""),
        markdown(
            "## So sánh với CNN MediaPipe\nBáo metric trên cửa sổ riêng và giao cửa sổ có cùng video/khung cuối/nhãn. Dự đoán baseline được tính lại FP32 từ checkpoint gốc để tránh argmax trên xác suất đã làm tròn. Đây là so sánh pipeline hoàn chỉnh: biểu diễn tọa độ và nội suy khác nhau."
        ),
        code("""
from IPython.display import FileLink, Markdown, display

run("integrations.wilor.kaggle_runtime", *TRAIN_ARGS, "--stage", "compare")
display(Markdown((EXPERIMENT / "REPORT.md").read_text()))
display(FileLink("/kaggle/working/wilor-cnn-results.zip"))
"""),
    ]
    grid_cells = [
        markdown(
            intro
            + """
## 03 — Chính sách nội suy × extractor, chấm trên cùng tập cửa sổ
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Add Input: code, data, reference và output của (các) phiên notebook 01. Không cần weights WiLoR hoặc MANO.

Thiết kế 2 × 3: {MediaPipe, WiLoR} × {nội suy baseline, chỉ bù khi còn 1 tay, nội suy ≤ 8 khung + cờ}. CNN cố định như bài báo, 5 seed, **30 lượt train chia cho 2 GPU**.
Mọi ô được chấm trên **cùng tập U** (mọi cửa sổ có nhãn). Cửa sổ một phương pháp không tạo được thì tính là sai (quy tắc chính) hoặc dùng MediaPipe-baseline làm dự phòng; luôn báo tỉ lệ phủ.
Chính sách được **chọn bằng validation** và ghi ra `selection.json` trước khi tính bất kỳ metric test nào. Giao thức đầy đủ (khóa bằng SHA-256) được in ở bên dưới.
"""
        ),
        code("""
DATA_ROOT = None
REFERENCE_ROOT = None
MANO_FILE = None
WEIGHTS_ROOT = None
RESUME_ARCHIVE = None  # policy-grid-results.zip của phiên trước nếu cần chạy tiếp; None = tự tìm
TRAIN_WORKERS_PER_GPU = 2  # số tiến trình train đồng thời mỗi GPU (CNN nhỏ)
STAGE = "train"
# Hash manifest cache WiLoR đã gộp và audit ở notebook 02
AUDITED_WILOR_MANIFEST = "2bac69573fbc6e32590c6a40abf85c814015700707002359b6141fcde78b9304"
assert 1 <= TRAIN_WORKERS_PER_GPU <= 3
"""),
        code(loader(manifest_hash)),
        code(
            common_setup
            + """
N_GPU = B["gpu_count"]()
print("Số GPU:", N_GPU, "|", B["gpu_usage"]())
"""
        ),
        code('run("integrations.wilor.kaggle_runtime", "--phase", "probe")'),
        markdown(
            "## Gộp cache WiLoR\nGộp lại 212 video từ output notebook 01 (kiểm tra hash từng file). Nếu manifest trùng bản đã audit ở notebook 02 thì không audit lại; nếu khác, notebook chạy audit đầy đủ trước khi dùng."
        ),
        code("""
CACHE = Path("/kaggle/working/wilor_cache")
GRID = Path("/kaggle/working/policy_grid")
ARCHIVE = Path("/kaggle/working/policy-grid-results.zip")
LOGS = Path("/kaggle/working/logs")
run("integrations.wilor.kaggle_runtime", "--phase", "merge", "--out", CACHE)
merged = B["sha256"](CACHE / "manifest.json")
print("Manifest WiLoR:", merged)
if merged == AUDITED_WILOR_MANIFEST:
    print("Trùng cache đã audit ở notebook 02.")
else:
    print("Khác cache notebook 02 → chạy audit đầy đủ.")
    run("integrations.wilor.full_cache_audit", "--cache", CACHE, "--out", "/kaggle/working/audit")
    print(Path("/kaggle/working/audit/REPORT.md").read_text())
"""),
        markdown(
            "## Giao thức đã khóa\nIn nguyên văn và SHA-256. Mọi file kết quả ghi lại hash này."
        ),
        code("""
from IPython.display import FileLink, Markdown, display

PROTOCOL = PROJECT / "integrations/wilor/POLICY_PROTOCOL.md"
print("SHA-256:", B["sha256"](PROTOCOL))
display(Markdown(PROTOCOL.read_text(encoding="utf-8")))
"""),
        markdown(
            "## Tập chung U và độ phủ (chưa train)\nTạo U cho validation/test, kiểm tra nhãn MediaPipe và WiLoR trùng từng khung, tính độ phủ của 6 ô. Nếu có ZIP của phiên trước, các lượt đã xong được khôi phục và sẽ được bỏ qua."
        ),
        code("""
GRID_ARGS = ["--wilor-cache", CACHE, "--out", GRID]
run("integrations.wilor.policy_grid", "--phase", "prepare", *GRID_ARGS)
resume = [Path(RESUME_ARCHIVE)] if RESUME_ARCHIVE else sorted(Path("/kaggle/input").rglob("policy-grid-results.zip"))
assert len(resume) <= 1, f"Nhiều ZIP để tiếp tục, đặt RESUME_ARCHIVE: {resume}"
if resume:
    run("integrations.wilor.policy_grid", "--phase", "restore", *GRID_ARGS, "--archive", resume[0])
"""),
        markdown(
            "## Train 6 ô × 5 seed song song trên các GPU\nMỗi tiến trình train một nhóm (ô, seed) trên một GPU; ZIP checkpoint cập nhật sau mỗi lượt xong (chỉ chứa lượt đã hoàn tất). Khoảng 30 lượt × 2–4 phút, chia cho `số GPU × TRAIN_WORKERS_PER_GPU` tiến trình."
        ),
        code("""
SEEDS = [42, 100, 2026, 7, 1234]
CELLS = [(e, p) for e in ("mediapipe", "wilor") for p in ("baseline", "single_observed_hand", "short_gap")]
items = [(e, p, s) for (e, p) in CELLS for s in SEEDS]
jobs = []
for gpu, chunk in B["assign_slots"](items, max(N_GPU, 1), TRAIN_WORKERS_PER_GPU):
    commands = []
    for e, p in dict.fromkeys((e, p) for e, p, _ in chunk):
        seeds = [s for e2, p2, s in chunk if (e2, p2) == (e, p)]
        commands.append(["integrations.wilor.policy_grid", "--phase", "train", *GRID_ARGS,
                         "--extractor", e, "--policy", p, "--seeds", *seeds, "--archive", ARCHIVE])
    jobs.append((f"grid_gpu{gpu}_{len(jobs)}", gpu, commands))


def grid_progress():
    done = len(list((GRID / "runs").glob("*/*/done.json")))
    return f"Lượt train đã xong: {done}/{len(items)}"


print(grid_progress())
procs = B["launch"](PYTHON, PROJECT, jobs, LOGS, stagger_seconds=5)
assert B["wait"](procs, every=120, progress=grid_progress), "Có lượt train lỗi — xem log ở trên."
print(grid_progress())
"""),
        markdown(
            "## Đánh giá theo giao thức\nThứ tự cố định: chấm validation → chọn chính sách cho mỗi extractor → ghi `selection.json` → mới chấm test, kiểm định H1–H3 (bootstrap theo video, 10.000 lần), kiểm tra tái lập."
        ),
        code("""
run("integrations.wilor.policy_grid", "--phase", "evaluate", *GRID_ARGS, "--archive", ARCHIVE)
display(Markdown((GRID / "report/REPORT.md").read_text(encoding="utf-8")))
display(FileLink(str(ARCHIVE)))
"""),
    ]
    postprocess_cells = [
        markdown(
            """# WiLoR → CNN trên Kaggle

## 04 — Hậu xử lý chuỗi thời gian (không train lại, chỉ cần CPU)
**Settings:** Accelerator = **None (CPU)**, Internet = **Off** (hoặc On đều được).
**Add Input:** `handwashing_code.zip` (bản mới), `handwashing_reference.zip` và output của notebook 03 (`policy-grid-results.zip`). Không cần video gốc, cache WiLoR, weights WiLoR hay MANO.

Quét hai nhánh hậu xử lý — **Online/Causal** (không nhìn tương lai) và **Offline/Non-causal** (toàn video) — trên `probs_val.npz` của 5 seed `wilor__baseline`, khóa lựa chọn vào `selection.json` trước khi đánh giá trên 42.138 cửa sổ test với bootstrap CI95 theo video (10.000 lần). Thời gian chạy khoảng dưới 1 phút.
"""
        ),
        code("""
REFERENCE_ROOT = None  # tự tìm qua reference_package.json
POLICY_GRID_ARCHIVE = None  # tự tìm policy-grid-results.zip trong /kaggle/input; đặt đường dẫn nếu có nhiều bản
STAGE = "postprocess"
"""),
        code(loader(manifest_hash)),
        code("""
import sys

mounted = B["mount_inputs"](PROJECT, STAGE, reference_override=REFERENCE_ROOT)
PYTHON = Path(sys.executable)


def run(module, *args):
    return B["run_module"](PYTHON, PROJECT, module, *args)


print("Input:", mounted)
print("Python (CPU, không cài thêm gói):", PYTHON)
"""),
        markdown(
            "## Giao thức đã khóa\nIn nguyên văn `POSTPROCESS_PROTOCOL.md` và SHA-256. Mọi tệp kết quả đều ghi hash này."
        ),
        code("""
from IPython.display import FileLink, Markdown, display

PROTOCOL = PROJECT / "integrations/wilor/POSTPROCESS_PROTOCOL.md"
print("SHA-256:", B["sha256"](PROTOCOL))
display(Markdown(PROTOCOL.read_text(encoding="utf-8")))
"""),
        markdown(
            "## Chạy chọn hậu xử lý trên validation và đánh giá test\n"
            "Tự động tìm `policy-grid-results.zip` từ output của notebook 03. Không huấn luyện lại, giữ nguyên độ phủ 99,4% trên test."
        ),
        code("""
import zipfile as _zf

if POLICY_GRID_ARCHIVE:
    SOURCE = Path(POLICY_GRID_ARCHIVE)
else:
    found = sorted(Path("/kaggle/input").rglob("policy-grid-results.zip"))
    assert len(found) == 1, f"Cần đúng 1 policy-grid-results.zip trong Input, tìm thấy: {found}"
    SOURCE = found[0]

OUT = Path("/kaggle/working/postprocess")
print("Nguồn xác suất:", SOURCE)
run("integrations.wilor.postprocess", "--source", SOURCE, "--out", OUT)

ZIP_OUT = Path("/kaggle/working/postprocess-results.zip")
with _zf.ZipFile(ZIP_OUT, "w", compression=_zf.ZIP_DEFLATED) as zf:
    for item in sorted(OUT.glob("*")):
        if item.is_file():
            zf.write(item, item.name)
display(Markdown((OUT / "REPORT.md").read_text(encoding="utf-8")))
display(FileLink(str(ZIP_OUT)))
"""),
    ]
    feature_cells = [
        markdown(
            intro
            + """
## 05 — Tối ưu đặc trưng đầu vào (Bước 4) trên `wilor__baseline`
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Add Input: `handwashing_code.zip` (bản mới), `handwashing_data.zip`, `handwashing_reference.zip` và output của (các) phiên notebook 01. Không cần weights WiLoR hoặc MANO.

Ablation 5 biến thể đặc trưng (`base`, `base_vel`, `base_inter`, `base_vel_inter`, `geom_full`) × 5 seed = **25 lượt train song song trên 2 GPU** (giữ nguyên `PaperCNN`, nội suy `baseline` và độ phủ 99,4%). Sau đó tự động chọn biến thể tốt nhất trên validation, áp dụng hậu xử lý Bước 7 (Online/Offline) và kiểm định bootstrap CI95 (F1–F3) trên 42.138 cửa sổ test.
"""
        ),
        code("""
DATA_ROOT = None
REFERENCE_ROOT = None
MANO_FILE = None
WEIGHTS_ROOT = None
RESUME_ARCHIVE = None  # feature-ablation-results.zip của phiên trước nếu cần chạy tiếp; None = tự tìm
TRAIN_WORKERS_PER_GPU = 2  # số tiến trình train đồng thời mỗi GPU
STAGE = "train"
AUDITED_WILOR_MANIFEST = "2bac69573fbc6e32590c6a40abf85c814015700707002359b6141fcde78b9304"
assert 1 <= TRAIN_WORKERS_PER_GPU <= 3
"""),
        code(loader(manifest_hash)),
        code(
            common_setup
            + """
N_GPU = B["gpu_count"]()
print("Số GPU:", N_GPU, "|", B["gpu_usage"]())
"""
        ),
        code('run("integrations.wilor.kaggle_runtime", "--phase", "probe")'),
        markdown(
            "## Gộp cache WiLoR\nGộp 212 video từ output notebook 01 và xác minh khớp bản đã audit."
        ),
        code("""
CACHE = Path("/kaggle/working/wilor_cache")
FEAT = Path("/kaggle/working/feature_ablation")
ARCHIVE = Path("/kaggle/working/feature-ablation-results.zip")
LOGS = Path("/kaggle/working/logs")
run("integrations.wilor.kaggle_runtime", "--phase", "merge", "--out", CACHE)
merged = B["sha256"](CACHE / "manifest.json")
print("Manifest WiLoR:", merged)
if merged == AUDITED_WILOR_MANIFEST:
    print("Trùng cache đã audit ở notebook 02.")
else:
    print("Khác cache notebook 02 → chạy audit đầy đủ.")
    run("integrations.wilor.full_cache_audit", "--cache", CACHE, "--out", "/kaggle/working/audit")
"""),
        markdown("## Giao thức đã khóa\nIn nguyên văn `FEATURE_PROTOCOL.md` và SHA-256."),
        code("""
from IPython.display import FileLink, Markdown, display

PROTOCOL = PROJECT / "integrations/wilor/FEATURE_PROTOCOL.md"
print("SHA-256:", B["sha256"](PROTOCOL))
display(Markdown(PROTOCOL.read_text(encoding="utf-8")))
"""),
        markdown(
            "## Chuẩn bị tập chung U và khôi phục checkpoint (nếu có)\nTạo U cho validation/test và khôi phục lượt đã xong từ `feature-ablation-results.zip` nếu phiên trước bị ngắt."
        ),
        code("""
FEAT_ARGS = ["--wilor-cache", CACHE, "--out", FEAT]
run("integrations.wilor.feature_ablation", "--phase", "prepare", *FEAT_ARGS)
resume = (
    [Path(RESUME_ARCHIVE)]
    if RESUME_ARCHIVE
    else sorted(Path("/kaggle/input").rglob("feature-ablation-results.zip"))
)
assert len(resume) <= 1, f"Nhiều ZIP để tiếp tục, đặt RESUME_ARCHIVE: {resume}"
if resume:
    run("integrations.wilor.feature_ablation", "--phase", "restore", *FEAT_ARGS, "--archive", resume[0])
"""),
        markdown(
            "## Train 5 biến thể × 5 seed song song trên các GPU\n25 lượt train chia đều cho `số GPU × TRAIN_WORKERS_PER_GPU` tiến trình; checkpoint cập nhật sau mỗi lượt xong."
        ),
        code("""
SEEDS = [42, 100, 2026, 7, 1234]
VARIANTS = ["base", "base_vel", "base_inter", "base_vel_inter", "geom_full"]
items = [(v, s) for v in VARIANTS for s in SEEDS]
jobs = []
for gpu, chunk in B["assign_slots"](items, max(N_GPU, 1), TRAIN_WORKERS_PER_GPU):
    commands = []
    for v in dict.fromkeys(v for v, _ in chunk):
        seeds = [s for v2, s in chunk if v2 == v]
        commands.append([
            "integrations.wilor.feature_ablation",
            "--phase",
            "train",
            *FEAT_ARGS,
            "--variant",
            v,
            "--seeds",
            *seeds,
            "--archive",
            ARCHIVE,
        ])
    jobs.append((f"feat_gpu{gpu}_{len(jobs)}", gpu, commands))


def feat_progress():
    done = len(list((FEAT / "runs").glob("*/*/done.json")))
    return f"Lượt train đã xong: {done}/{len(items)}"


print(feat_progress())
procs = B["launch"](PYTHON, PROJECT, jobs, LOGS, stagger_seconds=5)
assert B["wait"](procs, every=120, progress=feat_progress), "Có lượt train lỗi — xem log ở trên."
print(feat_progress())
"""),
        markdown(
            "## Đánh giá theo giao thức (Bước 4 + Bước 7)\nChọn biến thể tốt nhất và tham số hậu xử lý chỉ trên validation → ghi `selection.json` → chấm test và kiểm định F1–F3."
        ),
        code("""
run("integrations.wilor.feature_ablation", "--phase", "evaluate", *FEAT_ARGS, "--archive", ARCHIVE)
display(Markdown((FEAT / "report/REPORT.md").read_text(encoding="utf-8")))
display(FileLink(str(ARCHIVE)))
"""),
    ]
    arch_cells = [
        markdown(
            intro
            + """
## 06 — Nâng cấp kiến trúc thời gian & Augmentation (Bước 6) trên `base_vel_inter`
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Add Input: `handwashing_code.zip` (bản mới), `handwashing_data.zip`, `handwashing_reference.zip` và output của (các) phiên notebook 01. Không cần weights WiLoR hoặc MANO.

Ablation 5 cấu hình (`cnn_base`, `cnn_reg`, `tcn_reg`, `bigru_reg`, `tcn_bigru_reg`) × 5 seed = **25 lượt train song song trên 2 GPU** trên cùng đặc trưng thắng `base_vel_inter` (290 chiều) và độ phủ 99,4%. Tự động chọn kiến trúc tốt nhất và hậu xử lý Bước 7 chỉ trên validation, rồi kiểm định A1–A4 trên 42.138 cửa sổ test.
"""
        ),
        code("""
DATA_ROOT = None
REFERENCE_ROOT = None
MANO_FILE = None
WEIGHTS_ROOT = None
RESUME_ARCHIVE = None  # arch-ablation-results.zip của phiên trước nếu cần chạy tiếp; None = tự tìm
TRAIN_WORKERS_PER_GPU = 2  # giảm xuống 1 nếu thiếu VRAM khi chạy BiGRU/TCN
STAGE = "train"
AUDITED_WILOR_MANIFEST = "2bac69573fbc6e32590c6a40abf85c814015700707002359b6141fcde78b9304"
assert 1 <= TRAIN_WORKERS_PER_GPU <= 3
"""),
        code(loader(manifest_hash)),
        code(
            common_setup
            + """
N_GPU = B["gpu_count"]()
print("Số GPU:", N_GPU, "|", B["gpu_usage"]())
"""
        ),
        code('run("integrations.wilor.kaggle_runtime", "--phase", "probe")'),
        markdown(
            "## Gộp cache WiLoR\nGộp 212 video từ output notebook 01 và xác minh khớp bản đã audit."
        ),
        code("""
CACHE = Path("/kaggle/working/wilor_cache")
ARCH = Path("/kaggle/working/arch_ablation")
ARCHIVE = Path("/kaggle/working/arch-ablation-results.zip")
LOGS = Path("/kaggle/working/logs")
run("integrations.wilor.kaggle_runtime", "--phase", "merge", "--out", CACHE)
merged = B["sha256"](CACHE / "manifest.json")
print("Manifest WiLoR:", merged)
if merged == AUDITED_WILOR_MANIFEST:
    print("Trùng cache đã audit ở notebook 02.")
else:
    print("Khác cache notebook 02 → chạy audit đầy đủ.")
    run("integrations.wilor.full_cache_audit", "--cache", CACHE, "--out", "/kaggle/working/audit")
"""),
        markdown("## Giao thức đã khóa\nIn nguyên văn `ARCH_PROTOCOL.md` và SHA-256."),
        code("""
from IPython.display import FileLink, Markdown, display

PROTOCOL = PROJECT / "integrations/wilor/ARCH_PROTOCOL.md"
print("SHA-256:", B["sha256"](PROTOCOL))
display(Markdown(PROTOCOL.read_text(encoding="utf-8")))
"""),
        markdown(
            "## Chuẩn bị tập chung U và khôi phục checkpoint (nếu có)\nTạo U cho validation/test và khôi phục lượt đã xong từ `arch-ablation-results.zip` nếu phiên trước bị ngắt."
        ),
        code("""
ARCH_ARGS = ["--wilor-cache", CACHE, "--out", ARCH]
run("integrations.wilor.arch_ablation", "--phase", "prepare", *ARCH_ARGS)
resume = (
    [Path(RESUME_ARCHIVE)]
    if RESUME_ARCHIVE
    else sorted(Path("/kaggle/input").rglob("arch-ablation-results.zip"))
)
assert len(resume) <= 1, f"Nhiều ZIP để tiếp tục, đặt RESUME_ARCHIVE: {resume}"
if resume:
    run("integrations.wilor.arch_ablation", "--phase", "restore", *ARCH_ARGS, "--archive", resume[0])
"""),
        markdown(
            "## Train 5 cấu hình kiến trúc × 5 seed song song trên các GPU\n25 lượt train chia đều cho `số GPU × TRAIN_WORKERS_PER_GPU` tiến trình; checkpoint cập nhật sau mỗi lượt xong."
        ),
        code("""
SEEDS = [42, 100, 2026, 7, 1234]
ARCHS = ["cnn_base", "cnn_reg", "tcn_reg", "bigru_reg", "tcn_bigru_reg"]
items = [(a, s) for a in ARCHS for s in SEEDS]
jobs = []
for gpu, chunk in B["assign_slots"](items, max(N_GPU, 1), TRAIN_WORKERS_PER_GPU):
    commands = []
    for a in dict.fromkeys(a for a, _ in chunk):
        seeds = [s for a2, s in chunk if a2 == a]
        commands.append([
            "integrations.wilor.arch_ablation",
            "--phase",
            "train",
            *ARCH_ARGS,
            "--arch",
            a,
            "--seeds",
            *seeds,
            "--archive",
            ARCHIVE,
        ])
    jobs.append((f"arch_gpu{gpu}_{len(jobs)}", gpu, commands))


def arch_progress():
    done = len(list((ARCH / "runs").glob("*/*/done.json")))
    return f"Lượt train đã xong: {done}/{len(items)}"


print(arch_progress())
procs = B["launch"](PYTHON, PROJECT, jobs, LOGS, stagger_seconds=5)
assert B["wait"](procs, every=120, progress=arch_progress), "Có lượt train lỗi — xem log ở trên."
print(arch_progress())
"""),
        markdown(
            "## Đánh giá theo giao thức (Bước 6 + Bước 7)\nChọn kiến trúc tốt nhất và tham số hậu xử lý chỉ trên validation → ghi `selection.json` → chấm test và kiểm định A1–A4."
        ),
        code("""
run("integrations.wilor.arch_ablation", "--phase", "evaluate", *ARCH_ARGS, "--archive", ARCHIVE)
display(Markdown((ARCH / "report/REPORT.md").read_text(encoding="utf-8")))
display(FileLink(str(ARCHIVE)))
"""),
    ]
    for name, cells in (
        ("01_extract_wilor.ipynb", extract_cells),
        ("02_train_cnn.ipynb", train_cells),
        ("03_policy_grid.ipynb", grid_cells),
        ("04_postprocess.ipynb", postprocess_cells),
        ("05_feature_ablation.ipynb", feature_cells),
        ("06_arch_ablation.ipynb", arch_cells),
    ):
        value = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        for index, cell in enumerate(value["cells"]):
            cell["id"] = f"cell-{index:02d}"
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{name}:{index}", "exec")
        write_json(ROOT / "kaggle" / name, value)
        if importlib.util.find_spec("ruff") is not None:
            subprocess.run(
                [sys.executable, "-m", "ruff", "check", "--fix", str(ROOT / "kaggle" / name)],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-m", "ruff", "format", str(ROOT / "kaggle" / name)], check=True
            )
        shutil.copy2(ROOT / "kaggle" / name, destination / name)


def finish(destination, manifest_hash, expected_inputs=None):
    for name in ("README.md", "REVIEW.md"):
        shutil.copy2(ROOT / "kaggle" / name, destination / name)
    artifacts = {
        path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
        for path in destination.iterdir()
        if path.is_file()
        and path.name not in ("BUILD_MANIFEST.json", "VALIDATION.json")
        and not path.name.endswith(".part")
    }
    if expected_inputs:
        for name in ("handwashing_data.zip", "handwashing_reference.zip", "wilor_weights.zip"):
            if artifacts[name] != expected_inputs[name]:
                raise ValueError("An existing input archive changed; rebuild the full bundle")
    write_json(
        destination / "BUILD_MANIFEST.json",
        {
            "code_manifest_sha256": manifest_hash,
            "notebook_execution_on_laptop": False,
            "artifacts": artifacts,
        },
    )
    print(
        json.dumps(
            {name: round(info["bytes"] / 1024**2, 2) for name, info in artifacts.items()}, indent=2
        ),
        flush=True,
    )


def build(destination, code_only=False):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT) or destination == ROOT:
        raise ValueError("Build output must stay in a dedicated project subdirectory")
    destination.mkdir(parents=True, exist_ok=True)
    previous_artifacts, previous_bundle = None, None
    if code_only:
        previous_artifacts = read_json(destination / "BUILD_MANIFEST.json")["artifacts"]
        with zipfile.ZipFile(destination / "handwashing_code.zip") as archive:
            previous_bundle = json.loads(archive.read("bundle_manifest.json"))
    source_files = []
    for directory in ("reproduction", "integrations/wilor", "kaggle"):
        for path in (ROOT / directory).rglob("*"):
            if (
                path.is_file()
                and path.suffix in (".py", ".md", ".txt", ".json")
                and "__pycache__" not in path.parts
            ):
                source_files.append((path, path.relative_to(ROOT).as_posix()))
    for relative in ("data/split_info.json", "LICENSE"):
        source_files.append((ROOT / relative, relative))
    upstream = ROOT / "third_party/WiLoR"
    tracked = (
        subprocess.check_output(["git", "-C", str(upstream), "ls-files", "-z"]).decode().split("\0")
    )
    for name in filter(None, tracked):
        if name.startswith("wilor/") or name in (
            "mano_data/mano_mean_params.npz",
            "pretrained_models/model_config.yaml",
            "pretrained_models/dataset_config.yaml",
            "license.txt",
            "README.md",
        ):
            path = upstream / name
            if path.is_file() and "__pycache__" not in path.parts:
                source_files.append((path, "third_party/WiLoR/" + name))
    source_files = sorted(set(source_files), key=lambda item: item[1])
    pilot = read_json(ROOT / "data/landmarks_wilor_pilot/manifest.json")
    reference_files = [
        (path, path.relative_to(ROOT).as_posix())
        for path in (ROOT / "data/landmarks_repro").glob("*")
        if path.suffix in (".npz", ".json")
    ]
    reference_files += [
        (path, path.relative_to(ROOT).as_posix())
        for path in (ROOT / "data/landmarks_wilor_pilot").glob("*")
        if path.suffix in (".npz", ".json")
    ]
    for seed in SEEDS:
        directory = ROOT / "results_repro" / f"cnn_f64_k3_l2__norm_loc_imp_T48__s{seed}"
        for name in (
            "config.json",
            "done.json",
            "best_model.pt",
            "history.json",
            "probs_val.npz",
            "probs_test.npz",
        ):
            reference_files.append(
                (directory / name, (directory / name).relative_to(ROOT).as_posix())
            )
    bundle = {
        "format": "handwashing_kaggle_code_v1",
        "upstream_commit": "fcb911312a38fa8badd30d9656a167485d61b8f9",
        "mano_sha256": pilot["settings"]["mano_sha256"],
        "mano_included": False,
        "cache_settings": pilot["settings"],
        "baseline_manifest_sha256": digest(ROOT / "data/landmarks_repro/manifest.json"),
        "files": {name: digest(path) for path, name in source_files},
        "reference_files": {
            name: digest(path) for path, name in sorted(reference_files, key=lambda item: item[1])
        },
    }
    manifest_text = json.dumps(bundle, indent=2, ensure_ascii=False)
    manifest_hash = hashlib.sha256(manifest_text.encode()).hexdigest()
    if code_only and any(
        previous_bundle[key] != bundle[key]
        for key in ("reference_files", "cache_settings", "baseline_manifest_sha256")
    ):
        raise ValueError("Input definition changed; cannot refresh only code/notebooks")
    write_archive(
        destination / "handwashing_code.zip", source_files, "bundle_manifest.json", bundle
    )
    notebooks(manifest_hash, destination)
    if code_only:
        finish(destination, manifest_hash, previous_artifacts)
        return
    split = read_json(ROOT / "data/split_info.json")
    records = [r for part in ("train", "val", "test") for r in split[part]]
    data_files = []
    baseline = read_json(ROOT / "data/landmarks_repro/manifest.json")["videos"]
    for record in records:
        stem, loc = record["video_stem"], record["location"]
        for relative, expected in (
            (f"data/raw/{loc}/Videos/{record['filename']}", baseline[stem]["video_sha256"]),
            (
                f"data/raw/{loc}/Annotations/Annotator_1/{stem}.json",
                baseline[stem]["annotation_sha256"],
            ),
        ):
            source = ROOT / relative
            if digest(source) != expected:
                raise ValueError(f"Input changed: {relative}")
            data_files.append((source, relative))
    print("Packing fixed-split raw data (no model execution)...", flush=True)
    write_archive(
        destination / "handwashing_data.zip",
        data_files,
        "data_package.json",
        {
            "format": "handwashing_data_v1",
            "videos": len(records),
            "split_sha256": digest(ROOT / "data/split_info.json"),
        },
    )
    write_archive(
        destination / "handwashing_reference.zip",
        reference_files,
        "reference_package.json",
        {
            "format": "handwashing_reference_v1",
            "baseline_seeds": list(SEEDS),
            "pilot_videos": 3,
            "baseline_manifest_sha256": bundle["baseline_manifest_sha256"],
        },
    )
    weights_files = []
    for asset in read_json(ROOT / "integrations/wilor/upstream.json")["assets"].values():
        source = upstream / asset["path"]
        if source.stat().st_size != asset["bytes"] or digest(source) != asset["sha256"]:
            raise ValueError(f"Weight checksum differs: {source.name}")
        weights_files.append((source, asset["path"]))
    print("Packing public WiLoR weights; MANO is excluded...", flush=True)
    write_archive(
        destination / "wilor_weights.zip",
        weights_files,
        "weights_package.json",
        {"format": "wilor_weights_v1", "mano_included": False},
    )
    finish(destination, manifest_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/kaggle_bundle")
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Refresh code/notebooks while verifying and reusing existing large input archives",
    )
    args = parser.parse_args()
    build(args.out, args.code_only)

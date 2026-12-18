"""Write notebooks/train_smolvla_colab.ipynb. Run after changing this file or
src/minivla/cloud_sync.py:  uv run python scripts/build_notebook.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks" / "train_smolvla_colab.ipynb"

INTRO = """# SmolVLA 미세조정 (Colab)

위에서부터 차례로 실행합니다. 처음에는 아래 설정을 그대로 두고(시험 학습 200스텝) 끝까지 돌려,
마지막에 나오는 **예상 시간**을 확인하세요. 본 학습은 `RUN_ID`와 `STEPS`만 바꿔 다시 실행합니다.

- 준비물: 내 Google Drive의 `physical-ai-lab/` 폴더에 `clean_v1.zip` (또는 `clean50_v1.zip`)
- 결과: Drive의 `physical-ai-lab/outputs/<RUN_ID>/checkpoints/`
- 중간에 연결이 끊기면 같은 설정으로 처음부터 다시 실행하세요. 마지막으로 저장된 지점에서 이어 갑니다.
- 이 노트북은 어디에도 모델이나 데이터를 공개 업로드하지 않습니다.
"""

SETTINGS = """DATASET = "clean_v1"        # Drive에 올린 zip 이름 (clean_v1 또는 clean50_v1)
RUN_ID = "smolvla_smoke"    # 본 학습: smolvla_clean200 / smolvla_clean50
STEPS = 200                 # 본 학습: 20000
BATCH = 64
SAVE_EVERY = 5000
"""

SETUP = """from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
DRIVE = Path("/content/drive/MyDrive/physical-ai-lab")
ZIP = DRIVE / f"{DATASET}.zip"
DATA = Path("/content/data") / DATASET
RUN = Path("/content/outputs") / RUN_ID
SAVED = DRIVE / "outputs" / RUN_ID
assert ZIP.exists(), f"{ZIP} 가 없습니다. Drive의 physical-ai-lab 폴더에 zip을 올렸는지 확인하세요."
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""

INSTALL = """!pip install -q "lerobot[smolvla,dataset,training]==0.7.1"
"""

UNPACK = """import shutil, zipfile
if not (DATA / "meta" / "info.json").exists():
    shutil.rmtree(DATA, ignore_errors=True)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(DATA.parent)
assert (DATA / "meta" / "info.json").exists(), "zip 안에 데이터셋 폴더가 없습니다."
print("데이터 준비 완료:", DATA)
"""

TRAIN = """import re, subprocess, threading, time

resumed_from = restore_from_drive(SAVED, RUN)
if resumed_from is not None and resumed_from >= STEPS:
    raise SystemExit(f"{RUN_ID} 는 이미 {resumed_from} 스텝까지 끝났습니다. RUN_ID를 바꾸세요.")
if resumed_from is None:
    assert not SAVED.exists() or not any(SAVED.iterdir()), f"{SAVED} 에 다른 결과가 있습니다. RUN_ID를 바꾸세요."
    command = [
        "lerobot-train",
        f"--dataset.repo_id=local/{DATASET}",
        f"--dataset.root={DATA}",
        "--policy.path=lerobot/smolvla_base",
        "--policy.device=cuda",
        "--policy.empty_cameras=0",
        "--policy.push_to_hub=false",
        "--trackio.push_to_hub=false",
        '--rename_map={"observation.images.front": "observation.images.camera1"}',
        f"--steps={STEPS}",
        f"--batch_size={BATCH}",
        f"--save_freq={min(SAVE_EVERY, STEPS)}",
        "--num_workers=4",
        "--log_freq=50",
        f"--output_dir={RUN}",
    ]
    print("새로 시작합니다.")
else:
    command = [
        "lerobot-train",
        f"--config_path={RUN}/checkpoints/last/pretrained_model/train_config.json",
        "--resume=true",
        f"--steps={STEPS}",
    ]
    print(f"{resumed_from} 스텝에서 이어 갑니다.")

stop = threading.Event()
def keep_saving():
    while not stop.wait(120):
        for step in save_to_drive(RUN, SAVED):
            print(f"[Drive에 저장] {step} 스텝")
threading.Thread(target=keep_saving, daemon=True).start()

step_seconds = []
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    found = re.search(r"step_s:([0-9.]+)", line)
    if found:
        step_seconds.append(float(found.group(1)))
    if " step:" in line or "rror" in line or "Traceback" in line or "Checkpoint" in line:
        print(line.rstrip()[-220:])
code = process.wait()
stop.set()
for step in save_to_drive(RUN, SAVED):
    print(f"[Drive에 저장] {step} 스텝")
assert code == 0, "학습이 오류로 끝났습니다. 위 출력의 마지막 부분을 복사해 알려 주세요."

if step_seconds:
    per_step = sorted(step_seconds)[len(step_seconds) // 2]
    print(f"\\n스텝당 {per_step:.2f}초  →  20,000스텝 예상 {per_step * 20000 / 3600:.1f}시간, 10,000스텝 예상 {per_step * 10000 / 3600:.1f}시간")
"""

SUMMARY = """for folder in sorted((SAVED / "checkpoints").iterdir()):
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9
    print(f"{folder.name}  {size:.2f} GB")
print("\\n내려받을 폴더:", SAVED / "checkpoints")
"""


def cells() -> list[tuple[str, str]]:
    sync = (REPO / "src" / "minivla" / "cloud_sync.py").read_text()
    return [
        ("markdown", INTRO),
        ("code", SETTINGS),
        ("code", SETUP),
        ("code", INSTALL),
        ("code", UNPACK),
        ("code", sync),
        ("code", TRAIN),
        ("code", SUMMARY),
    ]


def build() -> str:
    notebook = {
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
            | ({"outputs": [], "execution_count": None} if kind == "code" else {})
            for kind, text in cells()
        ],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(build())
    print("wrote", OUT)

# 작은 VLA 한 바퀴 — 4단계(VLA 미세조정) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 공개 소형 VLA(SmolVLA)를 우리 시뮬레이션 데이터로 미세조정하고, 3단계와 같은 평가 100회로 ACT 기준선과 비교한다. 시연이 적을 때(50개)와 많을 때(200개)를 함께 봐서 "사전학습 모델은 적은 데이터로도 되는가"에 답한다.

**Architecture:** 돈이 들지 않는 준비(명령 검증, 평가기 확장, 비교용 ACT 학습)를 Mac에서 먼저 끝낸다. 학습만 클라우드 GPU(Colab)에서 하고, 체크포인트를 Mac으로 가져와 3단계와 똑같은 평가기로 잰다. 데이터와 체크포인트는 사용자의 비공개 Google Drive로만 오간다.

**Tech Stack:** LeRobot 0.7.1 `lerobot[smolvla]`(transformers 5.22, accelerate), 사전학습 가중치 `lerobot/smolvla_base`(공개 다운로드), Google Colab GPU, 기존 `minivla` 패키지.

**Spec:** `docs/superpowers/specs/2026-12-15-mini-vla-loop-design.md` (4단계: "VLA 성공률 수치, 데이터 양 실험 표")

## Global Constraints

- 비용이 발생하는 단계는 실행 전에 사용자에게 확인한다. 확인받은 금액을 넘길 것 같으면 멈추고 다시 묻는다.
- 결제, 계정 생성, 로그인은 사용자가 직접 한다. 에이전트는 노트북과 안내만 준비한다.
- 어디에도 공개 업로드하지 않는다. 모든 학습 명령에 `--policy.push_to_hub=false --trackio.push_to_hub=false`.
- 평가는 3단계와 같다: 시드 100000부터 100회, 10스텝 연속 들기, 윌슨 95% 구간. 평가 시드로 설정을 고르지 않는다(설정 선택은 시드 200000 이상).
- 구간이 겹치면 "차이 없음"으로 적는다.
- 품질 검사 코드는 정답표를 읽지 않는다(기존 규칙 유지).
- 작업 브랜치: `mini-vla-loop-stage4` (현재 브랜치에서 분기).
- 첫 본 학습의 성공률이 5% 미만이면 원인 분석을 한 번만 하고(Task 5 Step 5), 그래도 안 되면 추가 지출 없이 멈추고 "안 된 이유"를 결과로 적는다.

## 확인된 사실 (2026-12-16 조사)

- SmolVLA 공식 미세조정 권장: 배치 64, 20,000스텝, "A100 한 장에서 약 4시간". 시연 50개가 출발점, 25개는 부족했다고 문서에 적혀 있음.
- `smolvla_base`는 카메라 이름 `camera1, camera2, camera3`을 기대한다. 우리 데이터는 `observation.images.front` 하나뿐이므로 `--rename_map='{"observation.images.front": "observation.images.camera1"}'`과 `--policy.empty_cameras=2`가 필요하다(Task 1에서 실제로 도는지 검증).
- SmolVLA 기본값: 동작 묶음 50, 한 번에 50스텝 실행, 잡음 제거 10단계, 영상 512×512로 확대. ACT(묶음 100)와 다르므로 기록에 남긴다.
- 현재 Mac 환경에는 `transformers`가 없다 → `lerobot[smolvla]` 추가 설치 필요.
- 비용 추정(확정 아님): Colab 유료 이용권(약 1.5만 원 단위)으로 A100을 8~10시간쯤 쓸 수 있는 수준. 본 학습 2회 ≈ 8시간이면 **약 2~4만 원**. 정확한 값은 Task 5의 시험 학습에서 초당 스텝을 재서 다시 계산하고, 그 숫자로 확인을 받는다.

## Review Focus

1. 체크포인트 종류를 알 수 없을 때(`config.json`의 type이 act/smolvla가 아님) → 평가 전에 알기 쉬운 오류.
2. 부분 데이터셋에서 요청 개수가 0이거나 원본보다 많을 때 → 거부.
3. 부분 데이터셋 출력 폴더가 이미 있을 때 → 거부.
4. 노트북의 학습 명령에서 업로드 차단 플래그나 카메라 이름 매핑이 빠졌을 때 → 테스트가 잡는다.
5. Colab이 중간에 끊겼을 때 → Drive에 저장된 체크포인트에서 이어서 학습.

---

### Task 1: 무료 사전 검증 (Mac)

**Files:**
- Modify: `pyproject.toml` (`lerobot[dataset,training,smolvla]`), `uv.lock`
- Create: `scripts/train_smolvla.sh`, `configs/smolvla.yaml`, `docs/decisions/stage4.md`

**Interfaces:**
- Produces: `scripts/train_smolvla.sh <dataset_root> <run_id> [steps] [batch] [device]` → `outputs/<run_id>/`. 이미 있으면 거부. `configs/smolvla.yaml`: `steps: 20000, batch_size: 64, save_freq: 5000, device: cuda`.

- [ ] **Step 1:** 의존성 추가 후 `uv sync`. `uv run pytest -q` → 69 passed(기존 것이 안 깨졌는지).
- [ ] **Step 2:** `train_smolvla.sh` 작성. 내용: `--policy.path=lerobot/smolvla_base`, 위의 `--rename_map`, `--policy.empty_cameras=2`, 업로드 차단 두 플래그.
- [ ] **Step 3:** Mac에서 `scripts/train_smolvla.sh data/clean_v1 smolvla_smoke 20 2 mps` (mps가 안 되면 cpu).
  Expected: 20스텝이 오류 없이 끝나고 `outputs/smolvla_smoke/checkpoints/last/pretrained_model/config.json`의 `type`이 `smolvla`. 특징 불일치 오류가 나면 매핑·`empty_cameras`를 고쳐 다시(돈 쓰기 전에 여기서 잡는 것이 목적).
- [ ] **Step 4:** 그 체크포인트로 Mac 추론 1회 시간(동작 묶음 하나)을 잰다. 에피소드당 4회 추론이므로 100회 평가 예상 시간을 계산.
  Expected: 100회 평가가 1시간 이내. 넘으면 평가도 Colab에서 하도록 Task 4를 바꾸고 Ruling으로 남긴다.
- [ ] **Step 5:** `docs/decisions/stage4.md`에 실제 쓴 플래그, 잰 시간, HF에 아무것도 만들어지지 않았음을 확인한 방법을 적는다. Commit — `stage 4 local preflight`.

### Task 2: 부분 데이터셋과 비교용 ACT (Mac, 무료)

**Files:**
- Create: `src/minivla/subset.py`, `tests/test_subset.py`

**Interfaces:**
- Consumes: `dataset_io.open_dataset, episode_bounds, load_episode, write_dataset`.
- Produces: `take_first(root: Path, out: Path, n: int) -> int`, CLI `python -m minivla.subset --data … --out … --n …`.

- [ ] **Step 1: 실패하는 테스트**
```python
def test_take_first_keeps_the_first_n_episodes_in_order(small_dataset, tmp_path):
    assert take_first(small_dataset, tmp_path / "s", 2) == 2
    kept = read_episodes(tmp_path / "s"); original = read_episodes(small_dataset)
    assert len(kept) == 2 and np.array_equal(kept[1].actions, original[1].actions)
def test_take_first_refuses_zero_or_more_than_exists(small_dataset, tmp_path):
    for n in (0, 99):
        with pytest.raises(ValueError): take_first(small_dataset, tmp_path / f"s{n}", n)
def test_take_first_refuses_existing_out(small_dataset, tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(FileExistsError): take_first(small_dataset, tmp_path / "s", 1)
```
- [ ] **Step 2:** `uv run pytest tests/test_subset.py -q` → FAIL (모듈 없음).
- [ ] **Step 3:** `take_first` 구현(스트리밍으로 쓴다). → PASS.
- [ ] **Step 4:** `python -m minivla.subset --data data/clean_v1 --out data/clean50_v1 --n 50`.
- [ ] **Step 5:** `scripts/train_act.sh data/clean50_v1 act_clean50` (백그라운드, 약 2시간 50분) → 평가 `--run-id act_clean50`. Commit — `subset tool and ACT on 50 demos`.

### Task 3: 평가기가 SmolVLA 체크포인트를 읽게 하기

**Files:**
- Modify: `src/minivla/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces: `policy_type(checkpoint: Path) -> str`(`config.json`의 `type`), `load_policy(checkpoint: Path, n_action_steps: int | None = None)` — `act`/`smolvla`를 불러오고 그 외는 `ValueError`. CLI는 `load_policy`를 쓰고, 기록의 config에 `policy_type`을 넣는다. 기존 `load_act_policy`는 `load_policy`로 대체.

- [ ] **Step 1: 실패하는 테스트**
```python
def test_policy_type_reads_the_checkpoint_config(tmp_path):
    (tmp_path / "config.json").write_text('{"type": "smolvla"}')
    assert policy_type(tmp_path) == "smolvla"
def test_load_policy_refuses_an_unknown_policy_type(tmp_path):
    (tmp_path / "config.json").write_text('{"type": "diffusion"}')
    with pytest.raises(ValueError, match="diffusion"): load_policy(tmp_path)
```
- [ ] **Step 2:** FAIL 확인 → 구현 → PASS. 카메라 이름 매핑은 체크포인트에 저장된 전처리기를 그대로 쓰고, 저장돼 있지 않으면 평가기에서 같은 매핑을 적용한다.
- [ ] **Step 3:** Task 1의 `smolvla_smoke` 체크포인트로 2회 평가(시드 200000, `--run-id` 임시, 끝나면 기록 삭제).
  Expected: 오류 없이 끝남(성공률은 0이어도 됨). ACT 체크포인트 2회 평가도 여전히 동작.
- [ ] **Step 4:** `uv run pytest -q` 전체 PASS. Commit — `evaluate SmolVLA checkpoints`.

### Task 4: Colab 노트북과 사용자 안내

**Files:**
- Create: `notebooks/train_smolvla_colab.ipynb`, `docs/stages/04-vla-colab-guide.md`, `tests/test_notebook.py`, `scripts/pack_for_cloud.sh`

**Interfaces:**
- Produces: `scripts/pack_for_cloud.sh <dataset_root>` → `outputs/cloud/<name>.zip`. 노트북 맨 위 설정 칸: `DATASET`, `RUN_ID`, `STEPS`, `BATCH`. 노트북은 Drive의 `physical-ai-lab/` 폴더에서 zip을 읽고 `physical-ai-lab/outputs/<RUN_ID>/`에 저장하며, 같은 `RUN_ID`의 체크포인트가 있으면 `--resume=true`로 이어 간다. 끝에 초당 스텝과 전체 예상 시간을 출력한다.

- [ ] **Step 1: 실패하는 테스트** — 노트북의 코드 칸을 모두 이어 붙인 글에 `--policy.push_to_hub=false`, `--trackio.push_to_hub=false`, `observation.images.camera1`, `--policy.empty_cameras=2`, `lerobot[smolvla]==0.7.1`이 들어 있고 `huggingface-cli login`·`push_to_hub=true`가 없는지 확인.
- [ ] **Step 2:** FAIL 확인 → 노트북 작성 → PASS.
- [ ] **Step 3:** 안내 문서(한국어, 화면 순서대로): Colab 이용권 결제, GPU 고르기, zip을 Drive에 올리기, 노트북 열어 실행, 끝나면 체크포인트 폴더 내려받기. 결제 화면과 금액은 사용자가 직접 확인한다고 명시.
- [ ] **Step 4:** `pack_for_cloud.sh`로 `clean_v1`, `clean50_v1`을 묶는다. Commit — `Colab notebook and guide`.

### Task 5: 클라우드 학습과 평가 — **비용 관문**

**Files:**
- Create: `runs/smolvla_clean200/run.json`, `runs/smolvla_clean50/run.json` (평가기가 생성)

- [ ] **Step 1 (멈춤):** 사용자에게 안내 문서와 예상 비용을 보여주고 진행 여부와 한도 금액을 확인받는다. 답이 없으면 진행하지 않는다.
- [ ] **Step 2 (사용자 실행):** 시험 학습 — `STEPS=200`. 노트북이 출력한 초당 스텝으로 본 학습 2회의 시간·비용을 다시 계산해 사용자에게 알린다. 한도를 넘으면 스텝 수를 줄이는 안(예: 10,000)을 제시하고 다시 확인.
- [ ] **Step 3 (사용자 실행):** 본 학습 `smolvla_clean200`(20,000스텝, 배치 64) → 체크포인트를 `outputs/smolvla_clean200/`에 내려받음.
- [ ] **Step 4:** Mac에서 평가 — `python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id smolvla_clean200 --videos 6`.
  Expected: 성공률 수치가 기록됨. 5% 이상이면 Step 6으로.
- [ ] **Step 5 (성공률 5% 미만일 때만):** 추가 지출 없이 원인 분석 — 학습 손실 곡선, 모델이 내는 동작 값의 범위와 시연 동작 범위 비교, 평가 영상에서 팔이 어디로 가는지, 중간 체크포인트(5,000/10,000/15,000) 20회씩 평가(시드 200000). 원인이 설정 문제로 확인되고 고칠 수 있으면 사용자에게 재학습 1회 비용을 확인받는다. 아니면 멈추고 결과로 적는다.
- [ ] **Step 6 (사용자 실행):** `smolvla_clean50` 학습 → 내려받아 같은 명령으로 평가(`--data data/clean50_v1`).

### Task 6: 결과 문서

**Files:**
- Create: `docs/stages/04-vla.md`
- Modify: `README.md`

- [ ] **Step 1:** `python -m minivla.runs table` → ACT/SmolVLA × 50/200 네 줄(+3단계 세 줄).
- [ ] **Step 2:** `04-vla.md`: 표, 해석(구간이 겹치면 "차이 없음"), 실제 든 비용과 시간, 두 모델의 조건 차이(동작 묶음 길이, 학습 스텝, 사전학습 여부, 장비), 말해 주지 않는 것, 성공·실패 영상 경로, 5단계(경량화) 권고.
- [ ] **Step 3:** README에 4단계 재현 명령과 결과 표 추가. `uv run pytest -q` 전체 PASS. Commit — `SmolVLA fine-tuning results`.

## 이 계획에 넣지 않은 것

- 불량 섞인 데이터로 SmolVLA 학습(3단계에서 ACT로 이미 확인, 비용만 늘어남).
- 학습 운에 따른 흔들림 측정(설정당 1회 학습 유지. 비용이 배로 듦).
- 5단계 경량화, 6단계 최종 보고서·영상 — 4단계 숫자를 본 뒤 별도 계획.

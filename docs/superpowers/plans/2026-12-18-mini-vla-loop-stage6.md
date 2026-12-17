# 작은 VLA 한 바퀴 — 6단계(보고서·영상·저장소 정리) 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 면접관이 10분 안에 훑어볼 수 있는 최종 보고서와 2~3분 시연 영상을 만들고, 새 폴더에서 README만 보고 평가를 다시 돌려 보고서 수치와 맞는지 확인한다.

**Architecture:** 새 학습·새 측정은 없다. 이미 `runs/`에 기록된 결과와 `outputs/`의 평가 영상을 재료로 쓴다. 보고서와 영상 자막의 숫자는 테스트가 `runs/` 기록과 대조한다. 영상은 Python(imageio + Pillow)으로 프레임을 직접 합성한다. 재현 확인은 저장소를 새 폴더에 복제해서 한다.

**Tech Stack:** Python 3.12 / uv, pytest, imageio[ffmpeg] 2.38, Pillow 13, 기존 `minivla` 패키지(LeRobot 0.7.1, MuJoCo).

**Spec:** `docs/superpowers/specs/2026-12-15-mini-vla-loop-design.md` (5절 "진행 순서"의 6단계, 2절 실패 조건)

## Global Constraints

- 비용 0원. 유료 서비스, 클라우드 GPU를 쓰지 않는다.
- **어디에도 올리지 않는다.** `git push`, GitHub 저장소 생성, Hugging Face 업로드, 영상 업로드는 이 계획의 범위 밖이다. 마지막 절 "공개 여부(사용자 결정)"에 적힌 대로 사용자가 정한다.
- 새 학습을 하지 않는다. 평가 시드(100000~)에서 새로 재는 것은 Task 2의 재현 확인 2건뿐이고, 그 결과로 어떤 설정도 고르지 않는다.
- 보고서·README·영상에 적는 모든 성공률은 `runs/`의 기록과 일치해야 한다. 구간이 겹치는 비교는 "차이 없음"으로 쓴다.
- 품질 점검 코드(`src/minivla/quality/`)는 건드리지 않는다. 정답 표시(`labels.jsonl`)는 영상 재료를 고를 때만 읽는다.
- 사용자 이름, 이메일, 지원 회사 이름을 보고서·README·영상에 넣지 않는다.
- 브랜치: `mini-vla-loop-stage5` 위에 `mini-vla-loop-stage6`를 만든다. 커밋 메시지는 `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`로 끝낸다.
- 명령은 저장소 루트에서 `export MUJOCO_GL=glfw` 후 `uv run ...`으로 실행한다. 전체 테스트 명령은 `uv run pytest -q` (시작 시점 107개 통과).

## 계획을 쓰며 확인한 사실

- 평가 영상은 320×240, 30fps, 약 4초. 위치: `outputs/<run>/eval_videos/episode_00N_{success,fail}.mp4`. 같은 번호는 같은 원통 위치(시드 100000+N)다.
  - 6개씩: `act_raw`, `act_cleaned`, `act_clean200`, `act_clean50`, `smolvla_clean200`, `smolvla_clean50`
  - 4개씩: `smolvla_clean200_seeded`, `smolvla_clean200_light`, `smolvla_clean200_replan`
- 이 Mac의 ffmpeg에는 글자를 그리는 필터(drawtext, subtitles)가 없다. 그래서 자막은 Pillow로 그린다. 한글 글꼴 `/System/Library/Fonts/AppleSDGothicNeo.ttc`로 한글이 그려지는 것을 확인했다.
- 품질 점검 화면 캡처가 이미 있다: `docs/stages/img/quality-review.jpg`.
- `evaluate.preflight`는 체크포인트가 기억하는 학습 데이터 경로가 이 컴퓨터에 있으면 경로가 똑같아야만 통과시킨다. 같은 컴퓨터의 새 폴더에서는 원래 경로가 남아 있으므로 재현이 막힌다(Task 1에서 고친다).
- 데이터 지문(`runs.dataset_fingerprint`)은 영상 파일까지 바이트 단위로 읽는다. 데이터를 새로 생성했을 때 지문이 같을지는 확인되지 않았다(Task 2에서 확인하고 결과를 적는다).
- 체크포인트 크기: ACT 197MB, SmolVLA 868MB (`outputs/<run>/checkpoints/last/pretrained_model`). `data/` 전체 352MB.
- 기록된 확정 결과(시드 100000, 100회): `act_clean200` 84, `act_raw` 10, `act_cleaned` 88, `act_clean50` 68, `smolvla_clean200` 44, `smolvla_clean50` 37, `smolvla_clean200_seeded` 51, `smolvla_clean200_light` 41, `smolvla_clean200_replan` 67, `act_clean200_timed` 84.

## Review Focus

1. 설정이 다른 두 기록(시드, 횟수, 추론 설정, 모델 종류 중 하나라도 다름)을 재현 비교에 넣으면 "통과"가 아니라 "비교 불가"가 나와야 한다. → Task 1
2. 폴더 이름만 같고 내용이 다른 데이터로 평가를 기록하려 하면 여전히 거절해야 한다(경로 검사를 느슨하게 만들면서 생길 수 있는 구멍). → Task 1
3. 보고서의 숫자 하나를 손으로 잘못 고치면(예: 67/100 → 76/100) 테스트가 실패해야 한다. → Task 3
4. 영상 재료 파일 하나가 없으면, 영상을 쓰기 시작하기 전에 그 파일 이름을 대며 멈춰야 한다. → Task 4
5. 길이가 다른 클립을 나란히 놓으면 짧은 쪽이 마지막 장면에 멈춰 있어야 한다(검은 화면이나 오류가 아니라). → Task 4

---

### Task 1: 재현 비교 명령과 경로 검사 수정

**Files:**
- Modify: `src/minivla/runs.py`, `src/minivla/evaluate.py`
- Test: `tests/test_runs.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces: `runs.compare_runs(reference_id: str, new_id: str, runs_dir: Path = RUNS_DIR) -> dict` — 키 `verdict`(`"same"` | `"within"` | `"different"` | `"not_comparable"`), `reference`, `new`(각 `"k/n"` 문자열), `reasons`(list[str]), `same_data`(bool, 지문 일치 여부).
- Produces: CLI `python -m minivla.runs check <reference_id> <new_id>` — 한 줄 요약을 출력하고 `same`/`within`이면 종료 코드 0, 그 외 1. 없는 run id는 `parser.error`(종료 코드 2).
- 판정 규칙: `config`의 `n`, `seed`, `cube_range`, `policy_type`과 `inference`(있는 쪽만 있으면 다름으로 봄. 둘 다 없으면 `n_action_steps`를 비교)가 하나라도 다르면 `not_comparable`이고 `reasons`에 다른 항목 이름을 넣는다. 같으면 성공 수가 같을 때 `same`, 새 성공률이 기준 기록의 `ci_low`~`ci_high` 안이면 `within`, 밖이면 `different`.

- [ ] **Step 1: 실패하는 테스트 작성 (`tests/test_runs.py`)**

기존 `_timed_run` 도우미로 기록을 만들어 쓴다(필요하면 `seed`, `successes` 인자를 받도록 넓힌다).

```python
def test_compare_runs_same_count_is_same(tmp_path): ...
    # 기준 67/100, 새 67/100 → verdict == "same", same_data True
def test_compare_runs_inside_the_reference_interval_is_within(tmp_path): ...
    # 기준 67/100 (구간 0.573~0.754), 새 60/100 → "within"
def test_compare_runs_outside_the_reference_interval_is_different(tmp_path): ...
    # 기준 67/100, 새 50/100 → "different"
def test_compare_runs_with_other_settings_is_not_comparable(tmp_path): ...
    # 새 기록의 inference.num_steps만 다름 → "not_comparable", "inference" in reasons
    # seed만 다름 → "not_comparable", "seed" in reasons
def test_check_cli_exit_codes(tmp_path, monkeypatch, capsys): ...
    # same → main(["check", a, b]) 정상 반환 또는 SystemExit(0); different → SystemExit(1); 없는 id → SystemExit(2)
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_runs.py -q -k "compare or check_cli"` / Expected: FAIL (`compare_runs` 없음)
- [ ] **Step 3: `compare_runs`와 `check` 하위 명령 구현** (`runs.py`의 기존 argparse 하위 명령 구조를 따른다)
- [ ] **Step 4: 통과 확인** — 같은 명령 / Expected: PASS
- [ ] **Step 5: 경로 검사 실패 테스트 작성 (`tests/test_evaluate.py`)**

```python
def test_preflight_accepts_an_identical_copy_of_the_training_data(tmp_path): ...
    # 원본 d/clean_v1과 그대로 복사한 e/clean_v1 (둘 다 존재). 체크포인트의 train_config는 원본 경로.
    # preflight(checkpoint, e/clean_v1, "r", runs_dir=tmp_path/"runs") → 오류 없음
def test_preflight_still_rejects_same_named_data_with_other_contents(tmp_path): ...
    # e/clean_v1의 파일 하나를 바꿈 → ValueError
```

- [ ] **Step 6: 실패 확인** — Run: `uv run pytest tests/test_evaluate.py -q -k preflight` / Expected: 첫 테스트 FAIL(`ValueError: the checkpoint was trained on ...`), 둘째는 PASS(이미 거절함. 수정 뒤에도 통과해야 하는 지킴이 테스트다)
- [ ] **Step 7: `preflight` 수정** — 두 경로가 모두 있고 서로 다를 때, 폴더 이름이 같고 `dataset_fingerprint`가 같으면 통과시킨다. 나머지 분기는 그대로 둔다.
- [ ] **Step 8: 전체 테스트** — Run: `uv run pytest -q` / Expected: 모두 통과 (107 + 새 테스트 7)
- [ ] **Step 9: 커밋** — `git add src/minivla/runs.py src/minivla/evaluate.py tests/test_runs.py tests/test_evaluate.py && git commit -m "runs: reproduction check; evaluate: accept an identical copy of the training data"`

---

### Task 2: 새 폴더에서 재현 확인

코드 변경이 없는 실행 작업이다. 결과는 `docs/reproduce.md`에 적는다. 소요 시간 예상: 40~60분(대부분 기다리는 시간).

**Files:**
- Create: `docs/reproduce.md`
- Modify: `README.md` (재현 절차에서 틀리거나 빠진 줄이 발견되면 그 줄만)

**Interfaces:**
- Consumes: Task 1의 `python -m minivla.runs check`, 수정된 `preflight`.

- [ ] **Step 1: 복제** — 새 폴더 `R=/Users/admin/Documents/KREWX/physical-ai-lab-repro` (없어야 한다. 있으면 멈추고 사용자에게 묻는다). `git clone /Users/admin/Documents/KREWX/physical-ai-lab "$R" && cd "$R" && git checkout mini-vla-loop-stage6`
- [ ] **Step 2: README의 첫 블록 그대로 실행** — `uv sync`, `export MUJOCO_GL=glfw`, `uv run python scripts/stage0_smoke.py`, `uv run pytest -q` / Expected: 스모크가 영상 하나를 저장하고, 테스트가 원본 저장소와 같은 개수로 통과. 여기서 README에 없는 준비물이 필요했다면 적어 두었다가 README를 고친다.
- [ ] **Step 3: 데이터 다시 생성하고 지문 비교** — `uv run python -m minivla.generate --out data/clean_v1 --n 200 --defect-ratio 0 --seed 0`, 이어서 `uv run python -c "from minivla.runs import dataset_fingerprint as f; print(f('data/clean_v1'))"` / Expected: `fecfb7ef87efc79d`와 같으면 "데이터 생성이 바이트 단위로 재현됨"으로 기록. 다르면 실패가 아니다: 어떤 파일이 다른지(영상인지 표 파일인지) 한 줄로 기록하고, 새로 만든 `data/clean_v1`을 `data/clean_v1_regenerated`로 옮긴다.
- [ ] **Step 4: 학습 결과물 가져오기(내려받기 대신 복사)** — 원본에서 `outputs/act_clean200/checkpoints/last/pretrained_model`과 `outputs/smolvla_clean200/checkpoints/last/pretrained_model`을 같은 상대 경로로 `cp -R` 한다. Step 3에서 지문이 달랐다면 `data/clean_v1`도 원본에서 `cp -R` 한다. 심볼릭 링크는 쓰지 않는다(경로 검사를 그냥 통과해 버려 확인이 되지 않는다).
- [ ] **Step 5: 평가 2건 다시 실행** (ACT 약 3분, SmolVLA 약 8분)

```bash
uv run python -m minivla.evaluate --checkpoint outputs/act_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id repro_act_clean200
uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --num-steps 1 --n-action-steps 10 --run-id repro_smolvla_clean200_replan
uv run python -m minivla.runs check act_clean200_timed repro_act_clean200
uv run python -m minivla.runs check smolvla_clean200_replan repro_smolvla_clean200_replan
```

Expected: 두 `check` 모두 종료 코드 0. 5단계에서 같은 설정을 두 번 돌려 같은 수가 나온 적이 있으므로 `same`(84/100, 67/100)을 기대하지만 `within`도 통과다. `different`나 `not_comparable`이면 superpowers:systematic-debugging으로 원인을 찾는다(숫자를 맞추려고 설정을 바꾸지 않는다).

- [ ] **Step 6: `docs/reproduce.md` 작성(한국어, 원본 저장소에)** — 내용: 무엇을 확인했는지, 실행한 명령, 각 단계 소요 시간, 지문 비교 결과, 두 `check`의 출력 그대로, 필요한 학습 결과물 목록과 크기, "학습 결과물은 공개하지 않았으므로 내려받기 대신 같은 컴퓨터에서 복사했다"는 한계, 전체 재학습은 하지 않았다는 점. `repro_*` 기록은 복제본에만 두고 원본 `runs/`에는 넣지 않는다.
- [ ] **Step 7: 커밋** — `git add docs/reproduce.md README.md && git commit -m "reproduction check from a fresh clone"`. 복제 폴더 `$R`은 지우지 않고 남겨 둔다(지우는 것은 사용자 결정. 최종 보고에 경로와 크기를 적는다).

---

### Task 3: 최종 보고서와 숫자 대조 테스트

**Files:**
- Create: `docs/REPORT.md`, `tests/test_report.py`
- Modify: `src/minivla/runs.py`, `tests/test_runs.py`

**Interfaces:**
- Produces: `runs.unrecorded_claims(text: str, runs_dir: Path = RUNS_DIR) -> list[str]` — 글을 줄 단위로 읽어 `k/100` 꼴의 성공 수와, 같은 줄에 있는 `a% – b%`(구분 기호 `–`, `-`, `~` 허용, 앞 숫자의 `%`는 없어도 됨) 꼴의 구간을 찾는다. 줄에 구간이 있으면 "성공 수 k이고 반올림(소수 첫째 자리)한 구간이 a, b인 기록"이 있어야 하고, 구간이 없으면 "n=100이고 성공 수가 k인 기록"이 있어야 한다. 맞는 기록이 없는 주장을 `"<줄 번호>: <k/100 ...>"` 문자열로 돌려준다. 빈 목록이면 모두 기록과 일치.
- Task 4가 같은 함수를 영상 자막 검사에 쓴다.

- [ ] **Step 1: 실패하는 테스트 작성 (`tests/test_runs.py`)**

```python
def test_unrecorded_claims_accepts_counts_and_intervals_that_match_a_record(tmp_path): ...
    # 기록 67/100. "| 1 | 10 | 67/100 | 57.3% – 75.4% |" 와 "67/100까지 오릅니다" → []
def test_unrecorded_claims_reports_a_count_no_record_has(tmp_path): ...
    # "76/100" → 한 건, 줄 번호 포함
def test_unrecorded_claims_reports_an_interval_that_belongs_to_another_count(tmp_path): ...
    # 기록 67/100, 51/100. "| 67/100 | 41.3% – 60.6% |" → 한 건
def test_unrecorded_claims_ignores_fractions_that_are_not_out_of_100(tmp_path): ...
    # "30/30", "0/70" → []
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_runs.py -q -k unrecorded` / Expected: FAIL (함수 없음)
- [ ] **Step 3: `unrecorded_claims` 구현** → 같은 명령으로 PASS 확인
- [ ] **Step 4: 보고서 테스트 작성 (`tests/test_report.py`)**

```python
REPO = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("name", ["docs/REPORT.md", "README.md"])
def test_every_success_rate_in_the_document_is_a_recorded_result(name):
    assert unrecorded_claims((REPO / name).read_text(), REPO / "runs") == []

def test_report_shows_every_final_result():
    text = (REPO / "docs/REPORT.md").read_text()
    for count in ["84/100", "10/100", "88/100", "68/100", "44/100", "37/100", "51/100", "41/100", "67/100"]:
        assert count in text
```

- [ ] **Step 5: 실패 확인** — Run: `uv run pytest tests/test_report.py -q` / Expected: `docs/REPORT.md` 두 건 FAIL(파일 없음), `README.md` 건은 PASS. README 건이 실패하면 README의 그 숫자가 기록과 다른 것이므로 원인을 확인해 README를 고친다.
- [ ] **Step 6: `docs/REPORT.md` 작성 (한국어, 읽는 데 10분 이내, 대략 250줄 이하)** — 숫자는 `uv run python -m minivla.runs table`과 `speed`의 출력에서 옮긴다. 구성:
  1. **한눈에 보기** — 무엇을 했는지 세 문장, 핵심 결과표 하나(정제 효과 3줄 + 모델 비교 + 경량화 3줄), 영상 위치, 비용 0원·MacBook 한 대.
  2. **전체 흐름** — 생성 → 품질 점검 → 학습 → 평가 → 경량화를 글 도식으로. 직접 만든 부분(전문가 스크립트, 불량 주입, 품질 점검, 실험 기록, 평가 도구)과 가져다 쓴 부분(MuJoCo, SO-101 모델, LeRobot의 ACT·SmolVLA)을 구분한 표.
  3. **실험 1: 데이터 정제 효과** — 표, 해석, 한계(심은 불량이 실제보다 뚜렷함, 기준값을 맞춘 세트와 걸러낸 세트가 같음).
  4. **실험 2: 데이터 양과 모델 비교** — 표, "차이 없음" 판정, 학습량이 권장의 약 19%라는 조건.
  5. **실험 3: 경량화** — 표, 속도 1.9배, 계산량 2.6배, 기준을 섞지 않은 비교 문장(05-lightweight.md의 표현을 따른다), 44/100과 51/100이 같은 모델이라는 설명.
  6. **평가 방법** — 100회, 10스텝 유지, Wilson 95% 구간, 평가 위치와 선택용 위치 분리, 겹치면 "차이 없음".
  7. **재현** — `docs/reproduce.md` 요약 세 줄과 링크.
  8. **한계와 다음에 할 일** — 시뮬레이션 전용, 작업 하나, 학습 씨앗 하나, 추론 지연 미반영, 모델 크기 미감소, 학습량 부족. 다음: 실물 SO-101, 지시문에 따라 행동이 달라지는 작업, 더 긴 학습.
  9. **계획과 달라진 점** — 클라우드 대신 Mac에서 학습(비용 0원 결정), 반정밀도 제외, 학습 결과물 미공개.
  10. **문서 길잡이** — 단계별 문서와 결정 기록 링크.
- [ ] **Step 7: 통과 확인** — Run: `uv run pytest -q` / Expected: 모두 통과
- [ ] **Step 8: 지킴이 확인(Review Focus 3)** — `docs/REPORT.md`의 `67/100` 하나를 `76/100`으로 바꾸고 `uv run pytest tests/test_report.py -q`가 FAIL하는지 본다. 그다음 그 숫자를 `67/100`으로 되돌리고(아직 커밋 전이라 `git checkout`으로는 되돌릴 수 없다) 다시 PASS를 확인한다.
- [ ] **Step 9: 커밋** — `git add docs/REPORT.md tests/test_report.py src/minivla/runs.py tests/test_runs.py && git commit -m "final report, checked against the run records"`

---

### Task 4: 시연 영상

**Files:**
- Create: `src/minivla/video.py`, `configs/demo_video.yaml`, `tests/test_video.py`
- 출력(커밋하지 않음): `outputs/demo/mini-vla-loop.mp4`

**Interfaces:**
- Consumes: `runs.unrecorded_claims` (Task 3), `dataset_io.open_dataset`, `episode_bounds`, `load_episode`.
- Produces (`minivla.video`):
  - 상수 `WIDTH = 1280`, `HEIGHT = 720`, `FPS = 30`, `DEFAULT_FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"`
  - `card(lines: list[str], seconds: float, font: str = DEFAULT_FONT) -> list[np.ndarray]` — 어두운 바탕에 가운데 정렬 글. 첫 줄은 크게.
  - `panel(sources: list[list[np.ndarray]], labels: list[str], caption: str, seconds: float, font: str = DEFAULT_FONT) -> list[np.ndarray]` — 1~4개 클립을 나란히(4개는 2×2) 놓고 각 클립 아래 라벨, 화면 아래 자막. 클립은 끝나면 마지막 장면에서 1초 멈췄다가 처음부터 다시 돈다. 길이가 다른 클립은 가장 긴 쪽에 맞추고 짧은 쪽은 마지막 장면에 멈춘다. 확대는 정수 배 최근접(320×240 → 640×480 등).
  - `read_clip(path: Path) -> list[np.ndarray]`, `read_image(path: Path) -> list[np.ndarray]`(한 장짜리 목록), `episode_clip(data_root: Path, episode: int) -> list[np.ndarray]`
  - `load_storyboard(path: Path) -> list[dict]` — YAML을 읽고, 장면이 가리키는 모든 파일·데이터 폴더·글꼴이 있는지 확인한다. 없는 것이 있으면 그 경로를 모두 담은 `FileNotFoundError`.
  - `storyboard_seconds(storyboard: list[dict]) -> float`
  - `build(storyboard: list[dict], out: Path, font: str = DEFAULT_FONT) -> float` — 영상을 쓰고 길이(초)를 돌려준다. `out`이 이미 있으면 `FileExistsError`.
  - CLI: `python -m minivla.video --storyboard configs/demo_video.yaml --out outputs/demo/mini-vla-loop.mp4 [--font PATH]`. 길이가 120~180초를 벗어나면 `parser.error`.
- 프레임은 모두 `uint8`, 모양 `(720, 1280, 3)`. 소리는 넣지 않는다.

**스토리보드 (`configs/demo_video.yaml`)** — 장면 종류는 `card` | `clips` | `episodes` | `image`. 자막의 성공률은 아래 그대로 쓴다(모두 `runs/` 기록에 있는 값). `{}`로 표시한 두 값은 실행할 때 문서에서 옮긴다.

| # | 종류 | 초 | 재료 | 자막 / 글 |
|---|---|---|---|---|
| 1 | card | 7 | — | 작은 VLA 한 바퀴 돌리기 / 시뮬레이션에서 데이터 생성 → 품질 점검 → 학습 → 평가 → 경량화 / MacBook M1 Pro 한 대, 비용 0원 |
| 2 | episodes | 14 | `data/clean_v1` 에피소드 0, 1, 2 | 작업: SO-101 팔이 빨간 원통을 집어 올린다. 규칙 기반 전문가가 원통 위치를 바꿔 가며 시연 200개를 만든다. |
| 3 | episodes | 16 | `data/raw_v1`에서 불량 종류별 1개씩 4개(2×2). 에피소드 번호는 `labels.jsonl`에서 종류별 첫 번째를 골라 YAML에 숫자로 적는다. 라벨은 불량 종류의 한국어 이름. | 일부러 불량 시연을 30% 섞는다. |
| 4 | image | 14 | `docs/stages/img/quality-review.jpg` | 품질 점검: 저장된 영상과 관절 값만 보고 검사한다. 따로 둔 세트에서 불량 30/30 검출, 잘못 버린 정상 시연 0/70. |
| 5 | clips | 20 | `act_raw` 대 `act_cleaned`, 에피소드 000 (파일 이름의 success/fail은 실제 파일을 보고 적는다) | 같은 모델(ACT), 데이터만 다르다. 불량 섞인 데이터 10/100 → 걸러낸 데이터 88/100. |
| 6 | clips | 20 | `act_clean200` 대 `smolvla_clean200_seeded`, 에피소드 001 | 깨끗한 시연 200개: ACT 84/100, SmolVLA 51/100. SmolVLA 학습량은 권장의 약 19%(노트북 하룻밤). |
| 7 | clips | 22 | `smolvla_clean200_seeded` / `_light` / `_replan`, 에피소드 002. 라벨: "잡음 제거 10회 · 50스텝", "1회 · 50스텝", "1회 · 10스텝" | 다시 학습하지 않고 추론 설정만 바꿨다. 잡음 제거 1회: 묶음당 359ms → 192ms. 10스텝마다 다시 예측: 67/100 (51/100과는 구간이 겹쳐 차이 없음). |
| 8 | card | 14 | — | 결과 요약 / 정제: 10/100 → 88/100 / 모델: ACT 84/100, SmolVLA 51/100 / 경량화: 1.9배 빠른 추론, 자주 다시 보면 67/100 / 모든 수치: 평가 100회, 95% 구간 |
| 9 | card | 12 | — | 한계 / 시뮬레이션 전용, 작업 하나 / 추론 지연은 성공률에 반영되지 않음 / 학습 씨앗 하나 |
| 10 | card | 6 | — | 보고서: docs/REPORT.md / 재현 방법: README.md |

합계 145초.

- [ ] **Step 1: 실패하는 테스트 작성 (`tests/test_video.py`)** — 작은 가짜 프레임(예: 24×32)을 직접 만들어 쓴다. 글꼴이 없는 환경에서는 `pytest.mark.skipif(not Path(DEFAULT_FONT).exists(), ...)`로 글자 그리는 테스트만 건너뛴다.

```python
def test_card_has_the_right_size_and_length(): ...
    # card(["제목", "줄"], 2.0) → 60장, 모두 (720, 1280, 3) uint8, 글자가 그려져 프레임이 단색이 아님
def test_panel_shorter_clip_holds_its_last_frame(): ...
    # 흰색 10장 클립 + 빨간색으로 끝나는 30장 클립. 20번째 프레임에서 왼쪽 칸 가운데 픽셀이 여전히 흰색
def test_panel_caption_changes_the_caption_band(): ...
    # caption "" 과 "자막" 의 첫 프레임 아래쪽 띠가 다름
def test_panel_fills_the_requested_seconds_by_looping(): ...
    # 10장 클립, seconds=3.0 → 90장
def test_load_storyboard_names_every_missing_source(tmp_path): ...
    # 없는 파일 둘을 가리키는 YAML → FileNotFoundError 메시지에 두 경로 모두
def test_build_refuses_to_overwrite(tmp_path): ...
def test_build_writes_a_video_of_the_planned_length(tmp_path): ...
    # card 1초 + 가짜 mp4로 만든 clips 1초 → 파일이 생기고 imageio로 다시 읽으면 60장(±1)
def test_demo_storyboard_claims_are_recorded_and_length_is_in_range(): ...
    # configs/demo_video.yaml의 모든 자막·글을 이어 붙여 unrecorded_claims(...) == []
    # 120 <= storyboard_seconds(...) <= 180. (파일 존재 검사는 하지 않는다: outputs/는 저장소에 없다)
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_video.py -q` / Expected: FAIL (`minivla.video` 없음)
- [ ] **Step 3: `src/minivla/video.py` 구현, `configs/demo_video.yaml` 작성** — 프레임을 한꺼번에 메모리에 쌓지 말고 장면 단위로 써 내려간다(145초 × 30장 × 2.7MB는 메모리 16GB를 넘는다. `card`/`panel`은 목록을 돌려주되 `build`가 장면마다 바로 기록한다).
- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -q` / Expected: 모두 통과
- [ ] **Step 5: 영상 만들기** — Run: `uv run python -m minivla.video --storyboard configs/demo_video.yaml --out outputs/demo/mini-vla-loop.mp4` / Expected: 길이 145초 안팎 출력. `ffprobe`로 1280×720, 30fps, 120~180초 확인.
- [ ] **Step 6: 눈으로 확인** — 각 장면 가운데쯤의 프레임을 한 장씩(10장) PNG로 뽑아 직접 본다. 확인할 것: 한글이 깨지지 않음, 자막이 화면 밖으로 넘치지 않음, 클립과 라벨이 맞음, 3번 장면의 불량이 실제로 그 종류로 보임. 문제가 있으면 YAML이나 코드를 고치고 영상을 지운 뒤 다시 만든다.
- [ ] **Step 7: 커밋** — `git add src/minivla/video.py configs/demo_video.yaml tests/test_video.py && git commit -m "demo video builder and storyboard"` (영상 파일은 `outputs/` 아래라 커밋되지 않는다)

---

### Task 5: 저장소 정리

**Files:**
- Create: `LICENSE`, `docs/decisions/stage6.md`
- Modify: `README.md`

- [ ] **Step 1: README 다시 짜기** — 순서: 한 문단 소개 → 핵심 결과표 하나(보고서의 "한눈에 보기"와 같은 표) → "보고서: `docs/REPORT.md`" 와 "시연 영상: `uv run python -m minivla.video ...`로 만든다(145초, 저장소에는 넣지 않음)" → 직접 만든 부분 목록 → 기존 세부 결과 절 → 단계별 문서 → 재현(기존 내용 + `runs check` + 영상 명령 + `docs/reproduce.md` 링크). "Result so far"는 "Results"로 바꾼다. 평가 소요 시간 표기는 `docs/decisions/stage5.md`와 같은 "5 to 8 minutes"로 맞춘다.
- [ ] **Step 2: `LICENSE`** — MIT, 저작권자 줄은 `physical-ai-lab contributors`(실명을 넣지 않는다. 사용자가 바꿀 수 있다고 최종 보고에 적는다).
- [ ] **Step 3: `docs/decisions/stage6.md`(한국어)** — 재현을 "내려받기" 대신 복사로 확인한 이유, 영상 자막을 Pillow로 그린 이유, 영상을 저장소에 넣지 않은 이유, 라이선스 선택, 공개 전에 사용자가 정해야 할 것(아래 절).
- [ ] **Step 4: 공개 전 점검(읽기만)** — 아래를 실행해 결과를 `stage6.md`에 적는다. 고치는 것은 문서 안의 줄만이고, git 이력은 건드리지 않는다.
  - `git ls-files | xargs grep -l -i -E "테파|씨메스|@gmail|doyeop" || true` → 회사 이름·이메일이 든 파일 목록(설계 문서에 회사 이름이 있다. 공개 전에 뺄지 사용자가 정한다).
  - `git log --format='%ae' | sort -u | wc -l`과 "커밋 작성자 이메일이 이력에 남아 있다"는 사실(주소 자체는 문서에 적지 않는다).
  - `git ls-files | xargs du -ch | tail -1` → 저장소 크기. 1MB 넘는 추적 파일이 있으면 나열.
- [ ] **Step 5: 전체 테스트** — Run: `uv run pytest -q` / Expected: 모두 통과(README 숫자 대조 포함)
- [ ] **Step 6: 커밋** — `git add README.md LICENSE docs/decisions/stage6.md && git commit -m "README leads with the report; license; stage 6 decisions"`

---

## 마무리 점검 (모든 Task 뒤)

- [ ] `uv run pytest -q` → 모두 통과
- [ ] `uv run python -m minivla.runs table`과 `speed` 출력의 확정 결과 10건이 이 계획 "확인한 사실"의 숫자와 같다(원본 `runs/`에 `repro_*`가 없다).
- [ ] `git status --short` → 비어 있음. `git log --oneline mini-vla-loop-stage5..HEAD` → 이 계획의 커밋만 있음.
- [ ] `ffprobe outputs/demo/mini-vla-loop.mp4` → 1280×720, 120~180초.
- [ ] 메모리 파일 `physical-ai-lab.md`를 "6단계 완료, 공개 여부는 사용자 결정 대기"로 고친다.

## 공개 여부 (사용자 결정 — 이 계획은 실행하지 않는다)

설계 문서의 6단계 기준은 "공개된 학습 결과물을 내려받아 다시 평가"다. 지금까지의 결정은 "어디에도 올리지 않는다"이므로, 이 계획은 같은 컴퓨터에서 복사하는 것으로 대신하고 그 차이를 문서에 밝힌다. 6단계가 끝난 뒤 사용자가 정할 것:

1. GitHub에 저장소를 공개할지. 공개한다면 설계 문서의 회사 이름을 뺄지, 커밋 작성자 이메일을 그대로 둘지.
2. 학습 결과물(ACT 197MB, SmolVLA 868MB)과 데이터(352MB)를 Hugging Face 같은 곳에 올릴지. 올리면 README의 재현 절차에 내려받기 명령을 넣는다.
3. 시연 영상을 어디에 둘지(이력서에 링크할 곳).

계정 생성·로그인·업로드는 사용자가 직접 하거나, 사용자가 명시적으로 허락한 뒤에만 진행한다.

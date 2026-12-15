# 작은 VLA 한 바퀴 (0~3단계) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 시뮬레이터에서 시연 데이터를 만들고, 품질 점검 도구로 걸러내고, 기준선 모델(ACT)을 학습해 "정제 효과" 성공률 표까지 낸다.

**Architecture:** `minivla` 파이썬 패키지 하나. 환경 래퍼 → 규칙 기반 전문가 → 시연 생성(불량 주입) → LeRobot 데이터셋 → 품질 검사(저장된 데이터만 봄) → ACT 학습(LeRobot CLI) → 평가 → 실행 기록에서 표 자동 생성. 정답 라벨은 데이터셋 밖의 별도 파일에 두어 검사 도구가 볼 수 없게 한다.

**Tech Stack:** Python(uv), MuJoCo, Gymnasium, LeRobot, PyTorch(MPS), FastAPI + 정적 HTML/JS, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-mini-vla-loop-design.md`

**범위:** 설계 문서의 0~3단계만 다룬다. 4~6단계(VLA 미세조정, 경량화, 보고서)는 0단계에서 고른 환경과 3단계 수치가 나와야 정확히 쓸 수 있으므로 이 계획이 끝난 뒤 별도 계획으로 쓴다.

## Global Constraints

- 실행 기기: MacBook M1 Pro, 메모리 16GB. 화면 없는 렌더링은 `MUJOCO_GL=glfw`.
- 이 계획 안에서는 유료 클라우드를 쓰지 않는다. 필요해지면 멈추고 사용자에게 묻는다.
- ACT 학습 한 번은 6시간 이하. 넘을 것으로 계산되면 멈추고 사용자에게 보고한다.
- 품질 검사 코드는 저장된 영상·관절 값만 읽는다. `labels.jsonl`(정답)은 채점 함수만 읽는다.
- 평가는 조건당 100회 이상, 성공률과 95% 신뢰구간(Wilson)을 함께 기록한다.
- 전문가 스크립트, 불량 주입, 품질 검사, 실행 기록은 직접 작성한다. 환경·로봇 모델 파일은 공개된 것을 써도 된다.
- 실물 로봇·ROS 코드는 넣지 않는다.
- 저장소 루트: `/Users/admin/Documents/KREWX/physical-ai-lab/`. 데이터(`data/`)와 학습 결과물(`outputs/`)은 git에 넣지 않는다.
- 각 태스크가 끝나면 `docs/stages/`에 "무엇을 왜 했는지" 한국어 문서를 남긴다(로봇 학습이 처음인 웹 개발자가 읽는다).

## Review Focus

1. 이미 있는 출력 폴더에 생성을 다시 돌림 → 섞이지 않고 오류로 멈춘다 (Task 3).
2. 불량이 0개이거나 전부 불량인 세트를 채점 → 0으로 나누지 않고 해당 비율을 `None`으로 낸다 (Task 4).
3. 길이 0 또는 1짜리 에피소드를 검사 → 죽지 않고 "too_short" 사유로 불합격 (Task 4).
4. 성공 0회 또는 전부 성공인 평가 → 신뢰구간이 0~1 범위 안에서 정상 계산된다 (Task 6).
5. 웹에서 없는 에피소드 번호를 요청·판정 → 404 (Task 5).

## File Structure

```
pyproject.toml
.gitignore
README.md
src/minivla/
  env.py            환경 래퍼 (0단계에서 고른 환경을 감춘다)
  expert.py         규칙 기반 전문가
  episode.py        Episode 자료형
  defects.py        불량 주입
  generate.py       시연 생성 CLI + LeRobot 저장 + labels.jsonl
  dataset_io.py     LeRobot 데이터셋 읽기/쓰기
  quality/checks.py 에피소드 검사
  quality/run.py    검사 CLI, 정제 데이터셋, 채점
  quality/web.py    FastAPI 앱
  quality/static/index.html
  evaluate.py       정책 평가 + Wilson 구간
  runs.py           실행 기록 + 결과표 생성
configs/act_baseline.yaml
scripts/train_act.sh
tests/
docs/decisions/stage0.md
docs/stages/01-generate.md … 03-baseline.md
```

---

### Task 1: 환경 확인과 결정 기록 (0단계, 탐색 작업)

테스트 주도가 아닌 확인 작업이다. 산출물은 결정 문서와 고정된 의존성이다.

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `docs/decisions/stage0.md`, `scripts/stage0_smoke.py`

**Interfaces:**
- Produces: `docs/decisions/stage0.md`에 다음을 값으로 적는다 — 고른 환경 이름과 패키지, Python·LeRobot·MuJoCo 버전, 관측 구성(카메라 이름·해상도, 상태 차원), 동작 차원과 의미, 제어 주기(fps), 에피소드 최대 길이, 환경이 주는 성공 신호의 이름, ACT 초당 학습 스텝 수와 그로부터 계산한 예상 학습 시간.

- [ ] **Step 1:** `git init`, `uv init`으로 저장소를 만들고 설계 문서와 이 계획을 첫 커밋으로 넣는다. `.gitignore`에 `data/`, `outputs/`, `.venv/`.
- [ ] **Step 2:** 설계 문서 5절의 순서로 환경을 시험한다. 1순위는 한 팔(SO-100/101 계열) MuJoCo 큐브 집기. LeRobot 문서와 Hub에서 현재 유지되는 시뮬레이션 환경을 찾아 설치해 본다. 쓸 만한 패키지가 없으면 공개 SO-101 MuJoCo 모델 파일(MJCF)에 큐브와 위 카메라를 더한 자체 Gymnasium 환경을 `env.py`에 만드는 것으로 결정한다. 2순위 gym-aloha는 1순위가 모두 막혔을 때만.
- [ ] **Step 3:** `scripts/stage0_smoke.py` — 고른 환경에서 무작위 동작 100스텝을 돌려 `outputs/stage0/random.mp4`를 저장한다.
  Run: `MUJOCO_GL=glfw uv run python scripts/stage0_smoke.py` → 영상 파일이 생기고 재생된다.
- [ ] **Step 4:** LeRobot의 ACT를 공개 소형 데이터셋 하나로 MPS에서 200스텝만 학습해 초당 스텝 수를 잰다. 예상 학습 시간 = 목표 스텝 수 ÷ 초당 스텝. 목표 스텝 수는 LeRobot 문서의 ACT 권장값을 따르되 6시간 안에 들어오게 정한다.
- [ ] **Step 5:** `docs/decisions/stage0.md`를 쓰고 `uv lock`으로 버전을 고정한다. 6시간 상한을 못 맞추거나 어떤 환경도 Mac에서 돌지 않으면 여기서 멈추고 사용자에게 보고한다.
- [ ] **Step 6:** Commit — `stage 0: environment decisions and pinned deps`

### Task 2: 환경 래퍼와 전문가

**Files:**
- Create: `src/minivla/env.py`, `src/minivla/expert.py`
- Test: `tests/test_env.py`, `tests/test_expert.py`

**Interfaces:**
- Consumes: Task 1의 결정값.
- Produces:
  - `make_env(seed: int, cube_range: float = 1.0) -> gymnasium.Env` — `reset()`/`step()`의 관측은 `{"image": uint8[H,W,3], "state": float32[S]}`, 동작은 `float32[A]`, `info["is_success"]: bool`. `cube_range`는 큐브 초기 위치 무작위 범위의 배율(3단계에서 작업을 쉽게 할 때 줄인다). `env.unwrapped.cube_pos() -> float32[3]`는 전문가만 쓴다.
  - `ScriptedExpert(env, target_offset: np.ndarray | None = None)` — `reset() -> None`, `act(obs: dict) -> float32[A]`. 접근 → 내려가기 → 집기 → 들어 올리기(또는 목표 지점에 놓기) 경로점을 따라간다. `target_offset`이 있으면 집는 위치를 그만큼 어긋나게 해 실패 시연을 만든다.
  - `rollout(env, expert, max_steps: int) -> tuple[list[dict], list[np.ndarray], bool]` — 관측 목록, 동작 목록, 성공 여부.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_same_seed_same_first_obs():
    a = make_env(seed=7).reset()[0]; b = make_env(seed=7).reset()[0]
    assert np.array_equal(a["image"], b["image"]) and np.allclose(a["state"], b["state"])

def test_obs_shapes_and_dtypes():
    obs, _ = make_env(seed=0).reset()
    assert obs["image"].dtype == np.uint8 and obs["image"].ndim == 3
    assert obs["state"].dtype == np.float32

def test_expert_success_rate_at_least_90_percent():
    wins = sum(rollout(make_env(seed=s), ScriptedExpert(make_env(seed=s)), MAX_STEPS)[2] for s in range(20))
    # 실제 구현에서는 같은 env 인스턴스를 expert와 rollout에 넘긴다
    assert wins >= 18

def test_offset_expert_fails():
    env = make_env(seed=0)
    assert rollout(env, ScriptedExpert(env, target_offset=np.array([0.08, 0.0, 0.0])), MAX_STEPS)[2] is False
```

- [ ] **Step 2:** `MUJOCO_GL=glfw uv run pytest tests/test_env.py tests/test_expert.py -v` → import 오류로 FAIL.
- [ ] **Step 3:** `env.py` 구현 (Task 1에서 정한 환경을 감싸거나 자체 환경 작성).
- [ ] **Step 4:** `expert.py` 구현. 관절 제어 환경이면 MuJoCo의 야코비안 기반 역기구학으로 손끝 목표를 관절 목표로 바꾼다.
- [ ] **Step 5:** 같은 pytest 명령 → 4개 PASS.
- [ ] **Step 6:** Commit — `env wrapper and scripted expert`

### Task 3: 시연 생성기와 불량 주입

**Files:**
- Create: `src/minivla/episode.py`, `src/minivla/defects.py`, `src/minivla/dataset_io.py`, `src/minivla/generate.py`, `docs/stages/01-generate.md`
- Test: `tests/test_defects.py`, `tests/test_generate.py`

**Interfaces:**
- Consumes: `make_env`, `ScriptedExpert`, `rollout`.
- Produces:
  - `@dataclass Episode: images: uint8[T,H,W,3]; states: float32[T,S]; actions: float32[T,A]; seed: int`
  - `DEFECT_KINDS = ("fail", "pause", "corrupt_frame", "jitter")`
  - `apply_defect(ep: Episode, kind: str, rng: np.random.Generator) -> Episode` — `pause`: 무작위 지점에 같은 프레임·상태·동작을 30~80스텝 반복 삽입. `corrupt_frame`: 프레임의 5~15%를 검은 화면 또는 잡음으로 교체. `jitter`: 동작에 표준편차가 동작 범위의 5%인 잡음을 더함. `fail`은 여기서 처리하지 않고 생성 시 `target_offset` 전문가로 만든다(`kind="fail"`을 넘기면 `ValueError`).
  - `write_dataset(episodes: list[Episode], root: Path, fps: int, task: str) -> None`, `read_episodes(root: Path) -> Iterator[tuple[int, Episode]]` — LeRobot 데이터셋 형식. 특징 이름은 `observation.images.top`, `observation.state`, `action`.
  - CLI: `python -m minivla.generate --out data/raw_v1 --n 200 --defect-ratio 0.3 --seed 0`. `root/labels.jsonl`에 줄마다 `{"episode_index": int, "success": bool, "defect": str | null}`. 불량은 네 종류에 고르게 나눈다. `--defect-ratio 0`이면 성공한 시연만 n개가 될 때까지 생성한다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_pause_lengthens_episode_by_30_to_80(): ...   # len(out.actions) - len(ep.actions) in [30, 80]
def test_corrupt_frame_changes_5_to_15_percent_of_frames(): ...
def test_jitter_keeps_length_and_changes_actions(): ...
def test_fail_kind_raises_value_error(): ...
def test_generate_writes_n_episodes_and_labels(tmp_path):      # --n 8 --defect-ratio 0.5
    # labels.jsonl 8줄, defect가 null이 아닌 줄 4개, read_episodes가 8개를 돌려줌
def test_generate_same_seed_same_labels(tmp_path): ...
def test_roundtrip_preserves_arrays(tmp_path): ...            # write_dataset → read_episodes, actions allclose
def test_generate_refuses_existing_output_dir(tmp_path):      # Review Focus 1
    # 같은 --out으로 두 번째 실행 시 SystemExit, 기존 파일은 그대로
```

- [ ] **Step 2:** `uv run pytest tests/test_defects.py tests/test_generate.py -v` → FAIL.
- [ ] **Step 3:** `episode.py`, `defects.py` 구현.
- [ ] **Step 4:** `dataset_io.py` 구현 — Task 1에서 고정한 LeRobot 버전의 데이터셋 API를 쓴다.
- [ ] **Step 5:** `generate.py` 구현.
- [ ] **Step 6:** 같은 pytest 명령 → 모두 PASS.
- [ ] **Step 7:** 실제 데이터 생성.
  Run: `python -m minivla.generate --out data/clean_v1 --n 200 --defect-ratio 0 --seed 0`, `--out data/raw_v1 --n 200 --defect-ratio 0.3 --seed 1`, 채점용 별도 세트 `--out data/holdout_v1 --n 100 --defect-ratio 0.3 --seed 2`.
  Expected: 세 폴더가 생기고, LeRobot의 데이터셋 시각화 도구로 에피소드 하나가 재생된다.
- [ ] **Step 8:** `docs/stages/01-generate.md` 작성 후 Commit — `demo generator with defect injection`

### Task 4: 품질 검사와 채점

**Files:**
- Create: `src/minivla/quality/checks.py`, `src/minivla/quality/run.py`
- Test: `tests/test_checks.py`, `tests/test_quality_run.py`

**Interfaces:**
- Consumes: `Episode`, `read_episodes`, `write_dataset`.
- Produces:
  - `@dataclass QualityReport: episode_index: int; passed: bool; reasons: list[str]; metrics: dict[str, float]`
  - `check_episode(index: int, ep: Episode, th: Thresholds) -> QualityReport` — 사유 문자열은 `"too_short"`, `"length_outlier"`, `"pause"`, `"jitter"`, `"corrupt_frame"`, `"task_failed"`. 측정값 키: `length`, `max_still_steps`(상태 변화가 거의 없는 최장 연속 구간), `action_roughness`(동작 2차 차분의 평균 절댓값), `bad_frame_ratio`(거의 단색이거나 앞뒤 프레임과 급격히 다른 프레임 비율), `final_success_score`(마지막 프레임들에서 큐브 색 영역의 위치로 추정한 성공 점수).
  - `@dataclass Thresholds` — 위 측정값마다 기준값 하나. 기본값은 `data/raw_v1`으로 맞추고 `configs/quality.yaml`에 저장한다.
  - CLI: `python -m minivla.quality.run --data data/raw_v1 --out data/cleaned_v1` → `data/raw_v1/quality.jsonl`(에피소드당 한 줄)과 통과분만 담은 LeRobot 데이터셋. `data/raw_v1/overrides.json`이 있으면 사람 판정이 우선한다.
  - `score_checker(reports: list[QualityReport], labels_path: Path) -> dict` — `{"recall": float | None, "false_positive_rate": float | None, "per_defect_recall": dict[str, float]}`. recall = 잡아낸 불량 ÷ 전체 불량, false_positive_rate = 버려진 정상 ÷ 전체 정상.
  - CLI: `python -m minivla.quality.run --data data/holdout_v1 --score` → 위 dict를 출력.

- [ ] **Step 1: 실패하는 테스트 작성** — 합성 `Episode`로 각 검사가 해당 사유를 내는지.

```python
def test_clean_episode_passes(): ...                   # reasons == []
def test_pause_detected(): ...                         # "pause" in reasons
def test_jitter_detected(): ...
def test_corrupt_frame_detected(): ...
def test_length_one_episode_fails_too_short(): ...     # Review Focus 3, 예외 없음
def test_length_zero_episode_fails_too_short(): ...    # Review Focus 3
def test_score_no_defects_gives_none_recall(): ...     # Review Focus 2
def test_score_all_defects_gives_none_fpr(): ...       # Review Focus 2
def test_checks_module_never_reads_labels():           # checks.py 소스에 "labels" 문자열이 없다
def test_override_flips_decision(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_checks.py tests/test_quality_run.py -v` → FAIL.
- [ ] **Step 3:** `checks.py` 구현.
- [ ] **Step 4:** `run.py` 구현.
- [ ] **Step 5:** 같은 pytest 명령 → 모두 PASS.
- [ ] **Step 6:** `data/raw_v1`으로 기준값을 맞춘 뒤 별도 세트로 채점.
  Run: `python -m minivla.quality.run --data data/holdout_v1 --score`
  Expected: `recall >= 0.90`, `false_positive_rate <= 0.10`. 못 미치면 기준값이나 검사 방법을 고친다(채점 세트로 기준값을 맞추지 않는다). 불량 종류별 recall을 문서에 적는다.
- [ ] **Step 7:** `python -m minivla.quality.run --data data/raw_v1 --out data/cleaned_v1` 실행 후 Commit — `quality checks and checker scoring`

### Task 5: 품질 점검 웹 화면

**Files:**
- Create: `src/minivla/quality/web.py`, `src/minivla/quality/static/index.html`, `docs/stages/02-quality.md`
- Test: `tests/test_web.py`

**Interfaces:**
- Consumes: `quality.jsonl`, `overrides.json`, `read_episodes`.
- Produces: `create_app(data_root: Path) -> FastAPI`. 실행: `python -m minivla.quality.web --data data/raw_v1` → `http://127.0.0.1:8000`.
  - `GET /api/episodes` → `[{"episode_index", "passed", "reasons", "overridden": bool}]`
  - `GET /api/episodes/{i}` → 위 항목 + `metrics` + `series: {"state": number[][], "action": number[][]}`
  - `GET /api/episodes/{i}/video` → mp4
  - `POST /api/episodes/{i}/override` 본문 `{"passed": bool | null}` (`null`이면 사람 판정 취소) → `overrides.json` 갱신

- [ ] **Step 1: 실패하는 테스트 작성** (FastAPI `TestClient`, Task 3의 생성기로 만든 8개짜리 임시 데이터)

```python
def test_list_returns_all_episodes(): ...          # 길이 8
def test_detail_has_metrics_and_series(): ...
def test_video_returns_mp4(): ...                  # content-type video/mp4
def test_override_persists_and_shows_in_list(): ...
def test_unknown_episode_returns_404(): ...        # Review Focus 5, GET /api/episodes/999
def test_override_unknown_episode_returns_404(): ...  # Review Focus 5
```

- [ ] **Step 2:** `uv run pytest tests/test_web.py -v` → FAIL.
- [ ] **Step 3:** `web.py` 구현. 서버는 `127.0.0.1`에만 연다.
- [ ] **Step 4:** `index.html` 구현 — 한 화면에 왼쪽 에피소드 목록(통과/제외 표시, 사유별 필터), 오른쪽 영상과 그 아래 상태·동작 그래프(영상 재생 위치와 연동되는 세로선), 측정값 표, 통과/제외 뒤집기 버튼. 외부 CDN 없이 순수 JS와 canvas.
- [ ] **Step 5:** 같은 pytest 명령 → PASS.
- [ ] **Step 6:** 브라우저에서 `data/raw_v1`을 열어 필터, 재생, 그래프 연동, 판정 뒤집기를 직접 확인하고 화면 캡처를 `docs/stages/02-quality.md`에 넣는다.
- [ ] **Step 7:** Commit — `quality review web app`

### Task 6: 평가와 실행 기록

**Files:**
- Create: `src/minivla/evaluate.py`, `src/minivla/runs.py`
- Test: `tests/test_evaluate.py`, `tests/test_runs.py`

**Interfaces:**
- Consumes: `make_env`.
- Produces:
  - `wilson_interval(k: int, n: int) -> tuple[float, float]` (95%, z=1.96). `n == 0`이면 `ValueError`.
  - `@dataclass EvalResult: successes: int; n: int; rate: float; ci_low: float; ci_high: float`
  - `evaluate(policy_fn: Callable[[dict], np.ndarray], n_episodes: int, seed: int, max_steps: int, cube_range: float = 1.0, video_dir: Path | None = None) -> EvalResult` — 평가 씨앗은 `seed + i`. 학습 데이터 생성에 쓴 씨앗 범위와 겹치지 않게 `seed`는 100000 이상을 쓴다.
  - `load_act_policy(checkpoint: Path) -> Callable[[dict], np.ndarray]` — LeRobot 정책을 감싼다.
  - CLI: `python -m minivla.evaluate --checkpoint <path> --n 100 --seed 100000 --run-id <id>`
  - `record_run(run_id: str, kind: str, config: dict, dataset_root: Path, result: dict) -> Path` → `runs/<run_id>/run.json`에 `config`, `dataset_fingerprint`(데이터셋 파일 해시), `git_commit`, `result`, `created_at`. 같은 `run_id`가 있으면 `FileExistsError`.
  - `python -m minivla.runs table` → `runs/` 전체에서 마크다운 표(`run_id | 데이터 | 에피소드 수 | 성공률 | 95% 구간`)를 출력.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_wilson_50_of_100():
    lo, hi = wilson_interval(50, 100); assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
def test_wilson_zero_successes():                      # Review Focus 4
    lo, hi = wilson_interval(0, 20); assert lo == 0.0 and abs(hi - 0.1611) < 1e-3
def test_wilson_all_successes():                       # Review Focus 4
    lo, hi = wilson_interval(20, 20); assert hi == 1.0 and abs(lo - 0.8389) < 1e-3
def test_wilson_n_zero_raises(): ...
def test_evaluate_with_expert_policy_is_deterministic(): ...   # 같은 seed 두 번 → 같은 successes
def test_record_run_writes_fingerprint_and_commit(tmp_path): ...
def test_record_run_refuses_duplicate_id(tmp_path): ...
def test_table_lists_recorded_runs(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_evaluate.py tests/test_runs.py -v` → FAIL.
- [ ] **Step 3:** `evaluate.py` 구현.
- [ ] **Step 4:** `runs.py` 구현.
- [ ] **Step 5:** 같은 pytest 명령 → PASS.
- [ ] **Step 6:** Commit — `evaluation harness and run records`

### Task 7: 기준선 학습과 정제 효과 표 (3단계)

**Files:**
- Create: `configs/act_baseline.yaml`, `scripts/train_act.sh`, `docs/stages/03-baseline.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `data/clean_v1`, `data/raw_v1`, `data/cleaned_v1`, 평가 CLI, `runs table`.
- Produces: `scripts/train_act.sh <dataset_root> <run_id>` — LeRobot 학습 CLI로 ACT를 MPS에서 학습하고 결과를 `outputs/<run_id>/`에 둔다. 스텝 수·배치 크기는 Task 1에서 정한 값을 `configs/act_baseline.yaml`에 적는다.

- [ ] **Step 1:** `train_act.sh`와 설정 파일 작성. 100스텝짜리 시험 실행으로 체크포인트가 저장되고 `load_act_policy`로 불러와지는지 확인.
- [ ] **Step 2:** 기준점 학습 — `scripts/train_act.sh data/clean_v1 act_clean200` (백그라운드 실행, 6시간 이하).
- [ ] **Step 3:** `python -m minivla.evaluate --checkpoint outputs/act_clean200/... --n 100 --seed 100000 --run-id act_clean200`
  Expected: 성공률 60% 이상. 못 미치면 `cube_range`를 0.5로 줄여 Task 3 Step 7의 데이터 생성부터 다시 하고, 그래도 안 되면 멈추고 사용자에게 클라우드 학습 여부를 묻는다.
- [ ] **Step 4:** 정제 효과 학습 2회 — `act_raw`(data/raw_v1), `act_cleaned`(data/cleaned_v1). 각각 Step 3과 같은 명령으로 평가.
- [ ] **Step 5:** `python -m minivla.runs table` → 세 줄짜리 표. 원본 대 정제의 구간이 겹치면 "차이 없음"으로 적는다.
- [ ] **Step 6:** `docs/stages/03-baseline.md`에 표, 해석, 성공·실패 평가 영상 하나씩의 경로, 다음 단계(VLA) 권고를 쓴다. `README.md`에 지금까지의 재현 명령을 순서대로 적는다.
- [ ] **Step 7:** 전체 확인 — `uv run pytest -v` 모두 PASS. Commit — `ACT baseline and cleaning-effect results`

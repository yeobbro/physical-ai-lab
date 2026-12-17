# 작은 VLA 한 바퀴 — 5단계(경량화) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 4단계에서 학습한 SmolVLA(`smolvla_clean200`)를 추가 학습 없이 더 가볍게 돌렸을 때 추론 속도와 성공률이 어떻게 바뀌는지 표로 보인다.

**Architecture:** 평가기에 "잡음 제거 횟수" 설정과 추론 시간 측정을 넣는다. 가벼운 설정은 평가에 쓰지 않는 위치(시드 200000번대)에서 미리 정한 규칙으로 고르고, 고른 설정만 평가 시드(100000번대) 100회로 확정 측정한다. 결과는 기록 파일에서 자동으로 만드는 속도표로 낸다.

**Tech Stack:** 기존 `minivla` 패키지, LeRobot 0.7.1 SmolVLA(`config.num_steps`, `config.n_action_steps`), PyTorch MPS, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-mini-vla-loop-design.md` (5단계: "속도·성공률 비교 표". 방법 후보: 반정밀도, 잡음 제거 단계 수 줄이기, 동작 묶음 실행 길이 조정)

## Global Constraints

- 비용 0원. 추가 학습, 클라우드, 결제 없음. 모든 실행은 Mac에서 기존 체크포인트로 한다.
- 어디에도 올리지 않는다. git push 없음.
- 확정 측정은 4단계와 같다: 시드 100000부터 100회, 10스텝 연속 들기, 윌슨 95% 구간.
- 설정은 평가 시드로 고르지 않는다. 선택은 시드 200000부터 100회로만 한다.
- 구간이 겹치면 "차이 없음"으로 적는다.
- 시간 측정이 들어가는 평가는 한 번에 하나씩만 돌린다(동시에 다른 무거운 작업 없음). `caffeinate -i`로 감싼다.
- 평가 시드로 하는 확정 측정은 아래에 정한 것만 한다(최대 4회). 결과를 보고 추가하지 않는다.
- 작업 브랜치: `mini-vla-loop-stage5` (`mini-vla-loop-stage4`에서 분기).
- 커밋 전에 테스트 결과에서 `passed`/`failed` 줄을 직접 확인한다.

## 확인된 사실 (2026-12-17, `smolvla_clean200` 최종 체크포인트, M1 Pro MPS)

- 동작 묶음(50스텝) 하나를 만드는 시간, 잡음 제거 횟수별: 10회 0.351초(기본), 5회 0.258초, 3회 0.222초, 2회 0.200초, 1회 0.181초. 프로세스의 첫 묶음만 1.1초(준비 시간).
- 즉 약 0.17초는 영상·문장을 처리하는 고정 시간이고 잡음 제거 1회는 약 0.019초다. 잡음 제거 횟수만으로는 **최대 약 1.9배**까지만 빨라진다.
- 영상·언어 부분은 이미 반정밀도(bfloat16)로 불러와진다. 모델 전체를 `float16`/`bfloat16`으로 바꾸면 `mat1 and mat2 must have the same dtype` 오류로 추론이 안 된다. 고치려면 LeRobot 내부를 수정해야 하므로 **반정밀도는 이 단계의 손잡이에서 뺀다**(문서에 시도 결과로 기록).
- 에피소드는 최대 200스텝이므로 기본 설정에서 추론은 에피소드당 4번이다.
- 4단계 문서의 "묶음 하나 약 0.7초"는 빈 카메라 2개 설정의 시험 체크포인트 값이다. 실제 체크포인트는 0.35초다.

## 미리 정한 선택 규칙 (실행 전에 고정)

- **규칙 A — 잡음 제거 횟수:** 선택 시드에서 10, 5, 3, 2, 1회를 각각 100회 평가한다(실행 길이 50 고정). 10회의 성공 수를 B라 할 때, 성공 수가 **B − 10 이상**인 것 중 **가장 작은 횟수**를 K로 고른다. 10회만 조건을 만족하면 K = 10이고 "줄이면 떨어진다"를 결과로 적는다.
- **규칙 B — 실행 길이:** 횟수 K에서 실행 길이 25, 10을 각각 100회 평가한다(50은 규칙 A의 결과를 쓴다). 셋 중 성공 수가 가장 큰 것을 N으로 고르고, 같으면 더 긴 쪽(계산이 적은 쪽)을 고른다.
- **확정 측정(평가 시드, 각 100회):**
  1. `smolvla_clean200_seeded` — 기본 설정(10회, 50). 4단계의 44/100은 난수를 고정하지 않고 잰 값이라 다시 잰다. 이 값이 5단계의 기준이다.
  2. `smolvla_clean200_light` — (K, 50). K = 10이면 생략.
  3. `smolvla_clean200_replan` — (K, N). N = 50이면 생략.
  4. `act_clean200_timed` — ACT 속도 비교용. ACT는 난수를 쓰지 않으므로 84/100이 다시 나와야 한다. 다르면 원인을 찾고 문서에 적는다.
- B − 10이라는 허용폭은 100회 평가의 흔들림(±10%p 안팎)보다 좁지 않다. 선택 단계는 후보를 추리는 용도이고, 주장은 확정 측정의 구간으로만 한다.

## Review Focus

1. ACT 체크포인트에 `--num-steps`를 줬을 때 → 평가를 돌리기 전에 알기 쉬운 오류.
2. `--num-steps`가 0 이하일 때 → 거부.
3. `--n-action-steps`가 1 미만이거나 모델의 묶음 길이보다 클 때 → 거부(지금은 검사 없이 넘어간다).
4. 영상 저장용으로 먼저 굴린 에피소드의 시간이 집계에 섞일 때 → 시간은 집계 평가분만 센다.
5. 시간 정보가 없는 옛 기록(4단계까지의 `run.json`)이 있을 때 → 속도표가 오류 없이 그 줄을 건너뛴다. 선택용 기록과 확정 기록은 표에서 구분된다.

---

### Task 1: 평가기에 잡음 제거 횟수와 시간 측정 넣기

**Files:**
- Modify: `src/minivla/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `SELECTION_SEED_FLOOR = 200_000`
  - `check_inference_settings(kind: str, chunk_size: int, n_action_steps: int | None, num_steps: int | None) -> None` — 문제가 있으면 `ValueError`.
  - `TrainedPolicy(checkpoint, task, n_action_steps=None, num_steps=None)` — 모델을 불러오기 전에(설정 파일만 읽고) `check_inference_settings`를 부른다. 속성 `inference: dict` = `{"n_action_steps": int, "num_steps": int | None, "chunk_size": int}`(실제 적용된 값. ACT는 `num_steps` None).
  - `load_policy(checkpoint, n_action_steps=None, num_steps=None)`
  - `class Timed` — `Timed(policy_fn, n_action_steps: int)`. 호출을 그대로 넘기고 `seed`/`reset`도 있으면 넘긴다. `reset` 뒤 0, n, 2n…번째 호출(새 묶음을 계산하는 호출)의 걸린 시간을 `chunk_seconds: list[float]`에 모은다. `clear()`는 목록을 비운다.
  - `timing_summary(chunk_seconds: list[float], n_action_steps: int) -> dict` = `{"chunks": int, "chunk_ms_median": float | None, "chunk_ms_p90": float | None, "ms_per_control_step": float | None}` (`ms_per_control_step` = 중앙값 ÷ n_action_steps, 빈 목록이면 숫자 자리는 None).
  - CLI: `--num-steps`. 기록의 `config`에 `"inference"`(위 dict)와 `"purpose"`(`"select"`: 시드 ≥ 200000, 아니면 `"final"`), `result`에 `"timing"`(요약 dict)이 추가된다. CLI는 `Timed(load_policy(...), policy.inference["n_action_steps"])`로 감싸서 평가하고, 영상용 사전 실행 뒤 `clear()`를 부른 다음 집계 평가를 돌린다.

- [ ] **Step 1: 실패하는 테스트**
```python
def test_inference_settings_refuse_denoise_steps_for_act():
    with pytest.raises(ValueError, match="num-steps"):
        check_inference_settings("act", 100, None, 5)

@pytest.mark.parametrize("n_action_steps,num_steps", [(0, None), (51, None), (None, 0), (None, -1)])
def test_inference_settings_refuse_out_of_range_values(n_action_steps, num_steps):
    with pytest.raises(ValueError):
        check_inference_settings("smolvla", 50, n_action_steps, num_steps)

def test_inference_settings_accept_valid_values():
    check_inference_settings("smolvla", 50, 10, 3)
    check_inference_settings("act", 100, None, None)

class _Slow:
    def __init__(self): self.calls = 0; self.seeded = []; self.resets = 0
    def seed(self, value): self.seeded.append(value)
    def reset(self, env): self.resets += 1
    def __call__(self, obs): self.calls += 1; return obs

def test_timed_records_only_the_calls_that_start_a_new_chunk():
    timed = Timed(_Slow(), n_action_steps=3)
    timed.reset(None)
    for _ in range(7): timed({})
    assert len(timed.chunk_seconds) == 3          # calls 0, 3, 6
    timed.reset(None); timed({})
    assert len(timed.chunk_seconds) == 4          # a new episode starts a new chunk

def test_timed_passes_seed_and_reset_through_and_clear_empties_the_list():
    inner = _Slow(); timed = Timed(inner, n_action_steps=2)
    timed.seed(7); timed.reset(None); timed({}); timed.clear()
    assert inner.seeded == [7] and inner.resets == 1 and timed.chunk_seconds == []

def test_timing_summary_reports_median_p90_and_cost_per_control_step():
    s = timing_summary([0.1, 0.2, 0.3, 0.4, 1.0], n_action_steps=50)
    assert s["chunks"] == 5 and s["chunk_ms_median"] == pytest.approx(300.0)
    assert s["ms_per_control_step"] == pytest.approx(6.0) and s["chunk_ms_p90"] >= 400.0

def test_timing_summary_of_nothing_has_no_numbers():
    assert timing_summary([], 50) == {"chunks": 0, "chunk_ms_median": None, "chunk_ms_p90": None, "ms_per_control_step": None}
```
- [ ] **Step 2:** `uv run pytest tests/test_evaluate.py -q` → FAIL (이름 없음).
- [ ] **Step 3:** 구현. `Timed`는 `time.perf_counter`를 쓴다(동작을 numpy로 꺼낸 뒤 끝 시각을 재므로 MPS 계산이 끝난 시간이 잡힌다). `TrainedPolicy`는 `num_steps`가 주어지면 `policy.config.num_steps`에 넣는다. CLI는 `ValueError`를 `parser.error`로 보여 준다.
- [ ] **Step 4:** `uv run pytest -q` → 전체 PASS (91 + 새 테스트).
- [ ] **Step 5: 실제 확인** — `caffeinate -i uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 3 --seed 200000 --num-steps 2 --run-id tmp_check`
  Expected: 끝까지 돌고 `runs/tmp_check/run.json`에 `inference.num_steps: 2`, `purpose: "select"`, `timing.chunk_ms_median`이 150~300 사이. 같은 명령을 ACT 체크포인트(`outputs/act_clean200/...`)에 `--num-steps 2`로 주면 평가 전에 오류. 확인 뒤 `runs/tmp_check` 삭제.
- [ ] **Step 6:** Commit — `evaluate: denoise-step setting and chunk timing`.

### Task 2: 속도표

**Files:**
- Modify: `src/minivla/runs.py`, `tests/test_runs.py`

**Interfaces:**
- Consumes: Task 1이 기록에 넣는 `config.inference`, `config.purpose`, `config.policy_type`, `result.timing`.
- Produces: `render_speed_table(runs_dir: Path = RUNS_DIR) -> str`, CLI `python -m minivla.runs speed`. 열: `run | 모델 | 용도 | 잡음 제거 | 실행 길이 | 묶음당 ms | 제어 1스텝당 ms | 성공 | 95% 구간`. 용도는 `select` → "선택용", `final` → "확정". `result.timing`이 없는 기록은 건너뛴다. ACT의 잡음 제거 칸은 "—". 확정 줄이 먼저, 그 안에서는 만든 시각 순. 해당 기록이 없으면 `(no timed runs recorded yet)`.

- [ ] **Step 1: 실패하는 테스트**
```python
def _timed_run(tmp_path, run_id, purpose, num_steps, ms):
    record_run(run_id, "eval",
        {"policy_type": "smolvla", "purpose": purpose, "seed": 0,
         "inference": {"n_action_steps": 50, "num_steps": num_steps, "chunk_size": 50}},
        make_dataset(tmp_path / "d"),
        {"successes": 40, "n": 100, "rate": 0.4, "ci_low": 0.31, "ci_high": 0.5,
         "timing": {"chunks": 400, "chunk_ms_median": ms, "chunk_ms_p90": ms, "ms_per_control_step": ms / 50}},
        runs_dir=tmp_path / "runs")

def test_speed_table_shows_settings_time_and_success(tmp_path):
    _timed_run(tmp_path, "light", "final", 2, 200.0)
    row = [l for l in render_speed_table(tmp_path / "runs").splitlines() if l.startswith("| light")][0]
    assert "smolvla" in row and "확정" in row and "| 2 |" in row and "200" in row and "4.0" in row and "40/100" in row

def test_speed_table_puts_final_rows_first_and_labels_selection_rows(tmp_path):
    _timed_run(tmp_path, "a_sel", "select", 5, 250.0)
    _timed_run(tmp_path, "b_final", "final", 10, 350.0)
    lines = render_speed_table(tmp_path / "runs").splitlines()
    assert lines[2].startswith("| b_final") and "선택용" in lines[3]

def test_speed_table_skips_records_without_timing(tmp_path):
    record_run("old", "eval", {}, make_dataset(tmp_path / "d"),
               {"successes": 1, "n": 2, "rate": 0.5, "ci_low": 0.1, "ci_high": 0.9}, runs_dir=tmp_path / "runs")
    assert render_speed_table(tmp_path / "runs") == "(no timed runs recorded yet)"
```
- [ ] **Step 2:** `uv run pytest tests/test_runs.py -q` → FAIL.
- [ ] **Step 3:** 구현 → PASS. `uv run python -m minivla.runs speed` → `(no timed runs recorded yet)`, `uv run python -m minivla.runs table` → 기존 여섯 줄 그대로.
- [ ] **Step 4:** `uv run pytest -q` 전체 PASS. Commit — `runs: speed table`.

### Task 3: 설정 고르기 (선택 시드)

**Files:**
- Create: `runs/sel_ns10/run.json`, `runs/sel_ns5/…`, `runs/sel_ns3/…`, `runs/sel_ns2/…`, `runs/sel_ns1/…`, `runs/sel_ns<K>_na25/…`, `runs/sel_ns<K>_na10/…` (평가기가 생성)
- Create: `docs/decisions/stage5.md`

공통 명령(한 번에 하나씩): `caffeinate -i uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 200000 --run-id <이름> --num-steps <횟수> [--n-action-steps <길이>]`

- [ ] **Step 1:** `sel_ns10`(`--num-steps 10`)을 돌리고 걸린 전체 시간을 잰다.
  Expected: 기록 생성, `timing.chunk_ms_median` 300~450. 전체 시간이 30분을 넘으면 남은 선택 평가를 50회로 줄이고(규칙 A의 허용폭은 B − 5) Ruling으로 남긴다.
- [ ] **Step 2:** `sel_ns5`, `sel_ns3`, `sel_ns2`, `sel_ns1`을 차례로 돌린다. 규칙 A로 K를 정한다.
- [ ] **Step 3:** `sel_ns<K>_na25`(`--num-steps K --n-action-steps 25`), `sel_ns<K>_na10`을 돌린다. 규칙 B로 N을 정한다.
- [ ] **Step 4:** `docs/decisions/stage5.md`에 선택 규칙(이 계획의 것 그대로), 일곱 줄의 성공 수와 묶음당 시간, 고른 K와 N, 반정밀도 시도 결과(위 "확인된 사실")를 적는다. `uv run python -m minivla.runs speed`의 출력을 붙인다.
- [ ] **Step 5:** Commit — `stage 5 selection runs: K=<K>, N=<N>`.

### Task 4: 확정 측정 (평가 시드)

**Files:**
- Create: `runs/smolvla_clean200_seeded/run.json`, `runs/smolvla_clean200_light/…`(K < 10일 때), `runs/smolvla_clean200_replan/…`(N < 50일 때), `runs/act_clean200_timed/…`

- [ ] **Step 1:** `smolvla_clean200_seeded` — `--seed 100000 --n 100 --num-steps 10 --videos 4`.
  Expected: 성공 수가 4단계의 구간(34.7~53.8%) 안이고, `timing.chunks`가 400 이하(영상용 4회분이 섞이지 않았다는 뜻). 벗어나면 systematic-debugging으로 원인을 찾는다(난수 고정 전후로 달라질 수 있는 폭은 몇 회 수준이다).
- [ ] **Step 2:** K < 10이면 `smolvla_clean200_light` — `--seed 100000 --n 100 --num-steps K --videos 4`.
- [ ] **Step 3:** N < 50이면 `smolvla_clean200_replan` — `--seed 100000 --n 100 --num-steps K --n-action-steps N --videos 4`.
- [ ] **Step 4:** `act_clean200_timed` — `--checkpoint outputs/act_clean200/checkpoints/last/pretrained_model --seed 100000 --n 100`.
  Expected: 84/100. 다르면 원인을 찾아 문서에 적는다.
- [ ] **Step 5:** 재현 확인 — Step 1과 같은 설정을 `--n 10 --run-id tmp_repeat`, 다시 `--run-id tmp_repeat2`로 두 번 돌린다(`--videos` 없이).
  Expected: 두 기록의 성공 수가 같다. 확인 뒤 두 기록 삭제.
- [ ] **Step 6:** Commit — `stage 5 final measurements`.

### Task 5: 결과 문서

**Files:**
- Create: `docs/stages/05-lightweight.md`
- Modify: `README.md`, `docs/stages/04-vla.md`(0.7초 문장 옆에 실제 값 0.35초와 5단계 문서 링크 한 줄)

- [ ] **Step 1:** `uv run python -m minivla.runs speed` → 확정 줄 2~4개 + 선택용 7줄.
- [ ] **Step 2:** `05-lightweight.md`(한국어, 3·4단계 문서와 같은 짜임): 무엇을 했나, 왜 필요한가(실제 로봇은 정해진 주기 안에 다음 동작이 나와야 한다), 손잡이 설명(잡음 제거 횟수, 실행 길이, 반정밀도는 왜 뺐나), 선택 규칙과 선택 결과, 확정 결과 표, 해석(구간이 겹치면 "차이 없음" = 성공률 유지, 속도는 중앙값의 배수로), 제어 주기와의 관계(30Hz면 한 스텝 33ms. 묶음당 시간이 이보다 길면 묶음을 새로 만드는 순간 팔이 기다려야 하고, 실행 길이를 줄일수록 그 순간이 잦아진다), ACT와의 속도 비교, 말해 주지 않는 것(Mac MPS에서 잰 값이고 로봇용 장비와 다름, 모델 크기·메모리는 줄지 않음, 고정 시간 0.17초는 손대지 않음, 선택 단계의 허용폭은 흔들림보다 좁지 않음, 체크포인트 하나), 영상 경로, 6단계 권고.
- [ ] **Step 3:** README에 5단계 결과 표와 재현 명령, 단계 문서 링크 추가.
- [ ] **Step 4:** `uv run pytest -q` 전체 PASS(`passed` 줄 확인). Commit — `lightweighting results`.

## 이 계획에 넣지 않은 것

- 반정밀도·정수 양자화·`torch.compile`(위 사실 참고: LeRobot 내부 수정이 필요하거나 MPS에서 지원이 불확실).
- 영상·언어 부분 줄이기(층 수, 입력 해상도): 학습 때 정해진 값이라 다시 학습해야 한다(15시간).
- `smolvla_clean50`과 중간 저장본의 경량화: 체크포인트 하나로 충분하고 평가 시드 사용 횟수만 늘어난다.
- 4단계에서 미뤄 둔 사소한 지적들(결과표의 모델 칸 등)과 6단계 보고서·영상.

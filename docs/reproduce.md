# 재현 확인 — 새 폴더에서 README만 보고 다시 돌리기

2026-12-18, MacBook M1 Pro. 저장소를 새 폴더에 복제하고 README의 명령만으로 평가를 다시 돌려, 기록된 수치와 같은지 확인했다. 두 번 했다: 공개 전에 같은 컴퓨터에서 파일을 복사해서 한 번(아래 "결과"부터), 공개 뒤에 GitHub에서 내려받아 한 번(바로 아래).

## 공개본에서 다시 확인

학습 결과물과 데이터를 릴리스 `v1.0`에 올린 뒤, 설계 문서의 6단계 기준 그대로 확인했다: 공개 저장소를 새 폴더에 복제하고, 릴리스에서 `data_clean_v1.zip`, `checkpoint_act_clean200.zip`, `checkpoint_smolvla_clean200.zip`을 내려받아(SHA-256 일치 확인) README의 "Shortest path" 명령대로 평가했다.

```
same: act_clean200_timed 84/100 vs repro_act_clean200 84/100; same data
same: smolvla_clean200_replan 67/100 vs repro_smolvla_clean200_replan 67/100; same data
```

두 건 모두 기록과 같은 횟수이고 데이터 지문도 같다. 이 확인도 같은 MacBook에서 했다.

## 결과

| 확인한 것 | 결과 |
|---|---|
| 새 폴더에서 설치와 테스트 | `uv sync` 후 테스트 모두 통과 (확인 시점의 커밋 `30e7e1c`에서 114개, 2분 46초) |
| 시연 데이터 200개 다시 생성 | 영상, 관절 값, 정답 표시가 원본과 바이트 단위로 같음 (약 10분) |
| 원본 데이터를 복사해 넣고 ACT 평가 다시 실행 | 84/100, 기록과 같음 (약 3분) |
| SmolVLA(잡음 제거 1회, 10스텝마다 다시 예측) 평가 다시 실행 | 67/100, 기록과 같음 (약 8분) |

`runs check`의 출력 그대로:

```
same: act_clean200_timed 84/100 vs repro_act_clean200 84/100; same data
same: smolvla_clean200_replan 67/100 vs repro_smolvla_clean200_replan 67/100; same data
```

`same`은 성공 횟수가 같다는 뜻이다. 횟수가 달라도 기록의 95% 구간 안이면 `within`으로 통과하고, 밖이면 `different`, 평가 설정이 다르면 `not_comparable`로 실패한다.

## 실행한 순서

```bash
git clone <이 저장소> physical-ai-lab-repro && cd physical-ai-lab-repro
uv sync
export MUJOCO_GL=glfw
uv run python scripts/stage0_smoke.py
uv run pytest
uv run python -m minivla.generate --out data/clean_v1 --n 200 --defect-ratio 0 --seed 0
# 원본과 비교한 뒤(아래 "다시 생성한 데이터에 대해") 옆으로 치우고 원본 데이터를 복사
mv data/clean_v1 data/clean_v1_regenerated
cp -R <원래 폴더>/data/clean_v1 data/clean_v1
# 학습 결과물 두 개를 같은 상대 경로에 복사 (아래 "필요한 파일")
uv run python -m minivla.evaluate --checkpoint outputs/act_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id repro_act_clean200
uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --num-steps 1 --n-action-steps 10 --run-id repro_smolvla_clean200_replan
uv run python -m minivla.runs check act_clean200_timed repro_act_clean200
uv run python -m minivla.runs check smolvla_clean200_replan repro_smolvla_clean200_replan
```

설치, 테스트, 데이터 생성, 평가 명령은 README에 있는 그대로다. README에 없던 것은 데이터와 학습 결과물을 복사하는 단계와 `runs check` 명령이고, `runs check`는 이 확인을 하면서 README에 추가했다.

## 필요한 파일

| 파일 | 크기 |
|---|---|
| `outputs/act_clean200/checkpoints/last/pretrained_model/` | 197MB |
| `outputs/smolvla_clean200/checkpoints/last/pretrained_model/` | 868MB |
| `data/clean_v1/` (원본. 다시 생성하면 내용은 같지만 지문이 달라진다) | 99MB |

## 다시 생성한 데이터에 대해

다시 생성한 `data/clean_v1`은 영상 파일, 관절 값 표, 정답 표시가 원본과 완전히 같았다. 다른 파일은 `meta/stats.json` 하나였고, 안의 값은 모두 같은데 항목이 적힌 순서만 달랐다. 데이터 지문은 파일을 바이트 단위로 읽기 때문에 이 차이로 지문이 달라진다(원본 `fecfb7ef87efc79d`, 다시 생성 `535c09d981aed3d9`).

`runs check`는 두 기록의 데이터 지문이 다르면 "비교 불가"로 실패한다. 그래서 이번 확인에서는 다시 생성한 데이터 대신 원본 `data/clean_v1`을 복사해 썼고, 두 기록 모두 `same data`가 나왔다. 평가 자체는 데이터 내용을 쓰지 않으므로(원통 위치는 시드로 정해지고, 정규화 값은 체크포인트 안에 있다) 어느 쪽을 써도 성공 횟수에는 영향이 없다.

확인 당시의 평가 도구는 데이터를 경로와 폴더 이름으로만 확인했다. 체크포인트가 기억하는 경로가 상대 경로(`data/clean_v1`)라서, 복제 폴더에서는 내용이 다른 데이터를 같은 자리에 두어도 통과했을 것이다. 검토에서 이 점이 지적되어, 같은 체크포인트의 이전 기록이 `runs/`에 있으면 그 기록의 지문과 다른 데이터는 거절하도록 고쳤다. 위 두 건의 판정은 강화한 `runs check`(체크포인트 경로, 학습 설정, 데이터 지문까지 비교)로 다시 확인했고 둘 다 `same`이다.

## 이 확인이 보여주지 않는 것

- **같은 컴퓨터에서만 확인했다.** 아래 "공개본에서 다시 확인"까지 포함해 모두 같은 MacBook에서 돌렸다. 다른 컴퓨터에서 같은 숫자가 나오는지는 확인하지 않았다. SmolVLA는 난수를 고정하면 이 컴퓨터에서 같은 결과를 내지만, 다른 하드웨어에서는 부동소수점 계산 차이로 횟수가 조금 달라질 수 있다. 그 경우를 위해 `within` 판정을 두었다.
- **학습은 다시 하지 않았다.** 학습 1회에 ACT 약 3시간, SmolVLA 약 15시간이 든다. 학습을 다시 했을 때 같은 성공률이 나오는지는 이 확인의 범위 밖이다.
- **두 건만 다시 쟀다.** 나머지 기록은 같은 평가 도구와 같은 시드로 만든 것이지만 다시 돌리지는 않았다.
- 다시 잰 기록(`repro_*`)은 복제 폴더에만 있고 이 저장소의 `runs/`에는 넣지 않았다.

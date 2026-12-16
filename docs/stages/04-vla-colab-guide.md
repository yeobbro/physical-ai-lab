# 4단계 안내: Colab에서 SmolVLA 학습하기

Mac으로는 SmolVLA 학습이 너무 느려서(20,000스텝에 며칠) 학습만 Google Colab의 GPU를 빌려서 한다. 데이터 준비와 평가는 Mac에서 한다.

## 비용 (결제 전에 직접 확인)

- Colab은 "컴퓨팅 단위"를 사서 쓴다. 조사 시점(2026-12-16)에 찾은 자료로는 100단위에 약 10달러(약 1.5만 원)이고, A100 GPU가 시간당 약 5.4단위를 쓴다. **이 숫자는 구글 공식 페이지가 아니라 제3자 글에서 온 것이라, 결제 화면에 나오는 실제 금액과 다를 수 있다.**
- 공식 문서 기준으로 학습 1회(20,000스텝)가 A100에서 약 4시간이다. 2회면 약 8시간 ≈ 45단위 안팎이므로 **100단위 한 번 구매(약 1.5만 원)로 충분할 것으로 예상**한다.
- 정확한 시간은 아래 2번의 시험 학습이 끝날 때 노트북이 알려 준다. 그 숫자를 보고 본 학습 여부를 정한다.
- 구독(Colab Pro)이 아니라 **Pay As You Go(종량제)** 로 사면 자동 결제가 없다.

## Drive 용량

학습 1회당 약 4GB가 내 Google Drive에 저장된다(중간 저장 4개). 2회면 약 8GB. 무료 Drive는 15GB이므로 여유를 확인하고, 부족하면 첫 번째 결과를 Mac으로 내려받은 뒤 Drive에서 지우고 휴지통도 비운다.

## 순서

### 1. 준비 (한 번만)

1. Google Drive 맨 위에 `physical-ai-lab` 폴더를 만든다.
2. Mac의 `outputs/cloud/clean_v1.zip`(97MB)과 `outputs/cloud/clean50_v1.zip`(24MB)을 그 폴더에 올린다.
3. <https://colab.research.google.com> → 파일 → 노트북 업로드 → `notebooks/train_smolvla_colab.ipynb`.
4. Colab 화면 오른쪽 위에서 컴퓨팅 단위를 구매한다(Pay As You Go 100단위). 금액은 화면에서 직접 확인.
5. 런타임 → 런타임 유형 변경 → **A100 GPU** 선택. A100이 안 잡히면 L4도 되지만 3배쯤 느리다.

### 2. 시험 학습 (약 10분)

노트북의 설정 칸을 그대로 두고(`RUN_ID = "smolvla_smoke"`, `STEPS = 200`) 런타임 → 모두 실행.

- 첫 실행 때 Drive 접근 허용 창이 뜬다. 허용해야 데이터를 읽고 결과를 저장할 수 있다.
- 마지막에 `스텝당 0.xx초 → 20,000스텝 예상 x.x시간`이 나온다. **이 줄을 알려 주면** 비용을 다시 계산한다.
- 오류로 끝나면 출력의 마지막 부분을 복사해 알려 준다.

### 3. 본 학습 (각 약 4시간)

설정 칸만 바꾸고 다시 모두 실행한다.

| | DATASET | RUN_ID | STEPS |
|---|---|---|---|
| 첫 번째 | `clean_v1` | `smolvla_clean200` | `20000` |
| 두 번째 | `clean50_v1` | `smolvla_clean50` | `20000` |

- 학습 중에는 브라우저 탭을 열어 둔다. 탭을 닫거나 오래 자리를 비우면 연결이 끊길 수 있다.
- 끊겼다면 같은 설정으로 다시 모두 실행한다. 5,000스텝마다 Drive에 저장해 두므로 마지막 저장 지점에서 이어 간다.
- 첫 번째가 끝나면 두 번째를 돌리기 전에 Mac에서 먼저 평가한다. 성공률이 거의 0이면 두 번째에 돈을 쓰지 않고 원인부터 찾는다.
- **끝나면 런타임 → 런타임 연결 해제 및 삭제.** 켜 두면 단위가 계속 줄어든다.

### 4. 결과 내려받기

Drive의 `physical-ai-lab/outputs/<RUN_ID>/checkpoints` 폴더를 통째로 내려받아 Mac의 `outputs/<RUN_ID>/checkpoints`에 푼다. 그 뒤 평가는 Mac에서 한다:

```bash
MUJOCO_GL=glfw uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/020000/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id smolvla_clean200 --videos 6
```

## 이 노트북이 하지 않는 것

- Hugging Face 로그인이나 업로드를 하지 않는다. 사전학습 모델을 내려받기만 한다.
- 데이터와 결과는 내 Drive와 Colab 임시 컴퓨터 사이에서만 오간다.

## 아직 확인하지 못한 것

학습 명령, 카메라 이름 매핑, 끊긴 뒤 이어 가기는 Mac에서 실제로 돌려 확인했다. Colab 환경 자체(패키지 설치, 영상 해독)는 직접 돌려 보지 못했고, 2번의 시험 학습이 그 확인이다.

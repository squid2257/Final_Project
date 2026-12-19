# AI는 슛페이크에 속을까?

농구 동작 4가지(슛, 슛페이크, 패스, 드리블)를 관절 좌표로 분류하는 프로젝트입니다.
MediaPipe로 뽑은 3D 관절 33개를 입력으로 쓰고, 슛페이크를 슛으로 착각하는지를 중점으로 봤습니다.

## 설치

Python 3.11에서 실행했습니다.

```
pip install -r requirements.txt
```

## 학습

이 폴더에서 순서대로 실행합니다. 관절 파일이 `data/raw_keypoints`에 있어서 영상은 없어도 됩니다.

```
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p3_2_train_lstm.py
```

학습된 모델이 `checkpoints`에 있어서 예측만 할 때는 이 단계를 건너뛰어도 됩니다.

## 예측

테스트 전체 점수:

```
python scripts/p4_predict.py data/test_keypoints
```

파일 하나만 예측:

```
python scripts/p4_predict.py data/test_keypoints/shotfake/shotfake_t2.npz
```

데모 영상은 `python scripts/p6_demo.py`로 만들었습니다. 원본 영상이 있어야 실행되는데, 얼굴이 나와서 저장소에는 올리지 않았습니다.

## 결과

학습은 공개 영상 199구간, 테스트는 직접 찍은 41구간으로 했습니다. 시드 10개의 평균입니다.

| | 교차검증 macro F1 | 테스트 정확도 | 테스트 macro F1 |
|---|---|---|---|
| 베이스라인 MLP | 0.767 | 83.4% | 0.805 |
| 최종 모델 LSTM | 0.913 | 92.2% | 0.897 |

테스트에서 슛페이크를 슛으로 답한 비율은 14.6%에서 1.5%로 줄었습니다.
틀린 영상은 대부분 뒤에서 찍은 것이었습니다.

## 실험

앞 단계에서 하나씩 바꿔 가며 비교했습니다. 점수는 처음 모은 148구간의 교차검증 macro F1입니다.

| 실험 | 바꾼 것 | macro F1 |
|---|---|---|
| E0 | 제공된 MLP | 0.687 |
| E1 | 관절 후처리 | 0.705 |
| E2 | 몸이 정면을 보게 회전 | 0.793 |
| E3 | 동작 전체를 60프레임으로 입력 | 0.796 |
| E4 | 증강 8배 | 0.839 |
| E5 | LSTM | 0.819 |
| E6 | 어깨 기준 좌표, 관절 12개 | 0.848 |
| E7 | 학습 구간 51개 추가 | 0.899 |

```
python scripts/p5_experiments.py --first   # E0~E6
python scripts/p5_5_more_data.py           # E7
```

보고서의 다른 숫자를 만든 코드입니다.

```
python scripts/p5_2_summary.py --first     # 실험 결과 표, 방향별 정답률
python scripts/p5_3_overhead.py            # 오버헤드 패스를 넣었을 때와 뺐을 때
python scripts/p5_4_trim_check.py          # 동작 앞뒤에 멈춘 시간이 있을 때
python scripts/p4_2_hard.py                # 점수에서 뺀 어려운 동작 12개의 답
python scripts/p1_3_check_keypoints.py test   # 관절 품질 검사 (손목이 보인 정도 등)
```

## 데이터

- `data/sources.csv`: 공개 영상의 링크, 채널, 자른 구간
- `data/test_sources.csv`: 직접 찍은 테스트 영상의 구간
- `data/raw_keypoints`, `data/test_keypoints`: 영상에서 뽑은 관절 좌표
- `data/hard_keypoints`: 테스트에서 점수에 넣지 않은 어려운 동작 12개
- `data/overhead_sources.csv`, `data/overhead_keypoints`: 학습에서 뺀 오버헤드 패스 14개
- `results`: 실험 결과. `first148`은 처음 모은 148구간으로 채점한 결과입니다

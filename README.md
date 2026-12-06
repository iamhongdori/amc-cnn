# amc-cnn

**CNN 기반 자동 변조 인식(AMC)**
I/Q 신호 128개로 BPSK · QPSK · 8PSK · 16QAM을 분류하고, 이론상 최적 분류기(ALRT)와 성능을 비교한다.

- 과목: 소프트웨어랩
- 목적 : 2026-2 Term Project
- 학번 / 이름: 2022104370 / 홍준화
- GitHub 저장소: https://github.com/iamhongdori/amc-cnn
- Colab에서 바로 열기: https://colab.research.google.com/github/iamhongdori/amc-cnn/blob/main/src/amc.ipynb

---

## 1. 주제 및 연계 강의

6장 실습에서는 수신기가 QPSK임을 미리 알고 복조했지만, 실제로는 수신기가 변조 방식을 모르는 경우가 있다(예: spectrum monitoring). 이때 받은 신호만 보고 변조 방식을 알아내는 것이 자동 변조 인식(AMC)이다. 이 프로젝트에서는 AMC를 CNN으로 구현하고, 이론적으로 가장 좋은 분류기인 ALRT와 비교해 CNN이 최적 성능에 얼마나 가까이 가는지 확인했다.

| 강의 | 프로젝트에서 사용한 부분 | 강의 실습 대비 추가한 것 |
| --- | --- | --- |
| 5장 Random Processing | random bit, Gaussian noise로 SNR별 데이터셋 생성 | train / val / test마다 seed를 다르게 고정 |
| 6장 QPSK | QPSK mapping, AWGN 채널, BER 이론값 비교 | 변조를 4종류로 늘리고, 복조 문제를 분류 문제로 바꿈 |
| 8장 CNN | LeNet-5 구조를 Conv1d로 바꿔 I/Q 시퀀스 분류 | ALRT 식을 참고해 CNN v2 구조를 새로 설계 |
| 12~14장 Git | 기능 단위로 커밋하며 진행 | Colab 노트북과 GitHub 연동 |

## 2. 폴더 구조

```
amc-cnn/
├── README.md
├── src/
│   └── amc.ipynb        # 전체 코드 (실행 결과 포함)
├── data/                # 샘플 입력 데이터 (아래 4절 참고)
└── results/             # 결과 그래프
```

## 3. 개발 환경

| 항목 | 내용 |
| --- | --- |
| 실행 환경 | Google Colab (Linux), GPU: NVIDIA T4 |
| 언어 | Python 3.13.16 |
| 라이브러리 | NumPy 2.4.6, PyTorch 2.14.1 (+cu130), matplotlib 3.10.0 |
| 그 외 | Git / GitHub |

> 버전은 Colab에서 아래 코드를 실행해 확인한 값이다 (2026-12-06 기준).
> ```python
> import sys, numpy, torch, matplotlib
> print(sys.version, numpy.__version__, torch.__version__, matplotlib.__version__)
> ```

## 4. 데이터

외부 데이터는 사용하지 않았다. 모든 데이터는 노트북의 [6]~[7] 셀이 seed를 고정해 직접 생성하므로, 누구나 같은 데이터를 다시 만들 수 있다.

| 구분 | 개수 | 내용 |
| --- | --- | --- |
| train | 64,000 프레임 | 4 클래스 × 16 SNR(−10~20 dB, 2 dB 간격) × 1,000 |
| val | 12,800 프레임 | 4 클래스 × 16 SNR × 200 |
| test | 64,000 프레임 | 4 클래스 × 16 SNR × 1,000 |

- 프레임 1개 = 심볼 128개, 모양 (2, 128) (I, Q)
- 전체 크기가 약 140 MB라 GitHub에는 올리지 않았다(`.gitignore`의 `data/*.npy`). [6]~[7] 셀을 실행하면 약 2초 만에 `data/` 폴더에 다시 생성된다.

## 5. 실행 방법

### Colab (권장)

1. 위의 "Colab에서 바로 열기" 링크로 `src/amc.ipynb`를 연다.
2. 메뉴 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택한다.
3. 메뉴 **런타임 → 모두 실행**을 누른다. 전체 실행에 약 10분 걸린다([22] 위상 평균 ALRT가 약 5분).
4. 결과 그래프는 `results/` 폴더에 저장된다.

### 로컬 (선택)

```bash
git clone https://github.com/iamhongdori/amc-cnn.git
cd amc-cnn
pip install numpy torch matplotlib jupyter
jupyter nbconvert --to notebook --execute src/amc.ipynb --output amc_run.ipynb
```

GPU가 없으면 CPU로 실행되며 학습 시간이 더 오래 걸린다.

### 셀 구성

| 셀 | 기능 | 내용 |
| --- | --- | --- |
| [1]~[3] | F1 | 공통 설정, 4종 변조 constellation(Es = 1 정규화), 프레임 생성과 AWGN 채널 |
| [4]~[5] | F2 | QPSK BER 이론값 비교로 생성기 검증, constellation 그림 |
| [6]~[7] | F3 | train / val / test 데이터셋 생성·저장·확인 |
| [8]~[11] | F4 | CNN v1 정의·학습(40 epoch), 학습 곡선, SNR별 test 정확도 |
| [12]~[13] | F5 | ALRT 분류기, test 정확도 |
| [14]~[18] | F6 | confusion matrix, 오분류 사례, CNN v2 설계·학습·비교 |
| [19]~[23] | S2 | 위상 오프셋 데이터, 기존 모델 평가, CNN v2 재학습(100 epoch), 위상 평균 ALRT, 비교 |

재현성: `SEED = 2026` 고정, split마다 다른 seed 사용, `torch.backends.cudnn.deterministic = True`로 GPU 결과까지 고정했다. 처음부터 두 번 실행해 같은 결과가 나오는 것을 확인했다.

## 6. 결과 요약

### 6.1 성공 기준 달성

| 기준 | 목표 | 결과 |
| --- | --- | --- |
| 생성기 검증 | QPSK BER이 이론값 Q(√(2Eb/N0))와 0.5 dB 이내 | Eb/N0 0~10 dB 전 구간 일치 |
| 기준 1 | SNR 10 dB 이상 평균 정확도 95% 이상 | CNN v2 99.85% (v1 95.81%) |
| 기준 2 | 정확도 90%가 되는 SNR이 ALRT보다 3 dB 이내 | CNN v2 0.78 dB (v1 4.85 dB, 미달) |
| 위상 오프셋 (S2) | 10 dB에서 90% 이상, 위상 평균 ALRT와 3 dB 이내 | 97.72%, 1.90 dB |

"정확도 90%가 되는 SNR"은 SNR별 정확도 곡선에서 90%를 넘는 지점을 찾고, 측정점(2 dB 간격) 사이는 직선으로 이어 계산했다.

### 6.2 CNN v1 / CNN v2 / ALRT 비교 (위상 오프셋 없음)

| 지표 | CNN v1 | CNN v2 | ALRT |
| --- | --- | --- | --- |
| test 전체 정확도 | 68.63% | 76.59% | 79.74% |
| 10 dB 이상 평균 정확도 | 95.81% | 99.85% | 100% |
| 90% 되는 SNR | 8.16 dB | 4.08 dB | 3.31 dB |
| ALRT와 차이 | 4.85 dB | 0.78 dB | - |
| 20 dB 16QAM 분류 오류 | 20.1% | 0% | 0% |
| parameter 수 | 144,788 | 33,540 | - |

### 6.3 위상 오프셋 실험 (S2)

프레임마다 0 ~ 2π 사이 랜덤 위상으로 constellation을 회전시킨 test set 기준이다.

| 방법 | 10 dB 이상 평균 | 90% 되는 SNR |
| --- | --- | --- |
| ALRT (위상 0이라고 가정) | 53.50% | 도달 못 함 |
| CNN v2 (회전 없는 데이터로 학습) | 51.94% | 도달 못 함 |
| CNN v2 (회전된 데이터로 다시 학습, 100 epoch) | 99.42% | 5.57 dB |
| 위상 평균 ALRT (위상을 모를 때 최적) | 100% | 3.67 dB |

### 6.4 분석

- **CNN v1의 학습:** 15 epoch은 학습이 부족했고, 40 epoch에서는 20 epoch 이후 val loss가 다시 올라가는 overfitting이 나타났다. 그래서 val 정확도가 가장 높은 epoch의 weight를 test에 사용했다.
- **CNN v1의 실패 원인:** SNR 20 dB에서도 16QAM의 20.1%를 QPSK(12.8%)·8PSK(7.3%)로 잘못 분류했다. 반대로 0 dB에서는 QPSK의 75.5%를 16QAM으로 예측했다. 모델이 16QAM을 격자 모양이 아니라 "점이 퍼진 정도"로 구분한 것으로 해석했다. 심볼끼리는 서로 독립이라 순서에 의미가 없는데, kernel 5는 이웃한 심볼 5개를 섞어서 본다.
- **CNN v2 설계:** ALRT가 심볼마다 log-likelihood를 계산해 더하는 구조라는 점을 참고했다. kernel 1로 심볼마다 같은 연산을 하고, 128개를 평균(global average pooling)낸 뒤 분류하도록 바꿨다. parameter는 약 4.3배 줄었지만, ALRT와의 차이는 4.85 dB에서 0.78 dB로 줄었다.
- **위상 오프셋:** 위상을 안다고 가정한 ALRT와 기존 CNN은 50% 근처로 떨어졌다. CNN v2는 구조를 바꾸지 않고 회전된 데이터로 다시 학습해 99.42%까지 회복했다. 40 epoch에서는 위상 평균 ALRT와 4.36 dB 차이였으나, 100 epoch으로 늘리자 1.90 dB로 줄었다.
- **계산 시간:** test 64,000 프레임 기준으로 위상 평균 ALRT는 약 300초(304초), CNN 추론은 1초 미만이었다.

### 6.5 한계 및 개선 방향

- **조건 차이:** ALRT는 SNR을 알고 계산하지만 CNN은 신호만 보고 판단하므로 완전히 같은 조건의 비교는 아니다.
- **채널 범위:** AWGN과 위상 회전만 고려했고, 주파수 오프셋, fading, multipath는 다루지 않았다.
- **데이터:** 직접 만든 합성 데이터로만 실험했다.
- **개선 방향:** 주파수 오프셋·multipath 채널 추가, SDR로 받은 실제 신호로 검증
- **미구현 선택 기능:** S1(constellation 이미지 + 2D CNN)은 S2를 우선하여 구현하지 않았다.

### 6.6 결과 그림 (results/)

| 파일 | 내용 |
| --- | --- |
| ber_check.png | QPSK BER 시뮬레이션 vs 이론 곡선 (생성기 검증) |
| constellations.png | 4가지 변조의 수신 constellation (20 dB, 5 dB) |
| train_curve_ep15.png, train_curve_ep40.png | CNN v1 학습 곡선 (15 vs 40 epoch) |
| confusion_cnn_vs_alrt.png | CNN v1과 ALRT의 confusion matrix (0, 10, 20 dB) |
| cnn_wrong_20dB.png | 20 dB에서 CNN v1이 잘못 분류한 16QAM 프레임 |
| acc_vs_snr.png | SNR별 정확도 (CNN v1, CNN v2, ALRT) |
| constellations_rotated.png | 위상 회전된 constellation (20 dB) |
| acc_phase_offset_ep40.png, acc_phase_offset.png | 위상 오프셋 실험 결과 (40 epoch, 100 epoch) |

## 7. AI 활용 내역

- **도구:** Claude (Anthropic, Claude Opus 5.5)

| 단계 | AI 활용 내용 | 검증 방법 |
| --- | --- | --- |
| 주제·계획 | 주제 후보와 계획서 초안 | 강의 연계와 채점 기준에 맞는지 직접 확인 |
| 신호 생성기 (F1·F2) | 변조·AWGN·BER 비교 코드 초안 | QPSK BER이 이론값과 일치하는지 그래프로 확인 |
| 데이터셋 (F3) | split별 seed 분리 코드 초안 | 클래스·SNR별 개수, 평균 전력이 이론값과 맞는지 출력으로 확인 |
| CNN v1 (F4) | 모델·학습 코드 초안, 학습 곡선 해석 | 학습 곡선으로 overfitting 확인, cuDNN 고정 후 두 번 실행해 같은 결과 확인 |
| ALRT (F5) | likelihood 분류기 코드 초안 | 별도 환경에서 같은 seed로 실행한 결과와 숫자 대조 |
| 분석·CNN v2 (F6) | confusion matrix 코드, 오류 원인 해석, v2 구조 제안 | v2 결과를 ALRT 곡선과 비교, 20 dB 16QAM 오분류 0% 확인 |
| 위상 오프셋 (S2) | 회전 데이터·위상 평균 ALRT 코드 초안 | 위상 평균 ALRT가 고 SNR에서 100%인지 확인 |
| 문서 | 발표자료·대본·README 초안, GitHub 저장소 점검 | 모든 수치를 Colab 출력과 대조 |

모든 코드는 Colab에서 직접 실행했고, 실행 결과를 보고 epoch 수(15 → 40, 40 → 100) 등을 직접 조정했다.

## 8. 참고 출처

- 소프트웨어랩 강의자료 5장(Random Processing), 6장(QPSK), 8장(CNN), 12~14장(Git)
- 경희대학교 전자공학과 전공과목 '디지털통신', '디지털신호처리' 강의자료
- PyTorch 공식 문서: https://pytorch.org/docs/stable/
- NumPy 공식 문서: https://numpy.org/doc/stable/
- matplotlib 공식 문서: https://matplotlib.org/stable/

## 9. 발표 영상

- 녹화 후 추가 예정(2026.12.06 16:00 기준 미녹화)

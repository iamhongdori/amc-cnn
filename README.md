# amc-cnn

CNN-based automatic modulation classification

잡음 속 I/Q 신호 128 심볼만 보고 BPSK · QPSK · 8PSK · 16QAM을 분류하는 CNN을 만들고,
이론상 최적 분류기(ALRT)와 SNR별 성능을 비교한다.
최종 README는 제출 전에 정리 예정

## 중간 결과

### 1. CNN v1 / CNN v2 vs ALRT (위상 오프셋 없음)

test set: 4 클래스 × 16 SNR(-10 ~ 20 dB, 2 dB 간격) × 1,000 프레임

| 지표 | CNN v1 | CNN v2 | ALRT |
| --- | --- | --- | --- |
| test 전체 정확도 | 68.63% | 76.59% | 79.74% |
| 10 dB 이상 평균 정확도 | 95.81% | 99.85% | 100% |
| 90% 도달 SNR | 8.16 dB | 4.08 dB | 3.31 dB |
| ALRT 대비 격차 | 4.85 dB | 0.78 dB | - |
| parameter 수 | 144,788 | 33,540 | - |

- CNN v1: Conv1d(kernel 5) 3층 + FC 2층, 40 epoch, val 정확도 기준 best 모델 사용
- CNN v2: kernel_size=1 Conv1d 3층(심볼별 특징) + global average pooling + FC 2층, 40 epoch
- CNN v2는 ALRT의 "심볼별 log-likelihood 합" 구조를 따라 설계
- CNN v1은 20 dB에서 16QAM의 20.1%를 QPSK·8PSK로 오분류 → CNN v2는 0%
- cuDNN deterministic 설정으로 재실행 시 동일 결과 확인 (Colab T4 GPU, 학습 약 1분)

### 2. S2 위상 오프셋 실험

프레임마다 0 ~ 2π 임의 위상 회전을 적용한 test set 기준

| 방법 | 10 dB 이상 평균 | 90% 도달 SNR |
| --- | --- | --- |
| ALRT (위상 0 가정) | 53.50% | 도달 못 함 |
| CNN v2 (회전 없이 학습) | 51.94% | 도달 못 함 |
| CNN v2 (회전 데이터로 학습, 100 epoch) | 99.42% | 5.57 dB |
| 위상 평균 ALRT (위상 모를 때 최적) | 100% | 3.67 dB |

- 위상 평균 ALRT 대비 격차: 40 epoch 4.36 dB → 100 epoch 1.90 dB
- val acc가 35-38, 60-64 epoch에서 계단식으로 상승한 뒤 80 epoch 이후 수렴
- 위상 평균 ALRT: 0 ~ π 구간 32개 위상 격자 사용 (4개 constellation 모두 π 회전 대칭)
- test 계산 시간: 위상 평균 ALRT 284초 vs CNN 추론 1초 미만

## 결과 그림 (results/)

| 파일 | 내용 |
| --- | --- |
| ber_check.png | QPSK BER 시뮬레이션 vs 이론 곡선 (생성기 검증) |
| constellations.png | 4개 변조의 수신 constellation (20 dB, 5 dB) |
| train_curve_ep15.png, train_curve_ep40.png | CNN v1 학습 곡선 (15 vs 40 epoch) |
| confusion_cnn_vs_alrt.png | CNN v1 vs ALRT confusion matrix (0, 10, 20 dB) |
| cnn_wrong_20dB.png | 20 dB에서 CNN v1이 틀린 16QAM 프레임 |
| acc_vs_snr.png | SNR별 정확도 (CNN v1, CNN v2, ALRT) |
| constellations_rotated.png | 위상 회전된 constellation (20 dB) |
| acc_phase_offset_ep40.png, acc_phase_offset.png | 위상 오프셋 실험 (40 vs 100 epoch) |

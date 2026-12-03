# TermProject
CNN-based automatic modulation classification

test 전체 정확도 68.87%
SNR 10 dB 이상 평균 97.41%
best epoch 29
학습 시간 51초(T4 GPU)


## 중간 결과 (2026-11-30)

### CNN v1 vs ALRT (test set, SNR별 1,000 프레임 × 4 클래스)

| 지표 | CNN v1 | ALRT |
| --- | --- | --- |
| test 전체 정확도 | 68.9% 내외 | 79.74% |
| 10 dB 이상 평균 정확도 | 95.81% | 100% |
| 90% 도달 SNR | 약 8.2 dB | 약 3.3 dB |
| 90% 지점 격차 | 약 4.9 dB | - |

- CNN v1: Conv1d 3층 + FC 2층, 40 epoch, val 정확도 기준 best 모델 (epoch 29)
- 학습 시간: 약 1분 (Colab T4 GPU)
- cuDNN deterministic 설정으로 재실행 시 동일 결과 확인

### CNN v2 결과
| 지표 | CNN v1 | CNN v2 | ALRT |
| --- | --- | --- | --- |
| 10 dB 이상 평균 정확도 | 95.81% | 99.85% | 100% |
| 90% 도달 SNR | 8.16 dB | 4.08 dB | 3.31 dB |
| ALRT 대비 격차 | 4.85 dB | 0.78 dB | - |
| parameter 수 | 144,788 | 33,540 | - |

- CNN v1은 20 dB에서 16QAM의 20.1%를 QPSK·8PSK로 오분류 → v2는 0%
- CNN v2: kernel_size=1 Conv1d 3층(심볼별 특징) + global average pooling + FC 2층
- ALRT의 "심볼별 log-likelihood 합" 구조를 따라 설계

### S2 위상 오프셋 실험 결과 (2026-12-03)

프레임마다 0 ~ 2π 임의 위상 회전을 적용한 test set 기준

| 방법 | 10 dB 이상 평균 | 90% 도달 SNR |
| --- | --- | --- |
| ALRT (위상 0 가정) | 53.50% | 도달 못 함 |
| CNN v2 (회전 없이 학습) | 51.94% | 도달 못 함 |
| CNN v2 (회전 데이터로 학습, 100 epoch) | 99.42% | 5.57 dB |
| 위상 평균 ALRT (위상 모를 때 최적) | 100% | 3.67 dB |

- 위상 평균 ALRT 대비 격차: 40 epoch 4.36 dB → 100 epoch 1.90 dB
- val acc가 35~38, 60~64 epoch에서 계단식으로 상승 후 80 epoch 이후 수렴
- 위상 평균 ALRT: 0 ~ π 구간 32개 위상 격자 (4개 constellation 모두 π 회전 대칭)
- test 계산 시간: 위상 평균 ALRT 284초 vs CNN 추론 1초 미만

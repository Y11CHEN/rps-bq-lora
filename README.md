# BQ-LoRA로 가위바위보 인식 모델 적응하기 (Raspberry Pi 5)

AI반도체설계혁신특론(SYS5284) 기말 프로젝트

## 팀원

| 이름 | 역할 |
|---|---|
| 천이 (CHEN YI) | 학습 코드, GitHub 정리 |
| 홍원혁 | 라즈베리파이 실행, 시연 영상 |
| 송준혁 | 발표 자료, 발표 |

수업에서 소개된 BQ-LoRA(1비트 LoRA 어댑터)를 가위바위보 인식에 적용했다.
기본 모델은 고정하고, 새로운 환경(실제 손 사진)에 맞추는 작은 어댑터만 학습한다.
FP16 LoRA와 1비트 BQ-LoRA의 정확도와 어댑터 용량을 비교하고, 수업 때 쓴 라즈베리파이 코드에서 그대로 실행한다.

## 구성

1. **기본 모델**: ImageNet으로 학습된 MobileNetV3-Small(가중치 고정) + 분류층. CGI 손 이미지로 분류층만 학습했다.
2. **새 환경**: 실제 사진 속 손. 배경, 조명, 피부색이 달라서 기본 모델의 정확도가 떨어진다.
3. **어댑터**: MobileNetV3의 1×1 conv 22개에 rank 8 LoRA를 붙이고, 실제 사진으로 어댑터와 분류층만 학습했다.
   - FP16 LoRA: `W' = W + A·B`, A와 B를 16비트로 저장
   - BQ-LoRA: `W' = W + s · sign(A)·sign(B) / r`, A와 B는 부호(1비트)만 저장하고, 층마다 공유 스케일 s 하나(16비트)를 둔다. 학습할 때는 실수값을 유지하고, 순전파에서만 부호를 쓰며, 역전파는 STE(straight-through estimator)로 근사한다.
4. **배포**: 학습이 끝난 어댑터를 가중치에 합쳐(`W + ΔW`) `.tflite`로 내보낸다. 입출력 형식은 수업 모델과 같다(입력 1×64×64×3 float32, RGB 0~255 / 출력 3개 점수, 0=scissors 1=rock 2=paper).

## 시연 영상

https://github.com/user-attachments/assets/c398cf17-e6ac-45de-89f0-eeb42927ee69

## 결과

테스트: 실제 사진에서 잘라낸 손 이미지 159장. rank 8, 12 epoch. 같은 코드로 2번 학습했다(1회차: `results/results.json`, 2회차: `results/results_run2.json`).

| 방법 | 학습한 파라미터 | 실제 사진 정확도 (1회 / 2회 / 평균) | 어댑터 크기 |
|---|---|---|---|
| 기본 모델 (CGI만 학습) | – | 51.6% / 56.0% / 53.8% | – |
| 분류층만 재학습 | 1,731 | 72.3% / 75.5% / 73.9% | 3.4 KB |
| FP16 LoRA | 54,595 | 89.3% / 87.4% / 88.4% | 106.6 KB |
| BQ-LoRA (1비트) | 54,617 | 81.8% / 79.2% / 80.5% | 9.9 KB |

- 어댑터 크기는 분류층(3.4 KB)을 포함한 값이다. LoRA 부분만 보면 103.3 KB → 6.5 KB로 **약 16배** 줄었다.
- 평균으로 보면 BQ-LoRA는 FP16 LoRA보다 약 8%p 낮고, 분류층만 재학습했을 때보다 약 7%p 높다.
- 학습할 때마다 데이터 순서와 증강이 달라서 정확도가 2~4%p 정도 바뀐다. 테스트 이미지도 159장뿐이라 ±3%p 정도의 오차가 있다. 학습 이미지와 거의 같은 테스트 이미지 4장을 빼고 다시 계산해도(1회차) 차이는 0.5%p 이내였다.
- `pi/`의 `.tflite` 모델은 1회차 결과다.
- 기본 모델의 CGI 테스트 정확도는 82.5% / 83.9%다.
- 어댑터를 가중치에 합쳐서 내보내므로 `.tflite` 크기(약 3.7 MB)와 추론 속도는 세 모델이 같다. 줄어드는 것은 환경이나 사용자마다 따로 저장하고 전송해야 하는 어댑터의 용량이다.
- 라즈베리파이 5 추론 시간(`pi/benchmark.py`, 중앙값): 기본 모델 0.92 ms, FP16 LoRA 0.92 ms, BQ-LoRA 0.93 ms. 카메라 데모는 약 15 FPS로 동작했다(카메라 입력과 화면 표시 포함).

### 해석

원 논문(LLM)에서는 1비트 어댑터가 QLoRA와 비슷하거나 더 좋은 성능을 보였지만, 이 실험(작은 CNN, rank 8)에서는 FP16 LoRA보다 정확도가 낮았다. 수업 자료에서 다룬 것처럼 1비트 제약의 효과는 모델과 과제에 따라 달라진다. 대신 용량은 1/16로 줄어서, 같은 기본 모델에 환경별·사용자별 어댑터를 여러 개 두는 경우에 유리하다.

## 실행 방법

### PC / Colab (학습)

```bash
pip install -r requirements.txt
python download_data.py          # Hugging Face에서 데이터 다운로드 (data/)
python prepare_data.py data      # 64x64 RGB로 변환 (data_npz/)
python train.py                  # 결과: results/results.json, results/rps_*.tflite
```

CPU에서 약 30분 걸린다(Colab GPU에서는 더 빠르다). 학습이 끝나면 `results/rps_*.tflite`를 `pi/`로 복사한다.

### Raspberry Pi 5 (추론)

수업 때 만든 환경(Python 3.11, numpy 1.26.4, opencv-python, tflite-runtime)을 그대로 쓴다.

```bash
source ~/camera_test/.venv311/bin/activate
cd pi
python benchmark.py      # 모델별 추론 시간
python rps_demo.py       # 카메라 데모: 1=기본 모델, 2=FP16 LoRA, 3=BQ-LoRA, q=종료
```

화면 가운데 네모 안에 손을 보여 주면 된다. 수업 코드에서 BGR→RGB 변환 결과를 쓰지 않던 부분도 고쳤다.

## 파일

| 파일 | 내용 |
|---|---|
| `bqlora.py` | LoRA / BQ-LoRA 어댑터 (1×1 conv에 부착, STE, 가중치 병합) |
| `train.py` | 기본 모델 학습 → 어댑터 학습 → 비교 → TFLite 내보내기 |
| `prepare_data.py`, `download_data.py` | 데이터 준비 |
| `results/` | 결과 수치, 저장된 LoRA 어댑터(`adapter_fp.npz`, `adapter_binary.npz`, 분류층 제외) |
| `pi/` | 라즈베리파이 데모, 벤치마크, `.tflite` 모델 |

## 한계와 다음 단계

- 테스트 데이터가 작고 실험을 두 번만 했다. 더 여러 번 반복해야 차이를 확실히 말할 수 있다.
- 직접 찍은 웹캠 사진으로 어댑터를 학습하면, 사용자별 어댑터라는 활용 사례를 직접 보여 줄 수 있다.
- 기본 모델도 int8 등으로 양자화하면 수업 자료의 "4비트 기본 모델 + 1비트 어댑터" 구조에 더 가까워진다.

## 참고

- BQ-LoRA: Park & Lee (2026), Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning, arXiv:2611.22334
- LoRA: Hu et al. (2021), arXiv:2106.09685
- 김임환 교수, "라즈베리파이 5로 만드는 온디바이스 AI" 실습 자료 (2026)
- 데이터: Laurence Moroney, Rock Paper Scissors dataset (CC BY 2.0) / rock-paper-scissors-2, Rock Paper Scissors, Roboflow Universe (CC BY 4.0)
- 기본 모델: MobileNetV3-Small ImageNet (Keras Hub `keras/mobilenet_v3_small_100_imagenet`)

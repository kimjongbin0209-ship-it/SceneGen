# 공유 파노라마 샘플링 가속 연구

CreativeGen의 `submission/final` 커밋 `b3ee82c`를 기반으로 한다. SDXL Base의 공유 파노라마 샘플링을 단축하고, 생성한 파노라마를 DA2와 3D Gaussian Splatting으로 옮긴 뒤 같은 카메라에서 재현 충실도를 비교했다. 개발 입력, 실패 사례, 선행 연구와 원본 수치는 [연구 기록](RESEARCH.md)에 있다.

## 연구 질문

같은 프롬프트·시드·카메라에서 새로 보이는 영역을 더 적은 샘플링으로 생성하면서, 접합과 시점 이동의 구조를 얼마나 보존할 수 있는가?

## 결과와 기준 선택

**12스텝 Euler Karras를 공통 가속 대조로 유지했다.** 25스텝은 제출 레시피, 19스텝은 같은 시드의 재현 참조다. 6스텝 학습 crop은 개발 8개에서 12스텝과 같은 수의 장면이 복귀 깊이 5% 성능 기준을 통과했다. 실제 제출 데모에서는 12스텝이 **3/3**, 6스텝 학습 crop이 **1/3**을 통과했다. 이 오차는 19스텝 DA2 렌더에 대한 재현 오차다. 교사에서도 차량과 창틀의 번짐이 관찰됐다. [개발 8개 수치](results/error-roi/development/summary.json) · [교사 품질과 확대](RESEARCH.md#6스텝-masked-euler의-원해상도-디테일-손실)

| 개발 조건 | 편집 PSNR | 평균 / 최악 복귀 깊이 오차 | 5% 통과 | 파노라마 / 전체 U-Net |
| --- | ---: | ---: | ---: | ---: |
| 12 Euler Karras | 31.98 dB | 2.87% / 9.48% | 7/8 | 24 / 57 |
| 6 Euler LoRA, 편집 영역 전체 재확산 | 28.58 dB | 4.05% / 12.64% | 6/8 | 12 / 45 |
| 6 Euler LoRA, 학습 crop | 28.35 dB | 3.94% / 12.19% | 7/8 | 12 / 45 |

대표 가속은 기존 캔버스의 12스텝 Karras와 넓은 캔버스의 6스텝 종점 증류입니다. 기존 캔버스의 같은 실행에서 25 → 12스텝은 파노라마 호출 50 → 24회, 앵커·파노라마 15.07 → 12.13초였습니다. [기존 캔버스 그래프](../../../docs/media/wider-motion/flat-fastgen.png) · [두 대표 영상과 계측 구간](../../../docs/results.md)

### 제출 장면의 같은 카메라 데모

영상은 왼쪽부터 제출 25스텝, 12스텝 Karras, 6스텝 학습 crop이다. 97프레임 비교 경로와 289프레임 전진 경로를 각각 기록했다. [시드·카메라·전체 시간](results/error-roi/demo/summary.json)

| 장면 | 복귀 깊이 오차 12스텝 / 6스텝 | 97프레임 비교 | 12초 전진 비교 | 6스텝 단독 |
| --- | ---: | --- | --- | --- |
| Tea Terraces | 3.06% / 4.09% | [영상](results/error-roi/demo/ghibli-tea-valley/matched-97.mp4) | [영상](results/error-roi/demo/ghibli-tea-valley/matched-forward.mp4) | [영상](results/error-roi/demo/ghibli-tea-valley/selected-forward.mp4) |
| Indigo Lane | 3.87% / 6.18% | [영상](results/error-roi/demo/anime-indigo-lane/matched-97.mp4) | [영상](results/error-roi/demo/anime-indigo-lane/matched-forward.mp4) | [영상](results/error-roi/demo/anime-indigo-lane/selected-forward.mp4) |
| Alpine Pasture | 3.70% / 11.27% | [영상](results/error-roi/demo/meadow/matched-97.mp4) | [영상](results/error-roi/demo/meadow/matched-forward.mp4) | [영상](results/error-roi/demo/meadow/selected-forward.mp4) |

### 6스텝 후속 대조

| 대조 | 관찰 | 코드와 결과 |
| --- | --- | --- |
| 종점 MSE와 다중 스케일 RGB | RGB 보조를 더한 조건은 기존 6스텝에서 복귀 오차를 줄였다. | [학습](train_six_steps.py) · [수치](results/six-step/summary.json) |
| Euler·DPM++·후반 masked diffusion | 전체 마스크 재확산은 기존 Euler LoRA의 평균 복귀 오차를 4.59%에서 4.05%로 낮췄다. | [계측](stage.py) · [수치](results/solver-mask/summary.json) |
| 원해상도 디테일 손실 | 같은 업데이트에서 접합 기울기 오차는 1.730에서 1.696으로 내려갔고 평균 복귀 오차는 4.93%에서 5.13%로 높아졌다. | [학습](train_masked_detail.py) · [차량 확대](results/masked-detail/times-square-photo-0/detail-regions.jpg) · [수치](results/masked-detail/summary.json) |
| 5스텝 뒤 경량 잔차 보정 | 두 번 보정은 전체 masked Euler보다 파노라마 약 0.28초를 줄였고, 5스텝 제안보다 접합 오차가 컸다. | [보정기](residual_head.py) · [수치](results/residual-head/summary.json) |
| 학습 오차 위치와 실제 U-Net crop | 같은 면적에서 학습 crop은 실제 잔차의 23.74%, 기하 crop은 21.66%를 포착했다. 같은 학습 마스크의 전체 입력 대비 국소 U-Net 호출의 시간 절감은 확인하지 못했다. | [오차 예측](roi_policy.py) · [국소 입력](roi_stage.py) · [수치](results/error-roi/development/summary.json) |

### 19·40스텝 초기 비교

**19스텝을 후속 가속 실험의 기준으로 채택한다.** 두 장면에서 19스텝이 40스텝보다 제출 25스텝의 새 영역과 정면 재방문 RGB에 가까웠다. Indigo Lane에서 왼쪽으로 돌리면 기존 처마에 이어지는 건물 전면이 보이고, 오른쪽의 긴 지붕과 흰 벽도 접합 구간을 가로질러 이어진다. Tea Terraces에서 오른쪽의 산등성이와 차밭 윤곽이 세 조건에 공통으로 이어진다.

| 씬 | 새 영역 PSNR 19 / 40 | 재방문 RGB PSNR 19 / 40 | 경로 평균 커버리지 19 / 40 | 전체 시간 19 / 40 |
| --- | ---: | ---: | ---: | ---: |
| Indigo Lane | 31.36 / 29.14 dB | 35.78 / 35.17 dB | 99.852 / 99.776% | 42.34 / 45.91초 |
| Tea Terraces | 34.66 / 32.90 dB | 39.18 / 37.34 dB | 99.978 / 99.820% | 41.55 / 46.53초 |

파노라마 SDXL은 두 씬 모두 약 4.56초와 8.83초였다. 공통 경계 샘플의 가중 평균 RGB 점프는 Indigo Lane에서 34.31과 35.08, Tea Terraces에서 7.41과 8.35였다. 19·40스텝의 가이드, 보호 마스크, 원시 노이즈와 첫 두 crop 입력은 일치했다. 출력의 RGB 보호 코어도 제출 25스텝과 일치했다. 이 결과는 두 대표 씬의 조건별 한 번 실행에서 얻었다.

| 씬 | 생성·회전 화면 | 전체 투어 | 수치·해시 |
| --- | --- | --- | --- |
| Indigo Lane | [파노라마](results/anime-indigo-lane/panorama.jpg) · [좌우 회전 확대](results/anime-indigo-lane/rotation-details.jpg) · [재방문 포함 렌더](results/anime-indigo-lane/matched-views.jpg) | [19·25·40 투어](results/anime-indigo-lane/matched-tour.mp4) | [JSON](results/anime-indigo-lane/measurements.json) |
| Tea Terraces | [파노라마](results/ghibli-tea-valley/panorama.jpg) · [좌우 회전 확대](results/ghibli-tea-valley/rotation-details.jpg) · [재방문 포함 렌더](results/ghibli-tea-valley/matched-views.jpg) | [19·25·40 투어](results/ghibli-tea-valley/matched-tour.mp4) | [JSON](results/ghibli-tea-valley/measurements.json) |

## 사용한 제출 경로

`submission/final` 커밋 `b3ee82c0f94499b1a2557aeabd71c466f5e2c323`의 [공유 파노라마 재현 명령](../../README.md#synchronized-scenes-and-forward-tours)을 실행했다. 정면 앵커를 1,792 × 768 캔버스에 배치하고, 좌우 crop에서 겹치는 512픽셀의 예측을 매 Euler 스텝 합쳐 새 영역을 먼저 만든다. 이 전체 파노라마에서 깊이를 추정해 하나의 3DGS에 올리므로, 좌우 카메라는 같은 장면을 볼 수 있다. [공유 샘플러](../../synchronized_scene.py#L59) · [생성 설정과 카메라](../../inputs/unified-scene.json)

앞선 화면은 제출 보고서의 독립 생성 비교군에서 나온 것이었다. 독립 생성은 좌우 뷰를 따로 만든 뒤 정합하고, 남은 빈 픽셀은 `complete_turns`에서 추가로 채운다. 이 단계의 샘플링 횟수를 늘려도 이미 별도로 만들어진 처마와 벽의 연결은 달라지지 않았다. 제출본은 겹치는 영역의 예측을 생성 중에 공유한다. 이전 Tea Terraces 고정 기하 실험에서도 동기화한 파노라마가 이음새 주변 RGB 점프를 9.55에서 8.77로 낮췄다. [제출 비교군 설명](../../README.md#independent-comparison-and-indigo-lane-audit) · [생성·깊이 정합 분리 실험](../../comparison/tea-terraces/README.md)

실험 변수는 공유 파노라마의 **활성 샘플링 스텝 수**다. 제출본의 30스텝 설정과 strength 0.84는 25회 공유 업데이트에 해당한다. 매 업데이트에서 두 crop이 각각 U-Net을 한 번 호출하므로 19·25·40스텝의 순전파 수는 38·50·80회다. [실험 계측 코드](stage.py)는 원본 Euler Karras의 시작·끝 sigma 사이의 활성 스케줄 길이를 조절한다. 원래 앵커, 보호 영역, 프롬프트, 시드, 노이즈, 첫 두 crop의 U-Net 입력을 비교할 수 있도록 기록한다. 이후의 VAE 디코딩, 원본 앵커 혼합, 깊이 추정, 3DGS 생성, 97프레임 투어와 PLY 내보내기는 제출 코드를 실행한다.

참조 25스텝 장면은 KCLOUD에서 이전에 재현한 제출본이다. 두 씬의 앵커와 Gaussian 월드 SHA-256이 제출 기록과 일치했다. [Indigo Lane 참조 기록](../../evidence/unified/anime-indigo-lane.json) · [Tea Terraces 참조 기록](../../evidence/unified/ghibli-tea-valley.json)

## 화면과 지표

- `panorama.jpg`는 원본 앵커의 범위와 19·25·40스텝의 파노라마를 보여 준다. `rotation-details.jpg`의 첫 열은 정면 앵커만 3DGS에 올려 같은 각도에 투영했을 때의 실제 화면이다. 나머지 세 열은 각 파노라마를 3DGS로 만든 결과다.
- `matched-views.jpg`와 `matched-tour.mp4`는 같은 카메라를 사용한다. 왼쪽부터 19스텝, 제출 기준 25스텝, 40스텝이다. `return`은 투어의 마지막 정면 카메라다.
- 새 영역 PSNR은 파노라마에서 원래 앵커 이미지가 닿지 않는 픽셀을 대상으로 제출 25스텝과 비교한다. 회전 뷰의 새 영역 지표는 앵커만 렌더했을 때 지지가 낮고 세 조건에서 모두 완성된 픽셀을 대상으로 한다. 커버리지는 알파 0.8 이상이고 깊이가 유효한 픽셀 비율이다.
- 경계 RGB 점프는 제출 비교군에서 구한 이음새 주변의 공통 픽셀 쌍에서 잰 8비트 채널 평균 절대차다. 실제 구조물의 경계도 점수에 영향을 줄 수 있어서 확대 화면을 함께 확인한다.
- 전체 벽시계 시간에는 모델 로딩과 깊이 추정, 3DGS, 투어·PLY·뷰어 내보내기가 포함된다. 파노라마 샘플링 시간에는 VAE와 프롬프트 인코딩, 디코딩이 들어간다. Indigo Lane은 19→40, Tea Terraces는 40→19 순으로 같은 GPU에서 각 조건을 한 번 실행했다.

## KCLOUD 재현

### 새 체크아웃에서 12·6스텝 생성

[제출 README의 KCLOUD 환경 설정](../../README.md#reproduce-on-kcloud)을 적용한 뒤 `submission`에서 실행한다. 두 조건은 같은 원본 텍스트·시드·카메라 파일을 사용한다. 6스텝은 이 디렉터리의 [팀 학습 가중치](weights/SHA256SUMS)를 읽는다.

```bash
submission="$PWD"
study="$submission/experiments/fast_gen"
sdxl="$submission/models/SDXL"
depth="$submission/models/DA2-small"
work="$(mktemp -d)"
export PYTHONPATH="$submission:$submission/src:$study"

(cd "$study/weights" && sha256sum -c SHA256SUMS)
scenes=(--scene ghibli-tea-valley --scene anime-indigo-lane --scene meadow)
inputs=(--source "$submission" --input "$submission/inputs/unified-scene.json"
        --sdxl "$sdxl" --depth "$depth")

python "$study/run.py" "${inputs[@]}" "${scenes[@]}" \
  --steps 12 --record-latents --output "$work/karras12"

python "$study/run.py" "${inputs[@]}" "${scenes[@]}" \
  --steps 6 --teacher-indices 0 2 6 8 12 17 --record-latents --masked-restart \
  --adapter "$study/weights/six-step-mse-rgb.safetensors" --roi-mode learned-crop \
  --roi-weights "$study/weights/roi-error-predictor.safetensors" --output "$work/learned-crop"

for method in karras12 learned-crop; do
  steps=12
  if [ "$method" = learned-crop ]; then steps=6; fi
  for scene in ghibli-tea-valley anime-indigo-lane meadow; do
    python "$submission/render_candidate_tour.py" --scene "$scene" \
      --input "$submission/inputs/candidate-tour.json" \
      --world "$work/$method/$scene/$steps/$scene/world.npz" \
      --output "$work/forward/$method/$scene"
  done
done
```

각 생성 폴더에 파노라마, `world.npz`, `scene.ply`, `viewer.html`, 97프레임 MP4와 실제 스케줄 기록이 남는다. `forward`에는 289프레임 MP4와 카메라·지원율 기록이 저장된다. CUDA 사전 로드가 필요한 KCLOUD 설정은 `run.py`에 기존 부트스트랩 경로를 `--cuda-bootstrap`으로 전달하고, 전진 렌더는 `python "$bootstrap" "$submission/render_candidate_tour.py" ...`로 실행한다. [검증 비교와 예상 해시](results/error-roi/demo/summary.json)

### 배포 소스의 KCLOUD 재현 검증

2026-12-04에 원격 커밋 `b19df14`에서 만든 소스·데이터 ZIP을 추출해 KCLOUD에서 실행했다. 처음부터 생성한 Tea Terraces, Indigo Lane, Alpine Pasture의 25스텝·12스텝·6스텝 **9건**이 기존 앵커, 파노라마, 3DGS SHA-256과 같았다. 97프레임 벤치마크와 289프레임 전진 투어의 자세도 일치했고, MP4 **18개**는 바이트 단위로 일치했다. 20 GB GRID A100D-20C의 최대 사용량은 **16.23 GiB**였다. 검증은 제공된 팀 학습 가중치로 추론과 렌더를 재실행했다. 원본 로그는 KCLOUD의 `/root/creativegen-fast-gen.keAeG6/reproduce-fast-gen.DEsOGI`에 있다. [검증 결과와 산출물 해시](results/reproduction/reproducibility.json) · [검증한 소스·입력 해시](results/reproduction/source-files.sha256)

### Wider-motion 30-to-6

최종 wider-motion 설정은 2,048 × 1,024 원통 캔버스에서 세 타일을 공유합니다. 먼 영역의 strength가 1.0이므로 기본 참조는 공유 업데이트 30회와 파노라마 U-Net 90회입니다. 6스텝의 타일 호출은 18회입니다. 앵커 생성과 장면별 가림 채움은 별도로 계측합니다. [캔버스와 카메라 설계](../../../docs/wider-motion.md)

| 조건 | 공유 파노라마 경로 |
| --- | --- |
| Native 30 | SDXL Base 30회와 장면별 최종 wider-motion 설정 |
| Karras 6 | 같은 시작·마지막 sigma를 쓰는 무학습 Euler Karras 6회 |
| Transferred masked Euler 6 | 기존 평면 캔버스에서 학습한 19스텝 교사 LoRA와 전체 편집 영역 마지막 재확산 |
| 30-to-6 distilled | Karras 6과 동일한 시간표에 원통 캔버스 30스텝 교사로 학습한 LoRA |

[KCLOUD 기본 환경](../../README.md#reproduce-on-kcloud)을 설정한 `submission` 폴더에서 실행합니다. 동봉한 체크포인트로 네 조건과 같은 카메라에서의 수치 및 영상을 재현합니다. 비교 영상과 스틸의 열 순서는 표와 같습니다.

```bash
submission="$PWD"
study="$submission/experiments/fast_gen"
sdxl="$submission/models/SDXL"
depth="$submission/models/DA2-small"
work="$(mktemp -d)"
export PYTHONPATH="$study:$submission:$submission/src"

(cd "$study/weights" && sha256sum -c SHA256SUMS)
python "$study/replay_wider_motion.py" --sdxl "$sdxl" --depth "$depth" \
  --output "$work/wider"
python "$study/compare_wider_motion.py" --runs "$work/wider" --output "$work/compared" \
  --published-media "$submission/../docs/media/wider-motion" --revision 896cdc70e9481a4270d3f716410de32210d97ebe
```

체크포인트부터 재생성할 때는 같은 환경에서 아래 순서로 실행합니다. 교사 캐시에는 팀이 작성한 [학습 32개·개발 8개 프롬프트와 시드](distillation_inputs.json)를 사용합니다. 제출 장면 세 개는 보존한 평가 입력입니다. 각 6스텝 학생은 자기 이전 상태에서 Euler 업데이트를 계속하고 30스텝 교사의 최종 편집 latent와 다중 스케일 RGB를 맞춥니다. 학습에서는 RGB 역전파 때 U-Net을 CPU에 두고 VAE 타일을 한 번에 하나씩 재계산합니다. 이어서 U-Net을 GPU로 복원해 각 스텝의 타일별 그래디언트를 계산합니다. 추론은 동일한 6스텝을 그대로 실행합니다. [교사 캐시 코드](cache_wider_teacher.py) · [증류 코드](train_wider_six.py)

```bash
python "$study/cache_wider_teacher.py" --manifest "$study/distillation_inputs.json" \
  --settings "$submission/inputs/unified-scene.json" \
  --canvas "$submission/inputs/canvas/cyl-3x1-tall-s1-shape.json" \
  --sdxl "$sdxl" --output "$work/teacher"
for updates in 1 10 25; do
  python "$study/train_wider_six.py" --sdxl "$sdxl" --cache "$work/teacher" \
    --manifest "$study/distillation_inputs.json" --settings "$submission/inputs/unified-scene.json" \
    --output "$work/training" --stop-after "$updates"
done
```

새로 학습한 가중치로 추론할 때 `replay_wider_motion.py`에 `--distilled-adapter "$work/training/adapter.safetensors"`를 전달합니다. KCLOUD CUDA 부트스트랩이 필요한 환경에서는 재현 런처에 `--cuda-bootstrap`을 넘기고, 캐시·학습·비교는 `python "$bootstrap" "$study/<script>.py" ...`로 실행합니다.

그래프는 Matplotlib 3.10.8로 생성했습니다. 같은 수치에서 그림을 만들려면 아래 명령을 사용합니다. [교사 캐시](results/wider-motion/teacher-cache.json) · [최종 학습 수치](results/wider-motion/training.json) · [학습 그래프](results/wider-motion/distillation-training.png)

```bash
python "$study/plot_wider_motion.py" --summary "$work/compared/summary.json" \
  --training "$study/results/wider-motion/training.json" --output "$work/figures"
```

#### KCLOUD 비교 결과

세 장면의 새 30→6 LoRA는 무학습 Karras 6 대비 편집 PSNR이 평균 21.64 → 22.81 dB였다. 원래 30스텝 대비 월드 생성과 가림 채움은 평균 174.50 → 149.71초였다. 30스텝 생성 장면을 참조한 정면 깊이 오차는 평균 25.15%였다. Wider-motion 품질 기준으로 30스텝을 사용한다. [세 장면의 원본 지표](results/wider-motion/summary.json) · [품질 그래프](results/wider-motion/fidelity.png) · [커버리지·시간 그래프](results/wider-motion/coverage-and-speed.png) · [장면별 확대와 판단 근거](RESEARCH.md#wider-motion-306-최종-비교)

#### Wider-motion LCM-LoRA

팀이 학습한 별도 6스텝 LoRA로 DDIM 교사 쌍, CFG 증류와 LCM 다단계 추론을 검증할 수 있습니다. 위 네 조건을 재현한 뒤 같은 작업 경로에 LCM 실행을 추가합니다. [학습 기록](results/wider-motion/lcm/training.json) · [LCM을 포함한 다섯 조건](results/wider-motion/lcm/summary.json) · [화질·시간 비교](RESEARCH.md#wider-motion-lcm-lora-재현)

```bash
python "$study/replay_wider_motion.py" --sdxl "$sdxl" --depth "$depth" \
  --case lcm6 --output "$work/wider"
python "$study/compare_wider_motion.py" --runs "$work/wider" --output "$work/compared-lcm" \
  --published-media "$submission/../docs/media/wider-motion" \
  --lcm-training "$study/results/wider-motion/lcm/training.json" \
  --revision 99a558075a922341eecb5ff0bb84f301fd89c17d
python "$study/plot_wider_motion.py" --summary "$work/compared-lcm/summary.json" \
  --lcm-training "$study/results/wider-motion/lcm/training.json" --output "$work/lcm-figures"
```

LCM의 편집 PSNR은 평균 16.64 dB, 정면 깊이 오차는 44.55%였습니다. 세 장면에서 Native 30을 품질 기준으로 선정했습니다. [동일 카메라의 Indigo Lane 3DGS 렌더](results/wider-motion/lcm/anime-indigo-lane/matched-views.jpg) · [수치와 그래프](results/wider-motion/lcm/fidelity.png)

체크포인트를 재학습할 때는 동일한 `$work/teacher`에서 아래 순서로 실행합니다. 새 가중치는 `replay_wider_motion.py`의 `--lcm-adapter`에 지정하고 비교의 `--lcm-training`에도 방금 계산한 학습 기록을 전달합니다.

```bash
for updates in 1 10 25; do
  python "$study/train_wider_lcm.py" --sdxl "$sdxl" --cache "$work/teacher" \
    --manifest "$study/distillation_inputs.json" --settings "$submission/inputs/unified-scene.json" \
    --output "$work/lcm-training" --stop-after "$updates"
done
```

### 학습 입력과 출처

- 앵커·확장 텍스트·카메라 키프레임은 팀 입력에 포함된다. 정면 시드 `483112`와 파노라마 시드 `483123`를 세 데모에 적용했다. 제출본의 표본 선택 기록은 다섯 독립 빌드 및 네 공유 빌드를 설명한다. [원본 프롬프트·시드](../../inputs/unified-scene.json) · [전진 경로](../../inputs/candidate-tour.json) · [제출 표본 선택](../../evidence/unified/selection.json)
- 6스텝 LoRA는 팀 장면 32개를 학습하고 8개를 개발에 사용했다. 오차 예측기는 별도 학습 4계열 16개로 학습했다. Codex를 코드 작성과 텍스트 프롬프트 초안에 사용했다. RGB와 교사 latent는 SDXL Base로 생성했다. [LoRA 입력과 출처](distillation_inputs.json) · [오차 예측 입력](residual_train_inputs.json) · [픽셀·latent 감독](train_six_steps.py) · [오차 지도 학습](train_roi_policy.py)
- 잠금 분할은 새 4계열 8개다. 위의 세 데모는 기존 제출 입력이다. 가중치와 학습 로그는 기존 6스텝 MSE+RGB 25회 체크포인트와 개발에서 선택한 오차 예측기에 대응한다. [잠금 분할](rollout_holdout.json) · [LoRA 학습 기록](results/six-step/mse-rgb-training.json) · [오차 예측 학습 기록](results/error-roi/policy/training.json)
- SDXL Base 1.0과 DA2 Metric Outdoor Small의 리비전 및 파일 체크섬을 고정했다. 기존 6스텝은 팀이 학습한 LoRA와 오차 예측기를 쓰며, wider-motion 증류는 별도의 팀 LoRA를 사용한다. 입력·방법·모델의 출처는 제출 README와 연구 기록에 있다. [모델 다운로드·검증](../../models.py) · [제출 출처](../../README.md#sources) · [CreativeGen 안내](https://generative-models.kaist.ac.kr/creativegen/#important-notes)

### 기록된 KCLOUD ablation의 실행 순서

아래 실행층은 이미 생성한 KCLOUD 교사 캐시와 `runtime.sh`를 사용한다. 각 단계의 초기화, 기존 배치 경로, 학습 및 평가 결과를 연구 기록에 명시했다.

| 비교 | 실행 스크립트 | 단계 |
| --- | --- | --- |
| 6스텝 MSE와 RGB | [run_six_steps_kcloud.sh](run_six_steps_kcloud.sh) | `pilot` → `train` → `evaluate` |
| solver와 전체 마스크 재확산 | [run_solver_mask_kcloud.sh](run_solver_mask_kcloud.sh) | `pilot` → `evaluate` |
| 원해상도 디테일 | [run_masked_detail_kcloud.sh](run_masked_detail_kcloud.sh) | `train` → `evaluate` |
| 경량 잔차 | [run_residual_head_kcloud.sh](run_residual_head_kcloud.sh) | `train` → `evaluate` |
| 오차 예측 crop과 원래 데모 | [run_error_roi_kcloud.sh](run_error_roi_kcloud.sh) | `train` → `evaluate` → `demo` |

### 19·40스텝 초기 비교 재현

[제출본의 모델과 CUDA 설정](../../README.md#reproduce-on-kcloud)을 사용한다. 서버에서 검증된 SDXL Base, DA2 Metric Outdoor Small, GRID A100D-20C, PyTorch 2.6.0+cu124, Diffusers 0.36.0, gsplat 1.5.3, FFmpeg 7.0.2를 썼다. `study`는 이 디렉터리, `submission`은 제출 코드 디렉터리, `reference`는 제출본의 25스텝 재현 결과가 있는 디렉터리다.

```bash
export PYTHONPATH="$submission:$submission/src:${PYTHONPATH:-}"
python "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
  --cuda-bootstrap "$bootstrap" --output "$runs"
python "$bootstrap" "$study/compare.py" --runs "$runs" --source "$submission" \
  --reference "$reference" --depth "$depth" --output "$evidence" \
  --revision b3ee82c0f94499b1a2557aeabd71c466f5e2c323 \
  --scene anime-indigo-lane --scene ghibli-tea-valley
```

서버의 19·40스텝 씬과 실행 로그는 `/root/creativegen-fast-gen.keAeG6/sync_generation`에 있다. 참조 25스텝은 `/root/creativegen-final-validation.FjmkK4/results/shared`에 있다.

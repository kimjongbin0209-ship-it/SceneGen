# 인페인팅 개선 작업 계획

`jongbin/world`(b4be67c)에서 분기한 `joohyung/inpainting` 브랜치의 작업 범위다. 팀 방향에 따라 도시 규모(항구) 대신 **방 하나(주방·거실 등 실내)** 월드의 3D 오차를 줄이고 품질을 높이는 데 인페인팅이 기여하는 부분을 다룬다. 선행 파이프라인은 LucidDreamer식 "인페인팅 → 깊이 → 3D 리프팅"이고, WonderWorld·TripoSplat·Direct3D-V3를 참고한다.

## 현재 인페인팅과 관찰된 문제

- SDXL Base 4채널 `StableDiffusionXLInpaintPipeline` + 팀 LoRA/ControlNet, strength 0.70–0.72, CFG 5. 실제 U-Net 호출은 11–22회다.
- 이진 마스크를 NEAREST로 축소하고, 생성 뒤 마스크 밖을 원본으로 하드 복사한다(`np.where(edit, raw, keep)`).
- 같은 호출이 7개 이상 파일에 흩어져 있다.
- 실험 4의 문제: 카페 D3 회색 입면과 보도 접합(이격 6.6 px), 항구 수면 줄무늬, 건물 윤곽 잔존, 가림 해제 재현율과 오편집의 트레이드오프, 다중 시점 일관성.

## 과제 규칙 점검 (CreativeGen)

| 후보 | 허용 여부 |
|---|---|
| SDXL Base + 팀이 학습한 LoRA/ControlNet | 허용 |
| `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` 등 SDXL 파생 인페인팅 가중치 | **불가** (다른 사전학습 생성 가중치) |
| LaMa 등 학습된 인페인터, 학습된 업스케일러 | **불가** (생성 모델을 도구로 사용) |
| `cv2.inpaint`(Telea/NS), 포아송 블렌딩 | 허용 (고전적 수치 연산, 파이프라인 내부에서 자동 수행) |
| DA3, DA2 깊이 추정 | 허용 (비생성 지각 모델) |
| Replica RGB-D로 파인튜닝·평가 | 학습·내부 평가에만 사용. 추론 입력으로 쓰지 않는다 |

## 단계

1. **공통 모듈** — `reconstruction/inpaint.py`. 기본 `InpaintConfig()`는 기존 호출과 같은 인자를 파이프라인에 넘긴다. `completion.generate`, `lora.run_inpaint`가 이를 사용한다. 항구·Hypersim 스크립트는 GPU에서 기존 출력과 같은지 확인한 뒤 옮긴다.
2. **벤치마크** — `reconstruction/inpaint_bench.py`. Replica 시점 쌍에서 같은 가이드·마스크·프롬프트·시드로 조건만 바꿔 비교한다. 지표: 편집 RGB MAE/PSNR, 접합부(마스크 안쪽 8 px) RGB MAE, 경계 ±2 px 그래디언트 오차(눈에 보이는 이음선), 보존 영역 RGB MAE, 정답 깊이가 있으면 편집·접합 깊이 MAE. 조건 선택은 **dev(office3, office4)** 에서 하고, test(Apartment-0, Hotel-0)는 선택이 끝난 뒤 한 번만 본다.
3. **조건 비교** (한 번에 한 변수)
   - `blend`: `none`(기존 평가) / `hard`(기존 월드 파이프라인) / `poisson`(경계에서 고정 픽셀과 이어지게 하는 그래디언트 합성)
   - `dilate_px`: SDXL이 다시 그리는 영역을 넓혀 경계 문맥을 주고, 결과는 원래 마스크 안에만 반영
   - `fill`: strength < 1에서 맵 렌더 색이 남는 문제(회색 입면 가설)를 Telea/NS 초기화로 대조
   - `strength`: 0.70 / 0.85 / 1.0 (U-Net 호출 수가 달라지므로 시간도 함께 보고)
   - 이후 후보: RePaint식 재노이즈 반복, ControlNet 조건 강도, 가림 해제 쌍으로 LoRA 재학습, 다중 시점 노이즈 공유
4. **월드 적용** — 최적 조건을 실내 방 월드에 적용하고, 보류 시점의 커버리지·깊이 오차·신규 가림·왕복 렌더로 확인한다. 20 GB 단일 vGPU 피크를 기록한다.

## KCLOUD 실행

접속과 운영 방식은 `AIC313-Project-CreativeGen/docs/KCLOUD_SETUP.md`를 따른다. 이 저장소는 원격 `~/worldgen`, 환경 `~/worldgen-env`를 쓴다.

~~~sh
scripts/kcloud_sync.sh push
ssh kcloud 'cd ~/worldgen && bash scripts/setup_kcloud_env.sh'   # 최초 1회
ssh kcloud
tmux new -s wg
cd ~/worldgen && source ~/models/paths.env && E=~/worldgen-env/bin/python
R=runs/experiment-04/replica-lora
$E -m reconstruction.lora_replica_fetch $R
$E -m reconstruction.lora_pairs $R/data $R/replica-scenes.json --da3 "$DA3_DIR" --output $R/pairs
$E -m reconstruction.inpaint_bench $R/pairs --split dev --sdxl "$SDXL_DIR" \
  --arms base hard poisson dilate8-poisson telea-poisson s085-poisson --output runs/inpainting/dev-sweep
~~~

`--test-plans`를 생략하면 train/dev 쌍만 만든다. test 쌍에는 실험 3의 ReplicaMultiAgent 자료(`--test-data`)가 필요하다.

## 1차 결과: dev 24쌍, 시드 378041 (2026-11-24)

SDXL Base만 사용했다(LoRA 없음). 512×384에서 22회 U-Net 호출(시작 시점 652). 리팩터링한 기본 호출은 기존 호출과 3쌍에서 비트 단위로 같았다. 장치 피크는 7.97 GB였다. 괄호 안은 `base` 대비 개선된 쌍 수다. [요약](evidence/dev-sweep-summary.md)

| 조건 | 편집 RGB MAE ↓ | 편집 PSNR ↑ | 접합부 MAE ↓ | 경계 그래디언트 오차 ↓ | s/장 |
|---|---:|---:|---:|---:|---:|
| base | 0.2498 | 10.03 | 0.2440 | 0.3962 | 5.76 |
| hard | 0.2498 | 10.03 | 0.2440 | 0.4610 | 5.44 |
| poisson | 0.2036 (21/24) | 11.82 (23/24) | 0.1848 (22/24) | 0.2286 (24/24) | 5.62 |
| dilate8-poisson | 0.2048 (20/24) | 11.66 (22/24) | 0.1871 (22/24) | 0.2193 (24/24) | 5.57 |
| telea-poisson | **0.1896** (19/24) | 11.46 (20/24) | **0.1680** (22/24) | **0.1550** (24/24) | 6.04 |
| s085-poisson | 0.2221 (16/24) | 10.89 (16/24) | 0.1916 (22/24) | 0.2388 (24/24) | 6.71 |
| s100-poisson | 0.2589 (10/24) | 9.54 (11/24) | 0.1944 (16/24) | 0.2383 (23/24) | 7.89 |

![dev 4쌍: 가이드와 마스크(빨강), 조건별 결과, 보류 목표](evidence/dev-sweep-sheet.jpg)

- **흰 얼룩의 원인.** 가이드의 미관측 영역은 흰색이다. strength 0.70에서는 이 색이 초기 latent에 남아 `base`/`hard`에 큰 흰 덩어리가 생긴다. 카페 D3의 회색 입면과 같은 기제로 보인다. Telea 초기화가 이를 가장 크게 줄였다.
- **포아송 합성**은 경계 그래디언트 오차를 24/24쌍에서 줄였다. 다만 큰 마스크에서는 경계 색이 안쪽으로 번져 흐릿해지고, Telea는 방사형 줄무늬를 남긴다. MAE·PSNR은 흐린 결과에 유리하므로 시각 확인을 함께 한다.
- **strength 1.0**은 의자·가구 같은 새 내용을 선명하게 만들지만 목표와 어긋나 RGB 지표가 나빠졌다. 경계 확장(8 px)은 효과가 거의 없었다.

다음 비교: Telea 초기화 + strength 0.85/1.0 + 포아송, 큰 마스크에서 포아송 대신 경계 띠만 합성, 팀 LoRA 적용 조건, 시드 2개. test는 조건을 고정한 뒤 실행한다.

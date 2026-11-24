# 인페인팅 개선 작업 계획

`jongbin/world`(b4be67c)에서 분기한 `joohyung/inpainting` 브랜치의 작업 범위다. 팀 방향에 따라 도시 규모(항구) 대신 **방 하나(주방·거실 등 실내)** 월드의 3D 오차를 줄이고 품질을 높이는 데 인페인팅이 기여하는 부분을 다룬다. 선행 파이프라인은 LucidDreamer식 "인페인팅 → 깊이 → 3D 리프팅"이고, WonderWorld·TripoSplat·Direct3D-V3를 참고한다.

## 요약 (2026-11-24 기준)

- **문제의 성격.** 편집 영역 중 dev는 17%, test는 49%가 기준 뷰에 이미 보였던 표면이다. 이 부분은 "꺼내기" 문제다. 나머지는 가려졌거나 시야 밖이라 "생성" 문제다. 기존 파이프라인은 둘을 구분하지 않고 SDXL에 맡겼다.
- **개선 레시피**(모두 규칙 허용 범위):
  1. 하드 복사 대신 포아송 합성
  2. Telea 초기화
  3. 재투영 신뢰 마스크를 침식하지 않고 opening으로 정리해, 꺼낼 수 있는 픽셀을 잠금
- **정정: 시드 선택은 레시피에서 뺀다.** 아래 표의 "+select"는 보존 픽셀에서 **정답 목표 깊이**와 비교해 시드를 골랐다. 추론 시점에 쓸 수 있는 신호(기준 뷰 깊이를 목표로 재투영한 깊이, 월드에서는 렌더 깊이)로 바꾸면 4개 중 선택해도 개선이 없었다(생성 깊이 +0.9pp, 10/24쌍). "+select" 행은 오라클에 가까운 상한으로만 읽는다. [표](evidence/dev-e0o3-select-reproj.md) 오차를 편집 경계 24 px 안의 보존 픽셀에서만 재는 국소 신호로도 효과가 없었다(생성 깊이 +0.4pp, 11/24). [표](evidence/dev-e0o3-select-band.md)
- **test 결과**(1회, 8쌍, 기존 호출 → 레시피 1–3, 시드 2개 평균): 경계 그래디언트 오차 0.287 → 0.140(자기 마스크 기준), 접합 깊이 오차 34.2% → 12.9%, seen 깊이 오차 31.3% → 14.7%, 생성 영역 깊이 ±10% 비율 8% → 34%.
- **dev 최종 조합**(레시피 + 재학습 LoRA, 시드 2개 평균, [표](evidence/dev-e0o3-lora-regions.md)): 기존 호출 대비 접합 깊이 −5.8pp, seen 깊이 −9.3pp, 생성 깊이 −7.8pp, 경계 −0.19. 모두 구간이 0을 포함하지 않는다. LoRA는 RGB와 경계를 더 낫게 하지만 깊이는 거의 바꾸지 않는다.
- **월드와 비슷한 조건에서의 최종 비교**(dev, 센서 깊이 없는 가이드 + 재학습 LoRA, 시드 2개, 21쌍): 현재 월드 방식(침식 6 px + nearest-hard)과 제안 레시피(opening 3 px + telea-poisson)를 비교했다. 제안 레시피에서 접합 깊이 16.4% → 15.3%(15/21), seen 깊이 13.4% → 10.0%(19/21), 생성 깊이 17.8% → 16.9%(16/21)로 모두 유의하게 줄었다. RGB는 같고 선명도는 0.70 → 0.85로 올랐다. 자기 마스크 경계 오차는 +0.041로 나빠진다(회복한 마스크의 경계가 더 들쭉날쭉하다). [현재](evidence/dev-ws-current-regions.md) · [제안](evidence/dev-ws-proposed-regions.md)
- **효과가 없었던 것**: 경계 확장 8 px, strength 0.85/1.0(나쁨)과 0.55/0.40(흐려질 뿐 깊이는 그대로), push-pull·하이브리드 초기화, 방 평면 확장, CFG 3.0/7.5, 추론 시점 신호로 하는 시드 선택.
- **월드 수준(자작 침실, 2026-11-24)**: 팀 최종 실내 월드에서 기존 호출과 레시피를 비교했다. 기존 호출은 실험 3 기록을 지표 단위까지 그대로 재현했다. 포아송 합성을 넣으면 커버리지가 77.15%에서 78.37%로 올랐고 잃은 광선이 15,108개에서 0개로 줄었다. 하지만 이것은 생성 품질의 개선이 아니라 경로가 바뀐 결과다. S2가 바로 채택되면서, 덮인 광선을 잃게 만들던 S4가 만들어지지 않았다. 새로 덮은 광선은 2,105개에서 약 360개로 줄었고, 보호 영역 깊이는 초기 월드와 같다. 장면 1개·시드 1개라 월드 수준 개선은 입증하지 못했다. Telea 초기화는 이 파이프라인에서 지도의 평면 색 가이드를 덮어써 없는 물체를 만들었으므로 쓰지 않는다. [표](evidence/bedroom-world.md)
- **남은 것**: 침실에서 시드를 바꿔 경로 효과를 걷어낸 비교, 시야 밖이 넓은 시점의 생성 품질.

![dev 4쌍: 기존 호출, 현재 월드 방식, 레시피, 레시피+LoRA, 보류 목표(시드 378041)](evidence/dev-final-sheet.jpg)

2–3행의 의자·테이블은 기준 뷰에 보였던 표면이다. 레시피는 이를 재투영으로 되찾는다. 4행의 의자와 파란 벽은 기준 뷰에 없던 것이라 어떤 조건도 만들어 내지 못한다. 이것이 "꺼내기"와 "생성"의 차이다.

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

영역별 재채점, 회복 가이드, test 실행(2차 결과 재현):

~~~sh
I=runs/inpainting; T=docs/experiment-03/replica
# 편집 픽셀을 seen/occluded/outside로 라벨링(목표 깊이 PNG를 자동으로 받는다)하고 스윕을 영역별로 다시 채점
$E -m reconstruction.inpaint_visibility $R/pairs $R/data --split dev --output $I/dev-visibility
$E -m reconstruction.inpaint_visibility $R/pairs $R/data --split dev --sweep $I/dev-sweep \
  --labels-from $I/dev-visibility --da3 "$DA3_DIR" --output $I/dev-regions
# 회복 가이드: 침식 없이 3 px opening
$E -m reconstruction.lora_pairs $R/data $R/replica-scenes.json --da3 "$DA3_DIR" --splits dev \
  --erode-px 0 --open-px 3 --output $I/pairs-e0o3
# test: 프레임만 범위 읽기로 받고(약 40 MB), test 쌍만 만든다
for s in apartment hotel; do $E -m reconstruction.replica_source fetch $T/$s-plan.json $I/replica-test; done
$E -m reconstruction.lora_pairs $R/data $R/replica-scenes.json --da3 "$DA3_DIR" --splits \
  --test-data $I/replica-test --test-plans $T/apartment-plan.json $T/hotel-plan.json --output $I/pairs-test-erode6
$E -m reconstruction.inpaint_visibility $I/pairs-test-erode6 $R/data --split test --test-data $I/replica-test \
  --test-plans $T/apartment-plan.json $T/hotel-plan.json --sweep $I/test-base --da3 "$DA3_DIR" --output $I/test-regions
~~~

DA3와 SDXL을 같은 vGPU에서 동시에 돌리면 `CUDA error: unspecified launch failure`가 났다. GPU 작업은 한 번에 하나씩 돌린다.

월드 수준 비교는 `python -m reconstruction.replica_completion DATA PLAN --inpaint telea-poisson ...`로 할 수 있다. 플래그를 빼면 실험 3과 같은 호출이다. KCLOUD의 Python 3.12 + torch 2.6 환경에는 gsplat 1.5.3 사전 빌드 휠이 없고 nvcc도 없어서, 이번에는 돌리지 못했다.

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

## 2차: 편집 영역을 "본 곳"과 "못 본 곳"으로 나눠 다시 채점 (2026-11-24)

인페인팅이 "아는 정보를 꺼내는" 문제인지 "모르는 정보를 만드는" 문제인지 분리하기 위해, 정답 목표 깊이로 편집 픽셀을 나눴다(`reconstruction/inpaint_visibility.py`, 평가 전용).

- **seen**: 그 표면이 기준 뷰에 보였다. 색 정보가 있는데 가이드가 버린 곳(DA3 오차, 스플랫 틈, 13 px 침식). 목표와의 RGB·깊이 오차가 공정한 지표다.
- **occluded**: 기준 뷰 시야 안이지만 더 가까운 물체에 가려졌다(진짜 가림 해제).
- **outside**: 기준 뷰 시야 밖(아웃페인팅).

dev 24쌍 평균 편집 픽셀 비율은 **seen 16.6%, occluded 35.6%, outside 46.2%**, 깊이 없음 1.6%다. 즉 편집의 80% 이상은 정답이 하나로 정해지지 않는 생성 문제이고, 그 영역의 RGB 오차는 흐린 결과에 유리하다. 그래서 생성 영역은 RGB 대신 다음으로 본다.
- 선명도 비(목표 대비 라플라시안)
- **DA3 깊이 상대 오차**: 결과 이미지에 DA3를 돌리고, 보존 픽셀에서 정답 깊이에 scale/offset을 맞춘 뒤 각 영역에서 잰다. 3DGS 융합이 물려받는 3D 오차다. 실제 목표 프레임에 같은 절차를 쓰면 바닥값은 2.7–2.9%다.

![dev 4쌍: 가이드, 편집 영역 분류(초록 seen, 주황 occluded, 자홍 outside), 목표](evidence/dev-region-labels.jpg)

편집 마스크는 프레임 가장자리의 시야 밖 띠와 물체 윤곽을 따라가는 얇은 시차 띠가 대부분이다. seen도 대부분 침식으로 잘린 얇은 띠다.

### 결과 (dev 24쌍; base·hard·poisson은 시드 1개, 나머지는 시드 2개 평균)

[표 원본](evidence/dev-regions.md) · [초기화 비교 그림](evidence/dev-fill-init.jpg)

| 조건 | seen RGB MAE ↓ | 생성 RGB MAE | 생성 선명도 비 | 경계 그래디언트 오차 ↓ | 접합 깊이 오차 ↓ | seen 깊이 오차 ↓ | 생성 깊이 오차 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (기존) | 0.242 | 0.248 | 1.03 | 0.396 | 20.6% | 19.6% | 24.7% |
| hard | 0.242 | 0.248 | 1.15 | 0.461 | 21.8% | 19.8% | 26.9% |
| poisson | 0.203 | 0.199 | 0.98 | 0.229 | 18.5% | 15.8% | 22.9% |
| s100-poisson | 0.228 | 0.244 | 2.66 | 0.238 | 18.1% | 15.3% | 22.3% |
| pyramid-poisson | 0.189 | 0.187 | 0.69 | 0.172 | 17.4% | 13.5% | 20.8% |
| telea-s085-poisson | 0.206 | 0.201 | 1.51 | 0.171 | 16.9% | 14.4% | 19.2% |
| telea-poisson | 0.196 | 0.183 | 0.91 | 0.155 | 16.1% | 12.7% | 19.0% |
| telea-poisson, 시드 2개 중 선택 | 0.191 | 0.182 | 0.89 | 0.155 | 15.6% | 12.0% | 18.3% |
| telea-s085-poisson, 시드 2개 중 선택 | 0.205 | 0.203 | 1.73 | 0.173 | 15.9% | 13.1% | 17.0% |
| 실제 목표 프레임(바닥값) | 0 | 0 | 1 | 0 | 1.9% | 2.7% | 2.9% |

깊이 오차는 상대 MAE다. "시드 선택"은 시드마다 결과의 DA3 깊이가 **보존 픽셀**에서 얼마나 맞는지 보고 낮은 쪽을 고른다. 이 표의 선택은 비교 대상으로 정답 목표 깊이를 썼다. 추론 시점 신호로는 효과가 없었다(요약의 정정 참고).

짝 비교(24쌍, 부트스트랩 95% 구간):
- **telea-poisson vs base**: 모든 지표에서 개선. 경계 그래디언트 오차 −0.24(24/24쌍), seen 깊이 −6.8pp(18/24), 생성 깊이 −5.8pp(15/24). 구간은 모두 0을 포함하지 않는다.
- **telea vs pyramid 초기화**: RGB는 비슷하다. pyramid는 흐리고(선명도 0.69) 생성 깊이가 1.8pp 나쁘다(17/24).
- **시드 선택(2개, 정답 깊이 기준)**: 작지만 일관된 개선. 접합 깊이 −0.5pp(18/24), 생성 깊이 −0.7pp(18/24). 추론 시점 신호로는 재현되지 않았다.
- **strength 0.85**: 선택과 함께 쓰면 생성 깊이는 가장 낮지만, RGB와 경계는 나빠진다(경계 3/24쌍만 개선). 아직 결론을 내지 않는다.

### 정보 되찾기: 재투영 침식 줄이기

가이드를 만들 때 신뢰 마스크를 13 px 원판으로 침식하는데, 이것이 seen 픽셀을 버리는 주원인이다(`lora_pairs --erode-px`, 기본 6은 기존과 같다). 침식을 줄인 가이드를 **원래 마스크의 영역**에서 채점했다(telea-poisson).

| 침식 | seen 중 재투영으로 잠김 | occluded 중 잠김 | seen RGB | seen 깊이 오차 | 생성 깊이 오차 | 접합 깊이 오차 |
|---|---:|---:|---:|---:|---:|---:|
| 6 px (기존) | 0% | 0% | 0.196 | 12.7% | 19.0% | 16.1% |
| 2 px | 43% | 37% | 0.185 | 11.1% | 17.7% | 14.9% |
| 0 px | 67% | 54% | **0.179** | **8.8%** | **16.8%** | **14.3%** |

침식 0 px는 telea-poisson 대비 seen 깊이 −3.9pp(20/24쌍), 접합 깊이 −1.8pp(21/24), 생성 깊이 −2.2pp(17/24), seen RGB −0.017(17/24)로 모두 유의하게 좋아졌다. occluded로 분류된 픽셀이 잠겨도 손해가 없었는데, 대부분 물체 윤곽의 얇은 띠라 기준 뷰 색이 실제로 맞기 때문으로 보인다. 대신 마스크 경계가 들쭉날쭉해져 경계 그래디언트 오차가 +0.064로 나빠졌다(1/24쌍만 개선, 각자 마스크의 경계에서 잰 값).

**해석.** 편집 영역의 약 1/6은 "꺼내기" 문제이고, 거기서 SDXL에 맡기는 것보다 재투영으로 잠그는 편이 RGB와 3D 모두 낫다. 나머지 5/6은 생성 문제이고, 여기서는 초기화(Telea)와 경계 합성(포아송)이 3D 오차를 줄였다.

### 월드 방식과 마스크 정리 (dev 추가)

- [표 원본: 월드 방식](evidence/dev-nearest-regions.md) · [opening 3 px](evidence/dev-e0o3-regions.md) · [침식 0 px](evidence/dev-erode0-all-regions.md) · [비교 그림](evidence/dev-recipe-sheet.jpg)
- **월드 방식(nearest-hard)**: 현재 마을·항구·Hypersim 스크립트는 가장 가까운 보존 색 + 19 px 가우시안으로 가이드를 채우고(`town_memory.guide_image`, `fill="nearest"`가 비트 단위로 같다) 하드 복사한다. dev에서 경계 그래디언트 오차는 0.223, 접합 깊이 18.2%, 생성 깊이 20.3%였다. **포아송 합성만 바꾸면**(nearest-poisson) 각각 0.157, 16.8%, 18.9%로 telea-poisson과 거의 같아진다. 월드 쪽의 첫 개선은 하드 복사를 포아송으로 바꾸는 것이다.
- **마스크 정리**: 침식 0 px 대신 3 px opening(`--erode-px 0 --open-px 3`)을 쓰면 seen의 65%를 여전히 잠그면서(침식 0은 67%) 자체 경계 오차가 0.220에서 0.211로 줄었다. seen 깊이는 9.6%, 생성 깊이는 17.6%다(시드 선택 시 17.1%).
- 원래 마스크 경계에서 잰 경계 오차는 회복 가이드들에서 모두 0.152로 같다. 그 띠가 전부 재투영 픽셀이라 SDXL이 관여하지 않기 때문이다. 그래서 회복 가이드의 이음선은 각자 마스크 경계에서 잰 값으로 본다.

### test에서 볼 조건 (dev 결과로 고정, test 실행 전에 기록)

Apartment-0·Hotel-0 8쌍, 시드 378041·378042, 각 조건 1회.
1. `base` (기존 호출), 기존 가이드(침식 6 px)
2. `nearest-hard` (현재 월드 방식), 기존 가이드
3. `telea-poisson`, 기존 가이드
4. `telea-poisson`, 회복 가이드(침식 0 px + opening 3 px)

각각 시드 평균과 보존 깊이 일치로 고른 결과(+select, 정답 목표 깊이 기준)를 보고한다. 영역 라벨은 기존 가이드의 편집 마스크 기준이다.

## test 결과 (Apartment-0·Hotel-0 8쌍, 1회 실행)

위에서 고정한 4개 조건을 그대로 한 번 실행했다. test의 편집 픽셀은 **seen 48.6%, occluded 16.7%, outside 34.7%** 로, dev보다 "꺼내기" 비중이 훨씬 크다. 기준-목표 거리가 길어 13 px 침식에 잘리는 영역이 넓기 때문이다. [표 원본](evidence/test-regions.md), [회복 가이드](evidence/test-e0o3-regions.md)

| 조건 | seen RGB MAE ↓ | 생성 RGB MAE | 경계 그래디언트 오차 ↓ | 접합 깊이 오차 ↓ | seen 깊이 오차 ↓ | 생성 깊이 ±10% 비율 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| base (기존 호출) | 0.200 | 0.220 | 0.287 | 34.2% | 31.3% | 8.1% |
| nearest-hard (현재 월드) | 0.109 | 0.161 | 0.131 | 29.1% | 26.6% | 11.4% |
| telea-poisson | 0.090 | 0.167 | 0.070 | 25.4% | 24.3% | 20.0% |
| telea-poisson + 회복 가이드 | **0.052** | **0.152** | 0.140* | 12.9% | 14.7% | 34.4% |
| 위 + 시드 2개 중 선택(정답 깊이 기준, 오라클) | 0.053 | 0.151 | 0.140* | 9.0% | 11.1% | 41.4% |
| 실제 목표 프레임(바닥값) | 0 | 0 | 0 | 4.0% | 5.5% | 88.7% |

\* 회복 가이드는 자기 마스크 경계에서 잰 값이다. 원래 마스크 경계에서는 0.037인데, 그 띠는 재투영 픽셀이라 SDXL과 무관하다.

짝 비교(8쌍, 부트스트랩 95% 구간):
- **telea-poisson vs base**: seen RGB −0.110, 생성 RGB −0.053, 경계 −0.217(모두 8/8쌍), 생성 깊이 −16.8pp(8/8). 모두 유의하다.
- **telea-poisson vs 현재 월드 방식**: seen RGB −0.020(8/8), 경계 −0.061(8/8)은 유의하다. 접합·seen·생성 깊이는 6–7/8쌍에서 좋아졌지만 구간이 0을 포함한다. 생성 RGB는 비슷하다(3/8).
- **회복 가이드 vs 기존 가이드(telea-poisson)**: seen RGB −0.038(8/8), 접합 깊이 −12.6pp(8/8), seen 깊이 −9.6pp(8/8), 생성 깊이 −15.0pp(7/8). 자기 마스크 경계 오차는 +0.069(0/8)로 나빠진다.
- **시드 선택**(정답 깊이 기준)은 회복 가이드에서 접합 깊이를 12.9%에서 9.0%로, seen 깊이를 14.7%에서 11.1%로 낮췄다. 이후 dev에서 추론 시점 신호로는 효과가 없음을 확인했으므로 상한으로만 읽는다.

![test 4쌍: 가이드와 마스크, 현재 월드 방식, telea-poisson, 회복 가이드, 목표](evidence/test-sheet.jpg)

dev의 결론이 test에서도 같은 방향으로, 더 크게 나왔다. 2행처럼 시야 밖이 넓은 경우는 모든 조건이 잘못된 큰 평면을 만든다. 이 부분은 아직 생성 품질의 한계다.

### 결론과 월드 적용 제안

1. **포아송 합성**: 하드 복사 대신 쓴다(`blend="poisson"`). 현재 월드 방식에서 이것만 바꿔도 dev 경계 오차 0.223→0.157, test에서 telea와 합쳐 0.131→0.070이다. 계산은 장당 1초 미만 늘어난다.
2. **가이드 초기화**: Telea(또는 하이브리드)가 base의 흰·회색 덩어리를 없앤다. 월드의 nearest+blur는 이미 괜찮은 초기화라서 1번이 더 중요하다.
3. **"꺼낼 수 있는" 픽셀은 SDXL에 맡기지 않는다.** 재투영 신뢰 마스크를 침식하지 말고 opening으로 부스러기만 지운다. 3D 오차(접합·seen 깊이)가 가장 크게 줄어든 변화다. 월드의 `holes()`는 침식이 없으므로, 대응하는 일은 이전 키프레임 재투영(`keyframe_edit`)으로 되찾는 범위를 넓히는 것이다. 벤치마크 가이드는 기준 뷰의 DA3 깊이를 그 뷰의 센서 깊이로 보정해 재투영한다(실험 4의 쌍 설계). 그래서 센서 깊이 없이 DA3 미터 깊이를 그대로 재투영하는 가이드(`lora_pairs --no-sensor-depth`, 생성 월드와 같은 조건)로 다시 확인했다. 이 조건에서도 opening 3 px가 침식 6 px보다 seen 깊이 −2.7pp(17/21쌍, 유의), 접합 깊이 −1.0pp(12/21, 구간이 0에 걸침)로 나았다. 센서 보정 시의 −3.1pp와 비슷하다. 자기 경계 오차는 +0.074로 나빠진다. [침식 6](evidence/dev-nosensor-e6-regions.md) · [opening 3](evidence/dev-nosensor-e0o3-regions.md)
4. ~~시드 2개 이상을 뽑고 고른다.~~ 정답 깊이로 고를 때만 효과가 있었다. 렌더 깊이에 해당하는 재투영 깊이로 고르면 효과가 없어서 권하지 않는다. `reconstruction/inpaint_select.py`는 남겨 두지만, 더 나은 선택 신호를 찾기 전에는 쓰지 않는다.

## 3차: dev 추가 실험 (test 이후, test는 다시 보지 않음)

- **하이브리드 초기화**(경계 16 px 안은 Telea, 그 너머는 push-pull): Telea의 긴 줄무늬는 시각적으로 사라졌다. 하지만 지표는 나아지지 않았다. 기존 가이드에서 생성 RGB +0.011(9/24쌍만 개선), 회복 가이드에서 생성 깊이 +1.0pp(7/24)로 오히려 나빴다. Telea를 유지한다. [표](evidence/dev-hybrid-regions.md)
- **시드 수에 따른 선택 효과**(회복 가이드 + telea-poisson, 시드 4개, 정답 깊이 기준 선택). 비용은 N배다. [표](evidence/dev-e0o3-hybrid-regions.md) 같은 4개 시드를 재투영 깊이로 고르면 생성 깊이 18.8%, 접합 14.5%, seen 9.6%다. N=1(17.9%, 14.6%, 9.6%)과 유의한 차이가 없다. [표](evidence/dev-e0o3-select-reproj.md)

| 시드 수 N | 접합 깊이 오차 | seen 깊이 오차 | 생성 깊이 오차 | 생성 깊이 ±10% |
|---:|---:|---:|---:|---:|
| 1 (4개 평균) | 14.6% | 9.6% | 17.9% | 50.1% |
| 2 중 선택 | 14.1% | 9.2% | 17.1% | 51.5% |
| 4 중 선택 | 14.0% | 8.8% | 16.6% | 53.4% |
- **방 레이아웃 평면 확장**(`--plane-margin 6`, 회복 가이드): 가이드의 미관측 영역을 관측 패치에서 0.45 m만 연장하던 벽·바닥 평면 대신 방 전체로 연장한 평면 색으로 채웠다. 가이드 색 초기화(poisson)에서 모든 지표의 차이가 구간 안에서 0이었다(생성 깊이 −0.5pp, 11/24). 평면에 닿지 않는 배경 영역(예: 1행 왼쪽 아래 흰 영역)이 그대로 남기 때문이다. 같은 가이드에서도 Telea 초기화가 guide 색보다 생성 깊이 −2.6pp(16/24), 경계 −0.069(24/24)로 나았다. [표](evidence/dev-plane6-regions.md)

- **LoRA 재학습과의 조합**: 실험 4와 같은 방식(rank 8 어텐션 LoRA, 300스텝, 학습률 1e-4, 시드 378040)으로 Replica train 111쌍에 다시 학습했다. dev 노이즈 MSE는 0.192에서 0.169로 내려갔고 300스텝을 선택했다. 학습 피크는 8.0 GB, 학습 시간은 약 6분이다. 어댑터는 KCLOUD `runs/inpainting/lora-train/adapter`에 있고 git에는 넣지 않았다. dev 시드 2개 결과는 아래와 같다. [표](evidence/dev-lora-regions.md)
  - LoRA는 base를 크게 개선한다. 생성 깊이 −4.2pp(19/24), seen 깊이 −4.3pp(17/24), 경계 −0.065(23/24).
  - telea-poisson 위에 LoRA를 더하면 RGB와 경계는 유의하게 나아진다(생성 RGB −0.014, 24/24; 경계 −0.012, 23/24). 깊이는 −0.4~−0.9pp로 구간이 0을 포함한다. 선명도 비가 0.91에서 0.59로 떨어져, RGB 개선의 일부는 흐려진 결과다.
  - LoRA를 쓴 상태에서도 telea-poisson은 base 대비 경계 −0.188(24/24), seen 깊이 −3.4pp(19/24), 접합 깊이 −2.3pp(16/24)를 더한다. 두 방법은 서로 보완적이다.
  - 주의: dev 노이즈 MSE로 체크포인트를 고르고 같은 dev로 평가했다. 다만 최종 스텝이 선택되어, 고정 300스텝과 같다.

- **낮은 strength**(회복 가이드 + telea-poisson, 시드 2개): strength를 0.70에서 0.55, 0.40으로 낮추면 생성 RGB(−0.007/−0.010, 21–22/24쌍)와 경계(24/24)는 좋아진다. 대신 선명도 비가 0.98에서 0.77, 0.65로 떨어지고 깊이 지표는 차이가 없거나 조금 나빠진다(접합 깊이 +0.3pp). 높은 strength(0.85, 1.0)는 깊이와 RGB가 모두 나빴다. 0.70을 유지한다. [표](evidence/dev-e0o3-strength-regions.md)

- **CFG**(회복 가이드 + telea-poisson, 시드 2개): 3.0과 7.5는 5.0과 거의 같다. RGB·경계 차이는 ±0.002 수준이고, 깊이 차이는 모두 구간이 0을 포함한다. 5.0을 유지한다. [표](evidence/dev-e0o3-cfg-regions.md)

### 남은 과제

- **월드 수준 확인**: `replica_completion --inpaint telea-poisson`으로 실험 3의 방 월드(9개 입력, 보류 시점 4개)에서 커버리지·깊이 오차를 비교한다. gsplat이 설치된 환경이 필요하다.
- **월드 스크립트 이전**: 실내 Hypersim 월드(`hypersim_fusion generate`)에 `--blend poisson`을 추가했다. 기본값 `hard`는 기존 `np.where` 복사와 같은 식이고 단위 테스트로 확인했다. 따라서 기본 출력은 바뀌지 않는다. `generate`가 이미 있는 폴더를 건너뛰므로, 포아송 비교는 `runs/experiment-04/hypersim-fusion` 복사본에서 돌린다. 팀 LoRA·ControlNet과 Hypersim 프레임이 필요하다. 항구·창고 스크립트는 실내 방향 전환으로 손대지 않았다.
- **넓은 시야 밖 영역**: test 2행처럼 시야 밖이 넓으면 모든 조건이 잘못된 큰 평면을 만든다. 맵의 벽·바닥 깊이를 조건으로 주는 ControlNet(팀 `structural_control`)이나 카메라 경로 설계로 그런 시점을 줄이는 것이 다음 후보다.

## 월드 수준: 자작 침실 (2026-11-24)

팀의 실내 최종 월드인 자작 침실 9뷰(`reconstruction.completion`, SDXL Base만 사용, LoRA·ControlNet 없음)에서 인페인팅 조건만 바꿔 실행했다. 입력 번들의 manifest SHA-256은 팀 기록과 같고(`90b1cefd…`), 초기 월드도 실험 3과 같다(`f52a3056…`). 기존 호출(base)은 실험 3의 지표를 모두 그대로 재현했다. [표](evidence/bedroom-world.md)

- **경로가 결과를 정한다.** 포아송 합성을 쓴 두 조건에서는 S2가 바로 채택돼 채택 한도 3장이 S3에서 찼다. base에서는 S2가 `no_supported_new_gaussians`로 거부돼 S4(`M4-M5-2--30`)까지 갔다. 실험 3이 지적한 대로 이 S4가 E1·E2에서 덮인 광선 15,108개를 잃게 했다. 그래서 포아송 조건의 커버리지(78.37%)가 base(77.15%)보다 높다. 하지만 새로 덮은 광선은 2,105개에서 361·368개로 줄었고, 보호 영역 깊이 MAE는 초기 월드와 같은 3.73 cm다(base는 3.67 cm). 생성 품질이 좋아져 이긴 것이 아니라, 문제가 된 샷을 피했기 때문에 이긴 것이다.
- **S2가 채택된 이유(추정).** base는 합성 없이 SDXL 출력 전체를 DA3에 넣는다. 그러면 VAE를 거친 보존 영역도 함께 바뀐다. 포아송은 보존 영역을 가이드 그대로 두므로, 깊이 보정 기준이 되는 픽셀이 지도와 일치한다. 이 추정은 따로 검증하지 않았다.
- **Telea 초기화는 이 파이프라인에 맞지 않는다.** 여기서는 가이드가 구멍을 이미 지도 평면의 중앙값 색으로 채운다. Telea가 이 색을 주변 질감으로 덮어쓰면 SDXL이 S1·S2에 커튼·가구 같은 없는 물체를 그린다. Replica에서 Telea가 효과를 낸 것은 가이드의 빈 곳이 단색 덩어리였기 때문이다. 포아송만 쓴 조건에서는 이런 물체가 생기지 않았다. [기존 호출과 telea-poisson의 샷](evidence/bedroom-shots-base-vs-telea.jpg) · [poisson의 샷](evidence/bedroom-shots-poisson.jpg)
- **레시피의 "꺼낼 수 있는 픽셀 잠금"은 해당하지 않는다.** 이 파이프라인은 구멍을 지도 기하로 정하므로, 재투영 마스크를 침식하는 단계가 없다.
- **한계.** 장면 1개·시드 1개라 경로 효과와 생성 품질 효과를 분리하지 못했다. 시드를 바꾼 반복이 다음 단계다. `poisson` 조건은 결과를 보기 전에 추가하기로 정했다.

~~~sh
bash scripts/setup_kcloud_gsplat_env.sh && source ~/worldgen/runs/gsplat_activate.sh   # 최초 1회 / 매 세션
B=runs/experiment-02/bedroom-9view-input-check; O=runs/inpainting/bedroom
python -m reconstruction $B --model "$DA3_DIR" --output $O/initial
python -m reconstruction.completion $B --initial $O/initial/world-before.npz --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output $O/base
python -m reconstruction.completion $B --initial $O/initial/world-before.npz --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output $O/poisson --inpaint poisson
~~~

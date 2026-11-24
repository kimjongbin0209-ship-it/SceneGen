# 실험 4. SDXL 시점 쌍 검증과 자작 소도시 월드

[KCLOUD 포즈별 항구 생성과 깊이 방법 전체 대조](kcloud-placement-depth.md)

1536×864 SDXL 참조 두 장에서 DA2 깊이를 추정해 창고 월드를 만들었다. 두 카메라 사이의 걷기 경로를 렌더하고, 보호 시점 60개를 유지한 항구 통합본도 함께 제공한다. [3D 월드](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/native-references/world/viewer.html) · [실제 이동 영상](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/native-references/world/walk.mp4) · [융합 결과와 한계](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/native-references/world/README.md)

창고 모서리를 관측했던 D001·D087 근처에 보조 카메라 두 대를 배치하고, SDXL 참조를 512×288과 1280×720으로 다시 생성했다. 경계를 강조하고 첫 보조 뷰의 디테일을 유지하자 72개 가우시안을 삼각측량한 XYZ에 고정해 융합할 수 있었다. 보호한 60포즈에서 추가 가림과 소실은 모두 0개였다. 새 가우시안은 C40의 모서리 검사 창에 닿지 않아 최장 연속 길이는 XYZ 고정 월드 24/57, 원본 DA2 월드 38/57로 유지됐다. [조건별 수치와 선행 연구](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/report.md) · [참조 이미지 확대 비교](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/index.html) · [C40 월드 뷰어](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/viewer.html)

같은 위치의 모든 방향으로 29개 로컬 3D를 만들고, 도서관 앞에서 출발해 SDXL과 DA2로 공통 월드를 확장했다. [건물이 사라진 단계와 새 프로토콜](lucid-station-first.md) · [포즈별 렌더와 자유 이동](../../runs/experiment-04/harbor-lucid-map/station-first/index.html)

같은 SDXL 62장에서 DA2 야외용을 적용하자 회전 깊이 불일치는 50.7%에서 23.2%로, 별도 49시점 화면 지지는 50.2%에서 65.5%로 바뀌었다. 건물의 목표 윤곽 근접률은 41.0%에서 18.9%로 하락했다. [DA2·DA3 깊이 교체 실험](lucid-da2-depth.md) · [DA2 항구 포즈별 결과](../../runs/experiment-04/harbor-lucid-map/map-first-da2/index.html)

SDXL 조감도를 각 카메라에 다시 투영해 29개 위치·62개 포즈의 경관을 모두 먼저 그렸다. 같은 위치의 회전은 2D로 공유하고, 전체 그림을 고정한 뒤 DA3 깊이·다시점 융합·가우시안 최적화를 적용한다. 같은 검사 49개 포즈에서 순차 생성 대비 화면 지지는 77.05%에서 50.24%로 줄었고, 건물 방향 중앙 광선의 목표 윤곽 근접률은 37.86%에서 40.98%로 올랐다. [62개 경관과 해당 위치의 렌더](../../runs/experiment-04/harbor-lucid-map/map-first/index.html) · [선생성 월드에서 걷기](../../runs/experiment-04/harbor-lucid-map/map-first/viewer.html) · [프로토콜과 검증](lucid-map-protocol.md)

항구의 같은 49개 시점에서 기존 보호는 1,155픽셀, Hypersim에서 학습한 융합과 다중 시점 보호는 2,326픽셀, 같은 기하 보호만 쓴 대조군은 2,437픽셀을 채웠다. 세 조건 모두 기존 표면의 신규 가림은 0개였다. Hypersim 장면별 기준은 네 곳 모두 미달했다. 도서관을 비롯한 지도 속 장소에 SDXL RGB와 DA3 깊이를 위치·방향별로 등록했다. [탈락 원인·벤치·항구 대조](harbor-fusion-references.md) · [장소별 RGB-D](../../runs/experiment-04/harbor-map-patrol/landmark-references/index.html) · [지도 배치 초안](../../runs/experiment-04/harbor-map-patrol/landmark-references/viewer.html)

항구 지도 전체의 23개 지점에서 99,936개 가우시안을 만들었다. 같은 49개 검사 시점에서 고정·학습 보조 카메라를 비교했고, 기존 Hypersim SDXL 융합 기준까지 다시 측정했다. [지도 탐방과 카메라 피드백](harbor-camera-feedback.md) · [월드 뷰어](../../runs/experiment-04/harbor-map-patrol/viewer.html)

1.19초 왼쪽 모서리에 두 보조 카메라를 다시 배치했다. 남은 2,932픽셀에서 깊이 보호 기준으로 142개, 기존 벽의 색 변화까지 제한하면 92개가 채워졌다. 보호 시점 및 중간 경로를 합한 36회 렌더에서 새 전경 가림과 기존 지지 픽셀 손실은 0개였다. [원인 분해와 비교](hypersim-visibility.md#119초-왼쪽-건물-모서리의-보조-카메라-재배치) · [같은 위치에서 보는 세 버전](../../runs/experiment-04/harbor-corner-retarget/viewer.html)

맵 조건 항구도 첫 부두까지 생성했다. 물·부두·건물의 64×36 배치 신호가 기존 프롬프트 단어의 공간적 가중치를 초기 생성 단계에서 조절한다. SDXL이 생성한 외관과 DA3가 추정한 깊이로 월드를 구성했다. S00의 43,282개 가우시안에 S01에서 1,839개를 더했고, 첫 부두에서 기하가 지지하는 픽셀이 3,380개 늘었다. [맵](../../runs/experiment-04/harbor-outline-metric/map.png) · [월드 뷰어](../../runs/experiment-04/harbor-outline-metric/viewer.html) · [측정 기록](../../runs/experiment-04/harbor-outline-metric/world.json)

S00·S01로 만든 항구를 첫 부두(B1)에서 다음 부두(B2)까지 확장했다. 네 시점에서 S01로 인페인팅하고 깊이를 다시 추정했다. 최신 융합 모델이 고른 29개 광선 중 기존 표면 보호를 통과한 10개를 월드에 추가했다. 640×360 B2 렌더에서 기하가 없는 픽셀은 21,069개에서 21,003개로 줄었다. 기존 경로 1.19초의 왼쪽 모서리에는 2,932개가 남았다. Hypersim 시험 두 장면은 여전히 기준 미달이며 이번 결과는 탐색용 미리보기다. [항구 뷰어](../../runs/experiment-04/harbor-learned-preview/viewer.html) · [8초 왕복 영상](../../runs/experiment-04/harbor-learned-preview/harbor-tour.mp4) · [생성 설정과 시점별 측정](../../runs/experiment-04/harbor-learned-preview/world.json)

공유 점수가 뒤집힌 원인을 분석하고 벽 보호 판단을 재학습했다. 첫째 장면에서 제외된 정답 80개 중 54개를 되찾았지만 막았던 전경 오배치 102개 중 96개도 되살렸다. 둘째 장면은 가려진 96개를 모두 공유로 분류했다. [점수 차이 분해와 같은 경로 비교](hypersim-visibility.md#공유-점수의-역전과-벽-보호-재학습)

공유 표면을 먼저 예측하고 국소 깊이 척도를 맞춘 실험에서 첫째 문제 장면의 전경 오배치 102개를 모두 차단했다. 정답 채택도 213개에서 133개로 줄었다. 둘째에서는 실제 공유 표면 70개 중 2개가 왕복을 통과했지만 정확한 깊이는 0개였다. [가시성 지도, 학습 방법과 장면별 비교](hypersim-visibility.md#공유-표면-판정과-국소-척도로-검사한-벽-보호)

두 시점의 깊이가 어긋난 169개 중 실제로 같은 표면을 볼 수 있었던 광선은 70개였다. 훈련 네 장면에서 깊이 정렬과 융합을 다시 학습하자 첫 문제 장면의 전경 오배치는 416 → 102개, 정답 가림 해제 채택은 61 → 213개가 됐다. 둘째 장면은 정답 채택 0개로 두 장면 모두 월드 생성 기준에 미달했다. [원인 진단과 동일 경로 비교](hypersim-visibility.md#보조-카메라의-깊이-척도와-전경-오배치)

빈 영역을 바라보는 보조 카메라를 경로마다 자동 배치해 SDXL 인페인팅과 깊이 재융합을 실행했다. 평면 조건이 실패한 두 장면에서 원래 화면의 빈 픽셀이 11,095개와 4,500개 줄었고, 정답 가림 해제 표면으로 확인된 채움은 109픽셀과 0픽셀이었다. [장면별 판정과 네 경로의 전후 렌더](hypersim-visibility.md#빈-공간을-옆에서-보는-보조-카메라)

정답 깊이의 순위와 채택을 따로 학습했다. 시험 두 장면에서 정답 1위는 6,827 → 7,055개, 115 → 145개로 늘었다. 최종 정답 채택은 1,120개와 85개였고 두 시점보다 전경 오배치가 460개와 103개 많아 새 프롬프트 월드 생성은 보류했다. [오류 원인, 단계별 대조와 추가 카메라 평가](hypersim-visibility.md#정답-깊이의-채택과-순위를-분리한-재학습)

깊이 후보 순위를 진단하고 배경면을 이용해 마스크와 깊이 범위를 확장했다. 재학습 결과 기존 기준을 검증 두 장면에서 통과했고 시험 두 장면에서 미달했다. [같은 광선의 진단, 장면별 판정과 재렌더](hypersim-visibility.md#가림-해제-깊이-후보-순위와-배경면을-이용한-재학습)

항구 1.19초에서 세 번째 시점으로 288픽셀을 더 채우고 10개 시점에서 추가 전경 가림 0개를 확인했다. 별도로 Hypersim에서 깊이 융합기를 두 번 학습했다. 공식 시험 두 장면 모두 기존 표면 앞 오배치가 늘어 새 프롬프트 월드 생성은 보류했다. [항구 원인 지도와 뷰어](sdxl-world-direction.md#119초의-잔여-원인과-세-번째-카메라) · [학습·시험 결과](hypersim-visibility.md#생성-뒤-깊이-선택을-학습한-세-시점-융합)

자작 맵에서 초기 이미지부터 만든 SDXL Base 소도시 기준선과 왕복 렌더가 있다. [소도시 월드 결과](#자작-소도시-월드)

Hypersim 시험 46쌍에서 제자리 회전은 카메라 시야 보정으로 편집 IoU 99.71%를 기록했다. 평행이동 IoU는 기존 기하 71.39%, 깊이 재투영 72.02%, SAM 2 보정 71.59%, SAM 3 보정 71.48%였다. [벤치 비교와 오류 지도](hypersim-visibility.md#공식-시험-장면에서-다시-측정한-sam-경계-보정) · [SDXL을 실제 사용한 월드 연구와 다음 실험](sdxl-world-direction.md)

Hypersim 공식 분할에서 가시성 CNN과 팀이 학습한 ControlNet을 평가했다. 아래 항구 기록에는 이 실험의 출발점인 S00 생성과 첫 이동이 있다. [마스크·제어 분기 실험 및 재현 명령](hypersim-visibility.md) · [검증 프로토콜](../worldgen-design.pdf) · [항구 S00–S01](harbor-s00-s01.md)

## S00 텍스트에서 만든 항구와 첫 이동

왼쪽 건물 뒤편을 두 시점에서 함께 생성해 1.19초의 틈 3,601픽셀 중 381픽셀에 표면을 추가했다. [단일·공동 생성 비교](sdxl-world-direction.md#왼쪽-건물-뒤편의-두-시점-공동-인페인팅)

1.19초 보완 깊이를 다음 생성에 입력했다. 수면과 건물 뒤편의 결과, Hypersim 정답 깊이 대조를 함께 기록했다. [재렌더 깊이 피드백 실험](sdxl-world-direction.md#재렌더-깊이를-다음-생성에-쓰는-항구-실험)

건물 모서리가 드러나는 1.19초의 빈 화면을 SDXL로 보완하고 저장한 월드를 다시 렌더했다. 같은 Hypersim 검증 두 장면에서는 깊이 판정을 바꾼 뒤 기존 기하보다 오편집이 줄고 가림 해제 재현율이 올랐다. [항구 보완 전후 뷰어](../../runs/experiment-04/hypersim-disocclusion/harbor-repaired/viewer.html) · [장면별 검증과 1.19초 실측](hypersim-visibility.md#가림-해제-깊이-판정-재검증)

제공된 S00 원문과 시드 378401로 SDXL Base가 초기 RGB를 생성했다. 배치 이미지 없이 시작했고, DA3METRIC-LARGE의 깊이와 하늘 마스크로 49,990개 가우시안을 만들었다. 이 모델은 별도 신뢰도 맵을 반환하지 않았다. 키프레임에 RGB, 미터 단위 축 깊이, 유효 마스크, 하늘 마스크, 가정한 수평 화각 80도의 K와 포즈를 저장했다. 색과 불투명도를 장면별로 80스텝 학습한 결과, S00의 유효 픽셀 RGB MAE가 0.03184에서 0.00779로 감소했다. [생성 원본](../../runs/experiment-04/t23d-harbor/S00-anchor/sdxl.png) · [초기 월드 뷰어](../../runs/experiment-04/t23d-harbor/S00-world/viewer.html)

보완기 학습에는 기존 야외 DL3DV 촬영 쌍의 장면 분할(학습 88, 개발 14, 보류 6)을 사용했다. 학습한 rank-8 attention LoRA는 S01의 마스크 보완 단계에 로드했다. 같은 시드의 보류 2장면 6쌍에서 편집 RGB MAE는 동결 Base 0.25469, LoRA 0.20905였다. 희소 깊이 AbsRel은 각각 23.35%, 24.24%였다. 두 지표는 편집 픽셀 368,661개와 깊이 광선 868개에 걸친 가중 평균이다. Hypersim 및 WorldScore-Static은 이 실행에 포함하지 않았다. [DL3DV 자료·분할·이용 조건](dl3dv-outdoor-scenes.json) · [학습한 가중치](../../runs/experiment-04/t23d-harbor/training/adapter/pytorch_lora_weights.safetensors) · [보류 결과](../../runs/experiment-04/t23d-harbor/heldout/evaluation.json)

첫 이동 B1에서 기존 중심만 검사한 융합은 가림 기준을 넘었다. 하늘을 제외하고 새 가우시안의 투영 타원이 편집 영역에 들어오는지 검사한 뒤 동일한 프롬프트와 시드로 다시 실행했다. S01 시드 378411에서 1,833개를 추가해 51,823개가 됐다. 화면 지지는 74.74%에서 82.34%로 증가했고, S00 복귀 시 기존 203,479개 지지 광선 중 50개에 새 전경이 생겼다. 수면에 줄무늬가 남으며 하늘과 지형 뒤편에는 빈 곳이 있다. [렌더 비교](evidence/t23d-harbor.jpg) · [첫 이동 뷰어](../../runs/experiment-04/t23d-harbor/S01/viewer.html) · [수치·가중치 SHA-256](evidence/t23d-harbor.json)

현재 월드 확장의 기본 마스크는 회전 시야와 과거 키프레임 깊이를 사용한다. 아래 명령은 당시 기하 기준선을 재현한다. [새 마스크의 Hypersim 검증과 S01 실생성](hypersim-visibility.md#회전-시야-재투영과-다중-키프레임-평행이동-마스크)

다음은 프로젝트 루트에서 새 출력 폴더에 재현하는 명령이다. 아래 세 경로 변수는 각각 이전 A·C 가이드 쌍 디렉터리, 공식 SDXL Base, 공식 DA3METRIC-LARGE 스냅샷을 가리킨다. 생성기와 깊이 모델에서 로드한 다섯 가중치 파일의 SHA-256을 공식 배포와 대조했다. [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/4010e39f3634a45bc60553321fb49fb760bd594e) · [과제 규정](https://generative-models.kaist.ac.kr/creativegen/)

~~~sh
trial=runs/experiment-04/t23d-harbor-reproduction
plan=docs/experiment-04/harbor-s00-s01-plan.json
python -m reconstruction.lora train "$PAIRS" --sdxl "$SDXL_DIR" --output "$trial/training" \
  --target-profile attention --steps 100 --warmup-steps 10 --development-interval 25 --frozen-offload-mib 2304
python -m reconstruction.initial_world anchor --plan "$plan" --sdxl "$SDXL_DIR" --output "$trial/S00-anchor"
python -m reconstruction.initial_world build --plan "$plan" --da3 "$DA3_DIR" --anchor "$trial/S00-anchor" \
  --steps 80 --output "$trial/S00-world"
python -m reconstruction.initial_world extend --geometry-mask --plan "$plan" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --world "$trial/S00-world" --adapter "$trial/training/adapter" --output "$trial/S01"
python -m reconstruction.lora evaluate "$PAIRS" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --adapter "$trial/training/adapter" --seeds 378041 --frozen-offload-mib 2304 --output "$trial/heldout"
~~~

## 기존 데이터셋의 SDXL LoRA 검증

일반 SDXL LoRA의 시점 쌍 학습, 저장과 인페인트 추론을 KCLOUD의 단일 GRID A100D-20C에서 검증했다. 공식 DL3DV-480P 파일 요청이 인증 없이 HTTP 401을 반환해, 접근 가능한 Replica RGB-D로 내부 검증을 먼저 수행했다. [DL3DV 접근 조건](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) · [NICE-SLAM Replica 배포](https://github.com/cvg/nice-slam#download-datasets) · [ReplicaMultiAgent Plus 배포](https://mags-slam.github.io/dataset/)

## 분할과 입력

| 역할 | 장면 |
|---|---|
| 학습 | iMAP/NICE-SLAM Replica의 room0, room1, office0, office2 |
| 개발 | iMAP/NICE-SLAM Replica의 office3, office4 |
| 검사 | ReplicaMultiAgent Plus의 Apartment-0, Hotel-0. 실험 3의 E1–E4 카메라를 재사용 |

학습 후보는 각 장면의 10개 기준 프레임에서 카메라 거리 0.12, 0.32, 0.50 m에 가까운 목표를 택한다. 개발 후보는 6개 기준 프레임에서 0.12, 0.32 m에 가까운 목표를 택한다. 후보는 후속 5–60프레임, 이동량 0.055–0.70 m, 회전각 32° 미만 범위에서 찾는다. 검사에서는 기존 9개 입력 중 목표보다 시간상 앞서고 보존 영역 기준을 만족하는 가장 가까운 포즈를 선정한다. 보존 비율 20–92%를 벗어나는 쌍은 제외한다.

기준 RGB의 DA3 깊이를 기준 측정 깊이로 보정한 다음 목표 카메라로 재투영한다. 목표 카메라에 투영된 깊이 경계는 보존 마스크에서 제외한다. 자연스러운 이미지 비율을 유지하려고 4:3 중앙 자르기와 같은 카메라 내부 파라미터 변환을 적용한 뒤 512×384에서 비교한다. 관측 RGB-D에서 구한 최대 세 개의 유한 평면을 편집 영역의 거친 가이드로 사용한다. 가이드와 보존 마스크는 기준 RGB·깊이와 두 포즈로 만들고, 목표 픽셀은 가이드 저장 뒤 읽는다.

## 학습과 비교 조건

- SDXL Base의 Q, K, V, 출력 어텐션 투영에 rank 8, alpha 8의 일반 LoRA를 학습한다. VAE와 두 텍스트 인코더는 고정하고, 두 이미지의 latent와 텍스트 임베딩을 미리 계산한다. SDXL 기본 U-Net 가중치는 BF16에 고정하고, LoRA만 FP32 AdamW로 갱신한다. 배치는 1이고 학습률은 0.0001이다.
- 두 latent에 같은 노이즈를 넣고, 편집 위치에 목표 latent, 보존 위치에 재투영 가이드 latent를 사용한다. 편집 영역의 노이즈 예측 MSE에 경계 내부 한 latent 셀을 1.5배 가중한다. 개발 쌍에서 시드와 시점을 고정한 노이즈 손실로 체크포인트를 택한다.
- 검사에서는 같은 가이드·마스크·카메라·프롬프트·시드의 SDXL Base와 어댑터를 불러온 SDXL을 비교한다. 강도 0.70, CFG 5, 요청 32스텝을 적용하고 실제 시작 시점과 U-Net 호출을 기록한다. RGB 오차는 목표 RGB에 대해 편집 전체, 편집 경계 안쪽 8픽셀, 보존 영역에서 각각 계산한다. 깊이 평가는 생성 결과마다 DA3를 실행하고 기준 뷰에서 투영한 깊이로 보정한 뒤, 보류 목표 깊이로 계산한다.

## 결과

학습 4장면에서 111/120쌍이 채택됐고, 개발 2장면의 24쌍과 검사 2장면의 8쌍이 모두 채택됐다. U-Net 파라미터 25.79억 개 중 LoRA 1,161만 개(0.45%)를 갱신했다. 첫 배치의 LoRA 기울기 L2는 0.284였다. 개발 편집 노이즈 MSE는 0, 100, 200, 300스텝에서 각각 0.19239, 0.17153, 0.17004, 0.16931이었고 300스텝을 채택했다. 저장한 safetensors를 새 오프라인 인페인트 파이프라인에서 불러와 활성 어댑터를 확인했다. 재로딩한 어댑터와 기본 SDXL의 출력이 달라졌고, 모두 EulerDiscreteScheduler의 시점 652에서 시작해 U-Net을 22회 호출했다.

| 지표 | SDXL Base | SDXL + LoRA | LoRA 개선 쌍 |
|---|---:|---:|---:|
| 편집 RGB MAE ↓ | 0.2025 | 0.1908 | 15/16 |
| 편집 PSNR ↑ | 12.08 dB | 12.55 dB | 14/16 |
| 접합부 RGB MAE ↓ | 0.1796 | 0.1620 | 14/16 |
| 보존 RGB MAE ↓ | 0.0174 | 0.0164 | 14/16 |
| 편집 깊이 MAE ↓ | 1.045 m | 0.996 m | 7/16 |
| 접합부 깊이 MAE ↓ | 0.721 m | 0.650 m | 9/16 |
| 편집 깊이 허용 범위 통과율 ↑ | 12.41% | 10.07% | 6/16 |
| 이미지당 추론 시간 ↓ | 5.62 s | 7.36 s | 1/16 |

각 검사 뷰에서 시드 378041, 378042를 두 조건에 공통으로 적용했다. 표의 분모는 8뷰 × 2시드다. 각 지표는 뷰·시드별 값을 같은 가중치로 평균했다. 깊이 통과율의 허용 범위는 `max(0.10 m, 0.035 × 정답 깊이)`다. 깊이는 생성 이미지의 DA3 추정치에서 평가했다.

| 검사 뷰 | 기준 → 목표 프레임 | 편집 RGB MAE, Base → LoRA | 편집 깊이 MAE (m), Base → LoRA |
|---|---|---:|---:|
| Apartment-0 E1 | 1290 → 1302 | 0.1634 → 0.1451 | 1.128 → 1.190 |
| Apartment-0 E2 | 1330 → 1342 | 0.1682 → 0.1553 | 1.010 → 1.023 |
| Apartment-0 E3 | 1370 → 1382 | 0.2707 → 0.2559 | 1.390 → 1.410 |
| Apartment-0 E4 | 1370 → 1418 | 0.3038 → 0.3023 | 1.642 → 1.809 |
| Hotel-0 E1 | 690 → 705 | 0.1851 → 0.1697 | 0.516 → 0.662 |
| Hotel-0 E2 | 730 → 742 | 0.1500 → 0.1461 | 0.389 → 0.371 |
| Hotel-0 E3 | 750 → 766 | 0.1538 → 0.1464 | 0.887 → 0.519 |
| Hotel-0 E4 | 870 → 916 | 0.2251 → 0.2058 | 1.402 → 0.981 |

편집 깊이 MAE의 장면 평균은 Apartment-0에서 **1.292 → 1.358 m**, Hotel-0에서 **0.798 → 0.633 m**였다. RGB 개선은 두 장면에 나타났고, 깊이 지표는 장면과 기준에 따라 결과가 갈렸다. Apartment E4의 오른쪽 벽과 바닥은 두 조건 모두에서 넓은 단색 면으로 남았다. 이 표본으로 확인한 범위는 512×384 단일 검사 뷰의 생성이다. 전체 월드의 가우시안 융합과 왕복 경로 품질은 이어지는 단계에서 평가한다.

CUDA 장치 피크는 쌍 준비 **5.81 GB**, 학습 **9.13 GB**, 검사 추론과 DA3 평가 **9.10 GB**였다. 300스텝 학습은 약 392초가 걸렸다. 오프라인 Diffusers는 로라 파일명을 명시해야 했으며, 명시적으로 불러오도록 수정한 뒤 두 검사 조건을 다시 실행했다. [분할·쌍 해시](evidence/pairs.json) · [학습 로그](evidence/training.json) · [검사 원본](evidence/evaluation.json) · [장면과 뷰별 집계](evidence/summary.json)

![Apartment-0과 Hotel-0의 E3·E4 검사 RGB, 편집 마스크와 두 SDXL 조건](evidence/heldout-comparison.png)

## LoRA 학습률 warmup 비교

기존 Replica 시점 쌍으로 rank-8 일반 SDXL LoRA를 각각 300스텝 다시 학습했다. 학습 111쌍, 개발 24쌍, 보류 8쌍의 분할을 재사용했다. 학습 시드 378040, 300개 입력 순서와 노이즈 난수 설정을 맞췄다. 대조군은 처음부터 학습률 `1e-4`, 비교군은 첫 30갱신에서 `3.33e-6 → 1e-4`로 선형 상승시킨 뒤 같은 최종 학습률을 썼다. 학습 결과 비교에는 둘 다 마지막 300스텝 어댑터를 사용했다. [무적용 학습 기록](evidence/lora-no-warmup-training.json) · [warmup 학습 기록](evidence/lora-warmup-training.json)

| 스텝 | 무적용 개발 노이즈 MSE ↓ | 30스텝 warmup ↓ |
|---:|---:|---:|
| 0 | 0.192392 | 0.192392 |
| 10 | 0.183396 | 0.191184 |
| 30 | 0.176545 | 0.181262 |
| 100 | 0.171531 | 0.171960 |
| 200 | 0.170083 | 0.170275 |
| 300 | 0.169336 | 0.169381 |

초기 30스텝의 기울기 L2 중앙값은 무적용 0.0597, warmup 0.0858이었다. 두 조건 모두 이 구간에서 기울기 클리핑이 발생하지 않았다. 같은 스텝 수에서 무적용의 개발 손실이 초반에 더 일찍 내려갔고, 300스텝에서는 차이가 0.000046이었다.

Apartment-0과 Hotel-0의 보류 8뷰에서 같은 생성 시드 두 개, 같은 가이드·마스크, 시작 시점 652와 U-Net 22회 호출로 16쌍을 검사했다. 각 열은 16개 뷰·시드 점수의 평균이다.

| 지표 | 무적용 | 30스텝 warmup | warmup 개선 쌍 |
|---|---:|---:|---:|
| 편집 RGB MAE ↓ | 0.19035 | 0.19093 | 4/16 |
| 편집 PSNR ↑ | 12.574 dB | 12.551 dB | 3/16 |
| 접합부 RGB MAE ↓ | 0.16139 | 0.16206 | 5/16 |
| 보존 RGB MAE ↓ | 0.01638 | 0.01651 | 5/16 |
| 편집 깊이 MAE ↓ | 0.9754 m | 0.9955 m | 5/16 |
| 접합부 깊이 MAE ↓ | 0.6449 m | 0.6386 m | 7/16 |
| 편집 깊이 허용 범위 통과율 ↑ | 9.41% | 10.21% | 10/16 |

편집 RGB와 깊이 MAE는 두 장면 모두에서 무적용이 낮았다. warmup의 접합부 깊이 MAE는 Apartment-0에서 0.6779→0.6833 m, Hotel-0에서 0.6118→0.5940 m였다. 깊이 통과율의 허용 오차는 이전과 같은 `max(0.10 m, 0.035 × 정답 깊이)`다. 평균 깊이 오차와 통과율은 서로 다른 방향으로 움직였다. 두 조건의 대표 렌더에는 문턱 뒤의 가구와 표면을 놓친 부분이 남았다. 이번 내부 파일럿은 학습 시드 하나와 검사 장면 두 개에서 비교했다. 다음 LoRA 대조의 학습률은 현재 무적용을 기준으로 둔다. [장면별 집계](evidence/lora-warmup-summary.json) · [보류 16쌍 원본](evidence/lora-warmup-evaluation.json)

![Apartment-0 E3, Hotel-0 E4에서 같은 입력과 시드로 생성한 무적용·warmup 비교](evidence/lora-warmup-heldout.jpg)

첫 시도는 CUDA 장치 전체 측정값이 21.47 GB를 기록해 한도 검사에서 중단됐다. 재시작한 최종 실험에서 학습 장치 피크는 각각 **19.43 GB, 19.40 GB**, 보류 추론·DA3 평가 피크는 **19.36 GB**였다. 학습은 각각 406.5초, 394.7초가 걸렸다. 비교 수치는 완료한 재실행에서 얻었다.

## DL3DV 실외 데이터 준비

KCLOUD에서 인증한 후 두 공식 저장소의 파일 읽기를 확인했다. 480P 릴리스에서 건물 입면, 포장 공간과 코너 너머가 보이는 7장면을 골랐다. 아래 ID는 앞 10자리이며, 전체 ID와 배포 리비전은 분할 파일에 있다. [분할과 출처](dl3dv-outdoor-scenes.json) · [공식 DL3DV 배포](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P)

| 분할 | 장면 ID | 확인한 장면 |
|---|---|---|
| 학습 | b9d47240a5 | 저층 벽돌 건물 입면과 낮은 벽 옆 진입로 |
| 학습 | 16433dba9f | 저층 건물과 보행로로 둘러싸인 안뜰 |
| 학습 | 0156d8c81b | 건물 측벽과 넓은 포장 공간 |
| 학습 | 02e1b7e01f | 저층 건물 여러 채를 잇는 포장 광장 |
| 개발 | 54679e253b | 외부 정자와 지붕 있는 통로, 계단 |
| 보류 | 286239bd0d | 벽돌 건물 입구의 모서리 너머 도로 |
| 보류 | 565553aa89 | 도로변 상가 입면과 보도 |

학습·개발용 5장면은 DL3DV-140 밖에서 골랐다. 보류 2장면은 공식 메타데이터의 Street-View 장면이다. 이 파일럿에는 두 보류 장면의 480P 릴리스 자산을 사용한다. KCLOUD의 `/root/worldgen-exp04-dl3dv/scenes`에 RGB 2,589장(480×270)과 대응하는 포즈가 있다. ZIP과 추출본은 약 1.11 GB를 사용했고, 수집 직후 디스크 잔여 공간은 3.17 GiB였다. [다운로드와 RGB·포즈 확인](evidence/dl3dv-outdoor-download.json)

공식 `transforms.json`과 `images_8`을 기존 포즈 검증기에서 읽도록 했다. 24프레임 간격의 장면별 표본 3개씩을 기존 기준으로 검사했을 때 **21개 연결 중 3개**가 통과했다. 실패한 18개는 모두 공유 특징점 수가 부족했고, 그중 17개는 화면 내 겹침 기준도 미달했다. 다음 학습 쌍 구성에서는 기준 뷰와 별도 입력 뷰에서 깊이를 지지할 충분한 공유 표본을 확인한 뒤 사용한다. 이번 기록의 범위는 데이터 수집과 포즈 점검이다. [표본별 재투영 결과](evidence/dl3dv-outdoor-pose-preflight.json)

## DL3DV 시점 선택과 매처 비교

실외 7장면의 목표 뷰를 장면당 3개씩, 총 21개 고정했다. 최종 입력 예산은 기준 1뷰와 보조 1뷰다. 네이티브 480×270 RGB를 640×360에서 검사했다. 기존 판정은 유효 트랙 60개 이상, 기준과 목표 각각 8×6 격자 중 17칸 이상, 삼각측량 각도 1.5° 이상, 양의 깊이 95% 이상, 재투영 중앙값 1.5 px와 P90 4 px 이하였다. 마스크는 보존 20% 이상과 편집 8% 이상을 요구했다.

- **A, 기존 24프레임 SIFT.** 저장된 과거 21개 삼중항을 같은 판정으로 다시 평가했다. 과거 선택에는 목표와의 대응점 및 시간상 뒤에 있는 보조 후보가 포함될 수 있었다. 고정 24프레임에 B의 입력 전용 보조 선택만 적용한 대조도 기록했다.
- **B, 가시성과 시차에 따른 선택.** 목표보다 8·16·24·32프레임 앞의 기준 후보를 비교했다. 각 기준 후보에서 양방향 4·8·16·24·32프레임 거리를 살펴 목표보다 앞선 보조뷰만 검토했다. 입력 두 장의 삼각측량점을 알려진 목표 카메라에 투영하고, 화면에 고르게 투영되는 점과 5° 부근의 시차에 가중치를 줬다. 입력 삼각측량점으로 DA3 깊이를 맞춘 뒤 재투영 보존 마스크를 추정했다. 입력 지지와 마스크 범위를 만족하는 후보 중 보존 면적이 큰 것을 우선했다. 21개 포즈 선택을 기록한 뒤 목표 RGB를 읽었다. [COLMAP 순차 매칭](https://colmap.github.io/tutorial.html#feature-detection-and-matching) · [MVSNet §4.1](https://arxiv.org/pdf/1804.02505#page=9)
- **C, B 포즈에서 SIFT+LightGlue.** 개발 장면 한 컷은 추정 보존 면적 70.9%에서 SIFT 유효 트랙이 21개였다. B에서 택한 포즈와 마스크를 고정하고, 같은 SIFT 키포인트 및 공식 RootSIFT 변환을 사용한 LightGlue 매칭을 21개 모두에 평가했다. 양방향 매칭에서 세 뷰에 공통으로 연결된 점을 추출해 같은 기하 기준으로 판정했다. [LightGlue 공식 구현](https://github.com/cvg/LightGlue) · [코드 리비전·체크포인트](evidence/dl3dv-lightglue-provenance.json)

| 조건 | 학습 장면 | 개발 장면 | 보류 장면 | 전체 | 유효 트랙 중앙값 | 두 화면 중 작은 점유 칸 수 중앙값 |
|---|---:|---:|---:|---:|---:|---:|
| A, 기존 고정 24 + SIFT | 2/12 | 1/3 | 0/6 | 3/21 | 16 | 8 |
| 고정 24 + 입력 전용 보조 + SIFT | 0/12 | 0/3 | 0/6 | 0/21 | 8 | 4 |
| B, 적응형 입력 + SIFT | 2/12 | 2/3 | 2/6 | 6/21 | 49 | 13 |
| C, B 포즈 + SIFT/LightGlue | **5/12** | 2/3 | **3/6** | **10/21** | **117** | **19** |
| 고정 8 + 입력 전용 보조 + SIFT, 사후 대조 | 2/12 | 2/3 | 2/6 | 6/21 | 51 | 15 |

표는 기하와 마스크 기준을 모두 만족한 개수를 보여준다. 기하 기준만의 통과 수는 같은 값이었다. 보존 면적을 모두 추정할 수 있었던 16개 비교에서 A와 B 평균은 **47.2% → 63.9%**였다. B는 21개 중 18개에서 8프레임 간격을 골랐다. 사후에 기준 간격을 모두 8로 고정했을 때도 B와 같은 6개가 통과했다. 이 표본에서 확인된 개선은 주로 더 가까운 기준 프레임에서 나왔으며, 가변 간격 자체의 추가 이득은 다른 표본에서 검증해야 한다.

LightGlue는 B에서 실패한 **4개**를 추가로 통과시켰고 B의 통과 6개를 모두 유지했다. 보류 도로변 상가 장면 565553aa89는 A/B/C가 **0/3 → 2/3 → 3/3**이었다. 보류 벽돌 입구 286239bd0d는 세 조건 모두 **0/3**이었다. 벽돌 입구의 94번 목표는 C에서 유효 트랙 157개를 확보했지만 P90이 4.13 px였다. 개발 장면의 253번 목표는 C에서 트랙 105개를 확보했지만 P90이 10.20 px였다. C의 나머지 실패 11개 중 9개에는 격자 점유 부족이, 5개에는 재투영 실패가 포함됐다.

DA3를 사용하는 카메라 선택·검사에 95.2초가 걸렸고 단일 KCLOUD 장치 피크는 **5.63 GB**였다. LightGlue 비교는 9.0초와 **3.54 GB**였다. 보존 면적은 추정 깊이에서 재투영한 마스크이며 DL3DV의 장면별 SfM 좌표계를 사용했다. 이번 기록은 시점 선택과 대응점 실험이다. LoRA 학습과 생성 월드 평가는 보류 장면별 결과를 따로 확인하는 후속 단계다. [A/B 원본](evidence/dl3dv-pair-comparison.json) · [C 원본](evidence/dl3dv-pair-lightglue.json) · [고정 8 진단](evidence/dl3dv-pair-fixed8.json) · [집계](evidence/dl3dv-pair-summary.json)

![같은 목표 카메라에서 비교한 A/B 재투영 RGB와 B의 보존 마스크](evidence/dl3dv-pair-projections.png)

### DL3DV 비교 재현

DL3DV_SCENES는 압축을 푼 DL3DV 해시 폴더들의 상위 경로다. LIGHTGLUE_CODE와 LIGHTGLUE_WEIGHTS는 위 출처 기록의 공식 Python 구현과 SIFT 체크포인트다.

~~~sh
result=runs/experiment-04/dl3dv-pair-reproduction
mkdir -p "$result"
python -m reconstruction.dl3dv_pairs "$DL3DV_SCENES" \
  docs/experiment-04/evidence/dl3dv-outdoor-pose-preflight.json \
  --da3 "$DA3_DIR" --output "$result/results"
python -m reconstruction.dl3dv_lightglue "$DL3DV_SCENES" "$result/results/results.json" \
  --implementation "$LIGHTGLUE_CODE" --weights "$LIGHTGLUE_WEIGHTS" \
  --output "$result/lightglue-results.json"
~~~

## DL3DV 실외 LoRA와 SDXL Base

기존 4/1/2 장면 분할을 유지했다. 학습 네 장면에서 21·24·19·24쌍, 개발 한 장면에서 14쌍을 채택했다. 보류는 기존 적응형 결과의 동일한 6개 목표와 보존 마스크다. 기하를 통과한 565553aa89의 도로변 상가 세 쌍과 기하 기준에 미달한 286239bd0d의 벽돌 입구 세 쌍을 모두 비교했다. 학습·개발의 기준과 보조는 목표를 읽지 않은 상태에서 입력 LightGlue와 삼각측량으로 골랐다. 편집 가이드의 기본 색에는 보존 픽셀의 채널별 중앙값을 사용했다. [시점 쌍과 분할](evidence/dl3dv-outdoor-lora-pairs.json)

512×288에서 rank 8 일반 LoRA를 시드 378040, 학습률 0.0001, 배치 1과 warmup 없이 300스텝 학습했다. 개발 노이즈 MSE는 0·100·200·300스텝에서 각각 0.28600, 0.23606, 0.23524, 0.23564였다. 가장 낮은 200스텝의 어댑터를 별도 프로세스에서 불러왔다. 보류 6뷰에 시드 **378041·378042**를 적용했다. 두 조건은 프롬프트와 가이드·마스크를 공유했고, 강도 0.70, CFG 5, Euler의 시점 652에서 실제 U-Net 호출 22회를 사용했다. [학습 기록](evidence/dl3dv-outdoor-lora-training.json) · [학습한 LoRA](../../runs/experiment-04/dl3dv-outdoor-lora/training/adapter/pytorch_lora_weights.safetensors)

| 보류 분류 | 뷰×시드 | 편집 RGB MAE, Base → LoRA | 편집 희소 깊이 상대 MAE, Base → LoRA |
|---|---:|---:|---:|
| 상가, 기하 통과 | 6 | 0.2596 → 0.2156 | 36.68% → 37.87% |
| 벽돌 입구, 어려운 사례 | 6 | 0.2476 → 0.1902 | 13.38% → 22.11% |
| 전체 | 12 | **0.2536 → 0.2029** | **25.03% → 29.99%** |

LoRA의 편집 RGB MAE는 12쌍 모두 개선됐다. 전체 평균 편집 PSNR은 10.10→11.98 dB, 접합 안쪽 8픽셀의 RGB MAE는 0.2451→0.1837이었다. 보존 RGB MAE는 0.1052→0.1005였다. 일부 채도 번짐은 줄었고, 검사 RGB에 보이는 난간과 경계 구조가 빈 영역에서 제대로 복원되지 않은 경우가 남았다. 사진과의 색 오차 개선은 두 장면에서 관찰됐다.

깊이는 평가에만 쓰는 최소 두 인접 사진에서 삼각측량값이 일치한 보류 픽셀을 사용했다. 편집 영역에서 뷰당 80–228점을 얻었고 두 시드를 포함해 각 조건 1,724점에 생성 RGB의 DA3 깊이를 비교했다. 보존 영역의 입력 투영 깊이에서만 DA3를 보정했다. 희소 SfM 깊이에 대한 상대 MAE는 12쌍 중 5쌍에서 개선됐다. 장면별 분류와 난이도가 함께 바뀌므로 이 파일럿의 결과는 두 보류 장면에 한정된다. [쌍별 수치](evidence/dl3dv-outdoor-lora-summary.json) · [보류 출력 기록](evidence/dl3dv-outdoor-lora-evaluation.json)

![동일 가이드와 보류 카메라에서의 SDXL Base와 실외 LoRA. 각 장면의 첫 목표와 시드 378041을 표시했다.](evidence/dl3dv-outdoor-lora-comparison.jpg)

단일 KCLOUD GRID A100D-20C의 장치 전체 피크는 쌍 준비 **16.80 GB**, 학습 **9.04 GB**, 평가 **9.09 GB**였다. 학습은 387.6초였다. CUDA 확장 메모리 할당을 사용한 첫 자료 준비는 이 vGPU에서 지원되지 않는 연산 오류로 멈췄다. 기본 할당 방식에서 전체 준비·학습·평가를 완료했다.

~~~sh
result=runs/experiment-04/dl3dv-outdoor-lora-reproduction
projected=runs/experiment-04/dl3dv-pair-selection/results
python -m reconstruction.lora_dl3dv "$DL3DV_SCENES" docs/experiment-04/dl3dv-outdoor-scenes.json \
  "$projected" docs/experiment-04/evidence/dl3dv-pair-lightglue.json \
  --implementation "$LIGHTGLUE_CODE" --weights "$LIGHTGLUE_WEIGHTS" --da3 "$DA3_DIR" \
  --output "$result/pairs"
python -m reconstruction.lora train "$result/pairs" --sdxl "$SDXL_DIR" \
  --steps 300 --development-interval 100 --output "$result/training"
python -m reconstruction.lora evaluate "$result/pairs" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --adapter "$result/training/adapter" --seeds 378041 378042 --output "$result/evaluation"
~~~

자료 준비에는 이전에 저장한 적응형 투영 RGB·마스크와 그 실행의 `results.json`이 필요하다. 새 실행에서 이전 쌍 준비를 재현했다면 그 파일에서 생성한 LightGlue 판정 JSON을 함께 지정한다.

## 실외 Q·K·V 및 FFN warmup 대조

DL3DV 실외 4/1/2 장면의 **학습 88쌍, 개발 14쌍, 보류 6쌍**과 기존 카메라·가이드·마스크를 고정했다. SDXL Base U-Net의 자기·교차 어텐션 Q·K·V 각각 140개 층, FFN의 `ff.net.0.proj`와 `ff.net.2` 각각 70개 층에 **rank 8, α=8**을 적용했다. 총 선형층 560개, 학습 파라미터 18,268,160개이며, 저장된 두 어댑터에서 전체 행렬의 층 이름과 차원을 확인했다. 학습은 512×288, 배치 1, 시드 378040의 동일한 300개 표본 순서로 맞췄다. 무적용은 처음부터 `1e-4`, warmup은 첫 30스텝에서 `3.33e-6 → 1e-4` 후 같은 값을 썼다. 두 비교 모두 300스텝 가중치를 사용했다. [무적용 가중치](../../runs/experiment-04/dl3dv-qkvffn-warmup/control/final-adapter/pytorch_lora_weights.safetensors) · [warmup 가중치](../../runs/experiment-04/dl3dv-qkvffn-warmup/warmup/final-adapter/pytorch_lora_weights.safetensors)

| 스텝 | 무적용 개발 MSE ↓ | 30스텝 warmup 개발 MSE ↓ |
|---:|---:|---:|
| 0 | 0.285999 | 0.285999 |
| 10 | 0.254850 | 0.281505 |
| 30 | 0.243671 | 0.250601 |
| 100 | 0.237661 | 0.238738 |
| 200 | 0.236057 | 0.236254 |
| 300 | 0.235960 | 0.235740 |

첫 30스텝의 클리핑 전 기울기 L2 중앙값은 무적용 0.0956, warmup 0.1939였고, 클리핑은 각각 0회와 1회였다. 최종 개발 손실 차이는 0.000220이었다. 학습 시간은 각각 401.0초와 396.8초였다. 장치 전체 VRAM 피크는 두 학습 모두 18.81 GB였다. 공유 GPU에서 두 조건 모두 동일 정밀도의 동결 선형층 60개(약 1.57 GB)를 CPU에 두고 필요한 계산 시에 읽었다. [무적용 학습 기록](evidence/dl3dv-qkvffn-control-training.json) · [warmup 학습 기록](evidence/dl3dv-qkvffn-warmup-training.json)

### 생성한 목표 뷰

보류 6뷰와 시드 378041·378042의 12개 조건을 비교했다. 이전 SDXL Base의 출력은 같은 쌍·프롬프트·시드·마스크, 강도 0.70, CFG 5, Euler 첫 시점 652, 실제 U-Net 호출 22회를 확인한 뒤 재사용했다. 두 새 어댑터의 추론 모두에 같은 CPU 오프로딩과 FP16을 적용했다. 생성 및 DA3 평가의 장치 전체 피크는 18.75 GB였다.

| 편집 영역의 지표 | SDXL Base | warmup 없음 | 30스텝 warmup |
|---|---:|---:|---:|
| RGB MAE ↓ | 0.2536 | 0.2061 | 0.2057 |
| RGB PSNR ↑ | 10.10 dB | 11.79 dB | 11.83 dB |
| 접합부 RGB MAE ↓ | 0.2451 | 0.1872 | 0.1871 |
| 희소 깊이 상대 MAE ↓ | 25.03% | 30.29% | 27.20% |
| 상가의 희소 깊이 상대 MAE ↓ | 36.68% | 33.28% | 30.02% |
| 벽돌 입구의 희소 깊이 상대 MAE ↓ | 13.38% | 27.30% | 24.39% |

warmup은 무적용 대비 12쌍 중 편집 RGB 6쌍과 희소 깊이 8쌍을 개선했다. 조건별 희소 광선은 두 시드를 포함해 1,724개였다. 벽돌 입구의 깊이는 Base 대비 두 LoRA 모두 오차가 높았다. 이 실험에서 warmup의 영향은 같은 Q·K·V 및 FFN 어댑터 범위와 같은 갱신 수에서 비교했다. [생성·깊이 평가 원본](evidence/dl3dv-qkvffn-evaluation.json)

### 별도 촬영 카메라에서 재구성

같은 촬영 기준 뷰 A에서 DA3·gsplat으로 초기 가우시안을 만들었다. 각 조건에서 목표 뷰 B의 깊이를 A의 재투영 깊이로 보정한 뒤 같은 편집 마스크의 표본을 추가했다. 보조 C의 관측은 초기 기준 깊이와 생성 가이드에 쓰였다. 재구성에 쓰인 A·B·C와 다른 촬영 카메라 E에서 렌더했다. 새 영역은 A만으로 알파 0.35 이상의 유효한 깊이를 얻지 못한 픽셀이다. 희소 검사는 E와 추가 촬영 프레임에서 삼각측량한 광선으로 했다. 여섯 카메라의 새 영역에는 희소 광선 321개가 있었고, 생성 결과는 두 시드의 642개 광선을 비교했다. [구현 설명](../worldgen-design.tex) · [카메라와 결과 원본](evidence/dl3dv-qkvffn-reconstruction.json)

| 검사 뷰 E의 지표 | SDXL Base | warmup 없음 | 30스텝 warmup |
|---|---:|---:|---:|
| 새 영역 화면 커버리지 ↑ | 58.06% | 59.72% | 59.71% |
| 새 영역에서 깊이 오차 10% 이내 ↑ | 26.17% (168/642) | 23.68% (152/642) | 26.01% (167/642) |
| 공통 지원 새 영역의 깊이 상대 MAE ↓ | 34.42% | 40.43% | 31.93% |
| 공통 지원 새 영역의 RGB MAE ↓ | 0.2342 | 0.2082 | 0.2066 |
| 공통 지원 전체의 깊이 상대 MAE ↓ | 14.55% | 16.49% | 15.95% |

깊이 통과율에는 보완 후에도 빈 광선을 포함했다. 공통 지원 새 영역의 깊이 비교는 세 조건 모두에서 렌더된 408개 희소 광선에 한정했다. Warmup은 이 영역의 깊이 오차를 12쌍 중 8쌍에서 낮췄고, 전체 통과율은 무적용보다 2.34%p 높았다. Base와의 통과율 순위는 추론 시드에 따라 바뀌었다. 같은 B 위치의 **촬영 RGB**를 같은 편집 마스크와 단안 DA3로 융합한 대조는 58.64% 화면 커버리지에서 깊이 10% 이내 광선이 **62.31% (200/321)**였다. 촬영 RGB를 합친 렌더에서도 벽돌 입구의 문틀·난간 변형이 남았다. 실험은 학습 시드 하나와 보류 장면 두 개의 국소 재구성을 검증했다. 재구성의 KCLOUD 장치 전체 피크는 16.97 GB였다. [장면별 집계](evidence/dl3dv-qkvffn-warmup-summary.json) · [깊이·재구성 선행연구와 다음 대조](reconstruction-first.md)

![보류 사진, 촬영 B 융합, SDXL Base 융합과 두 LoRA 융합을 같은 카메라에서 비교한 결과](evidence/dl3dv-qkvffn-reconstruction.jpg)

~~~sh
prior=runs/experiment-04/dl3dv-outdoor-lora
trial=runs/experiment-04/dl3dv-qkvffn-warmup-reproduction
pairs="$prior/pairs"
python -m reconstruction.lora train "$pairs" --sdxl "$SDXL_DIR" --steps 300 \
  --development-probes 10 30 --target-profile qkv-ffn --frozen-offload-mib 1500 \
  --warmup-steps 0 --save-final --output "$trial/control"
python -m reconstruction.lora train "$pairs" --sdxl "$SDXL_DIR" --steps 300 \
  --development-probes 10 30 --target-profile qkv-ffn --frozen-offload-mib 1500 \
  --warmup-steps 30 --save-final --output "$trial/warmup"
python -m reconstruction.lora evaluate "$pairs" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --baseline-adapter "$trial/control/final-adapter" --adapter "$trial/warmup/final-adapter" \
  --seeds 378041 378042 --frozen-offload-mib 1500 --output "$trial/evaluation"
python -m reconstruction.lora_reconstruction "$DL3DV_SCENES" "$pairs" \
  "$trial/evaluation" "$prior/evaluation" --da3 "$DA3_DIR" \
  --implementation "$LIGHTGLUE_CODE" --weights "$LIGHTGLUE_WEIGHTS" --output "$trial/reconstruction"
~~~

## DL3DV 촬영 RGB의 단안·포즈 조건 DA3 대조

같은 A·B RGB를 융합하고 기존 검사 카메라 6개에서 렌더했다. DA3-BASE의 단안·포즈 2뷰·포즈 3뷰 깊이 AbsRel은 공통 희소 광선에서 8.74%, 6.92%, 6.71%였다. 전체 깊이 통과율은 2뷰 81.73%가 가장 높았고, 새 영역은 기존 DA3Metric 단안 62.31%가 가장 높았다. 문틀 개선과 함께 난간 왜곡이 남았다. KCLOUD 장치 전체 피크는 15.29 GB였다. [렌더, 수치와 novel view 생성 학습 제안](dl3dv-posed-depth.md)

## A·C 가이드 LoRA와 깊이 감독 affine

A·C의 DA3-BASE 포즈 2뷰 가이드로 88/14/6쌍의 보존·편집 마스크를 다시 만든 뒤 같은 rank 8·warmup·300스텝으로 LoRA를 학습했다. 보류 E의 공통 새 깊이 AbsRel은 기존 32.31%에서 재학습 27.95%로 줄었고, 전체 새 광선의 깊이 통과는 167/642에서 150/642로 줄었다. 깊이로 학습한 affine을 적용하면 재학습 조건의 통과가 157/642로 늘었다. 난간의 왜곡은 남았다. KCLOUD 장치 전체 피크는 18.77 GB였다. [수치와 렌더, 가이드·학습·변환 기록](dl3dv-ac-guide-affine.md)

## 표면별 affine과 공간 메모리

동일한 B RGB·마스크와 보류 E에서, A·C 재학습 출력의 표면별 affine은 전역 대비 신규 깊이 통과를 157/642에서 189/642로 늘렸다. 문틀·난간의 왜곡은 남았고 기존 가이드에서는 통과율이 감소했다. ESC를 참고한 입력 재투영 선택과 GeoVerse를 참고한 A·C 가우시안 메모리도 비교했다. 후자는 두 참조 모두에서 비었던 광선 중 34/229가 보완 후 깊이 기준을 통과했다. 장치 전체 피크는 6.12 GB였다. [수치, 구조 렌더와 짧은 왕복](dl3dv-surface-affine.md)

## 자작 소도시 월드

32×23.5 m의 단일 층 맵에 벽돌 카페와 저층 건물 9채, 포장도로와 보도를 배치했다. 카메라는 큰길에서 카페 코너를 돌아 골목에 진입하고, 회차해 출발 위치로 돌아온다. 맵의 건물 발자국과 높이로 창·출입구·포장 이음새가 있는 가이드를 투영했다. 생성에 쓰는 15개 카메라는 위치와 방위를 동결했다. 별도 검사 카메라는 E1–E7이다. 이미지 입력은 자작 맵의 투영과 앞서 생성한 뷰다. [공통 맵](town-block.json) · [선택한 실행 계획](evidence/town-selected-plan.json)

![소도시 맵과 왕복 동선](evidence/town-map.png)

### 프롬프트 비교와 레퍼런스

따뜻한 건축 사진(A), 흐린 날의 다큐멘터리 사진(B), 페인터리 게임 환경(C)을 먼저 비교했다. 이어 창과 문이 실제로 벽 안으로 들어간 실사 35 mm 사진(D)을 추가했다. SDXL Base, 가이드 규칙과 네거티브 프롬프트는 같았다. 시작 M1은 시드 378101, 코너 C3은 시드 378105로 고정했다. 각 조건에서 M1을 융합한 뒤 C3를 생성했다. 관찰 기준은 열린 도로, 코너 양쪽의 재료와 창·차양의 연결이다. 초기 세 조건에서 B는 코너 상가의 재료가 이어지고 A에서 보인 하늘색 번짐, C에서 보인 어두운 입면 얼룩이 줄어 전체 실행에 사용했다. 두 카메라와 한 시드 조합에서 한 정성 선택이다. [네 프롬프트와 설정](town-prompts.json) · [초기 비교 원본](evidence/town-prompt-metrics.json)

| 프롬프트 | M1 DA3 보정 검증 중앙 절대 오차 (cm) | C3 DA3 보정 검증 중앙 절대 오차 (cm) |
|---|---:|---:|
| A, 따뜻한 건축 사진 | 11.01 | 6.43 |
| B, 흐린 날 다큐멘터리 | 8.16 | 7.32 |
| C, 페인터리 게임 환경 | 11.08 | 13.98 |
| D, 실사 35 mm와 창·문 요철 | 6.22 | 12.05 |

![네 프롬프트에서 같은 M1과 C3에 맞춰 렌더한 결과](evidence/town-prompt-comparison.jpg)

![첫 본샷의 맵 가이드, SDXL 출력, 실제 융합에 사용한 RGB](evidence/town-input.jpg)

SDXL Base가 1,024×576의 레퍼런스를 만들고 DA3METRIC-LARGE가 한 장씩 깊이를 추정했다. 새 화면은 이전 월드 재투영과 맵을 함께 받았다. 도로와 건물의 큰 형상은 맵에 고정했다. 맵과 DA3 깊이가 맞는 벽·지붕에서 최대 3 cm의 법선 이동을 사용했다. 깊이가 크게 어긋난 영역은 가이드 쪽 색을 사용해 앞면이나 하늘이 다른 표면에 붙는 것을 줄였다. 총 139,768개 가우시안에서 생성 RGB의 평균 혼합 가중치는 0.778이었으며, 27,295개의 표본에 가이드 색만 사용했다.

생성 16샷을 모두 채택했다. 초기 15샷은 M1–M6, C1·C3, T1–T3, R1–R4이며 시드는 순서대로 378101–378115다. 경로 후보 26개 중 선택한 S1은 14.008초의 되돌아오는 방향이며 시드 378116에서 679표본을 추가했다. 아래에는 각 샷의 융합 RGB를 표시했다. 폴더별로 원본 SDXL, 맵·이전 렌더 가이드와 편집·생성 마스크, DA3 깊이를 저장했다. [샷별 산출물](../../runs/experiment-04/small-town-corner-overcast/shots) · [전체 실행 기록](evidence/town-metrics.json)

![채택한 초기 15뷰와 보완 S1의 융합 RGB 및 시드](evidence/town-references.jpg)

### 저장 월드 렌더와 가림 진단

가우시안을 저장하고 디스크에서 다시 읽어 gsplat 1.5.3으로 640×360의 236프레임을 렌더했다. 왕복 영상은 19.7초다. 12 FPS는 영상의 재생 속도다. 단일 KCLOUD GRID A100D-20C의 관측 장치 피크는 **9.24 GB**였다. SDXL과 DA3를 순차적으로 사용했고, 보완은 깊이 스케일·오프셋과 맵의 표면 가이드를 사용했다. [왕복 영상](evidence/town-walkthrough.mp4) · [저장 월드](evidence/town-world.npz) · [검사 뷰 전후 이미지와 마스크](../../runs/experiment-04/small-town-corner-overcast/inspection)

소도시 뷰어 HTML을 Chrome에서 열면 서버 없이 저장된 B·D 가우시안을 WebGL 2로 렌더한다. 두 월드를 같은 시점에서 전환하고, 왕복 경로를 재생하거나 E1–E7로 이동할 수 있다. WASD와 화면 드래그로 자유롭게 둘러볼 수 있다. 뷰어를 다시 만들려면 프로젝트 루트에서 아래 명령을 실행한다. [소도시 월드 뷰어](evidence/town-viewer.html) · [기존 gsplat 왕복 비교 영상](evidence/town-walkthrough-b-d.mp4)

~~~sh
python -m reconstruction.town_viewer --output docs/experiment-04/evidence/town-viewer.html
~~~

![저장 월드의 코너 진입과 왕복 경로 검사 렌더](evidence/town-world.jpg)

커버리지는 맵에 표면이 있는 광선 중 알파가 0.35 이상이고 깊이 차이가 `max(0.10 m, 0.035 × 맵 깊이)` 이내인 비율이다. 프레임 평균은 **98.28%**, 가장 낮은 프레임은 회차 11.17초의 **86.41%**였다. 이 지표는 지정한 맵에 대한 렌더 깊이와 지지를 측정한다. 입면 외관과 바닥 접합부는 이미지와 영상에서 검토했다.

| 보류 검사 | 시간 (s) | 초기 15뷰 커버리지 (%) | S1 보완 후 (%) | 보완 후 깊이 MAE (cm) |
|---|---:|---:|---:|---:|
| E1 | 1.25 | 97.83 | 97.83 | 7.31 |
| E2 | 4.33 | 97.79 | 97.79 | 9.87 |
| E3 | 6.03 | 99.66 | 99.66 | 4.47 |
| E4 | 8.77 | 99.25 | 99.25 | 4.42 |
| E5 | 11.25 | 88.21 | 88.21 | 7.31 |
| E6 | 14.55 | 99.53 | 99.53 | 4.59 |
| E7 | 18.05 | 99.93 | 99.93 | 4.78 |

S1은 경로의 새 표면 표본을 추가했다. 보류 7뷰에서 늘어난 통과 광선은 0개였고, E5에서 1개가 탈락했다. E5의 탈락 24,981광선은 알파를 모두 통과했다. 이 중 22,936개는 렌더 깊이가 맵보다 멀었고 같은 카페 벽의 가우시안 표본이 있었다. 해당 면만 남긴 진단 렌더에서는 22,936개가 모두 통과했고 이 광선의 깊이 MAE는 21.83→0.76 cm였다. 렌더에서 회차 중 근접 입면의 디테일이 흐려지고, 타일과 다른 시점에서 생성한 입면의 연결선이 남았다. [광선별 원인 집계](evidence/town-ray-diagnosis.json) · [카페 앞면 단독 렌더 비교](evidence/town-foreground-isolation.json)

![회차 E5와 깊이 기준 탈락 마스크. 파랑은 맵보다 먼 깊이, 빨강은 맵보다 가까운 깊이](evidence/town-e5-depth.jpg)

### 실사 프롬프트와 근접 벽면

D는 더 사실적인 벽돌과 창틀 그림자를 요청하고, 창 유리와 문을 벽 안으로 들어가도록 명시했다. B와 D를 동일한 초기 카메라 15개, 시드, 보완 카메라 S1로 전체 생성했다. D는 시작 컷의 창 주변 명암을 잘 만들었고, 코너 C3에서 입면 색이 벽 위쪽으로 번지는 부분이 있었다. 왕복 커버리지는 B가 평균 **98.28%**, 최저 **86.41%**, D가 평균 **98.32%**, 최저 **87.30%**였다. 두 실행 모두 단일 KCLOUD 장치 피크는 **9.24 GB**였다. [두 월드의 왕복 비교](evidence/town-walkthrough-b-d.mp4) · [D 레퍼런스 16장](evidence/town-references-realistic.jpg) · [D 월드](evidence/town-world-realistic.npz) · [D 전체 실행](evidence/town-realistic-metrics.json) · [D의 M1→C3 비교 기록](evidence/town-realistic-prompt-metrics.json)

![같은 코너와 회차 카메라에서 본 흐린 날 프롬프트 B와 실사 프롬프트 D](evidence/town-realism-world.jpg)

벽에서 1.30 m와 1.50 m 떨어진 W1·W2를 사용했다. 카메라 사이 이동은 0.41 m, 방위 차이는 6°다. 시드는 W1 378120, W2 378121이며, W2의 가이드는 W1을 융합한 월드에서 만들었다. 양쪽에서 보이는 카페 벽 위치 8,090개에 대해 DA3 보정 깊이에서 맵 평면 깊이를 빼고 법선 방향 차이로 환산했다. 벽의 전체 원근 기울기가 제거된 뒤에도 깊이 추정 오차와 시점 간 오프셋이 남을 수 있다. W2는 모든 조건에서 새 표본 65개를 추가했다. [고정 포즈](evidence/town-wall-plan.json) · [근접 생성과 DA3 보정 원본](evidence/town-wall-probe-metrics.json) · [법선 잔차 비교](evidence/town-wall-relief.json)

| 프롬프트 | W1 깊이 잔차 폭 (cm) | W2 깊이 잔차 폭 (cm) | 두 뷰 차이 중앙값 (cm) | 바이어스 제거 후 (cm) | 최종 가우시안 오프셋 폭 (cm) |
|---|---:|---:|---:|---:|---:|
| B, 흐린 날 다큐멘터리 | 27.11 | 4.22 | 11.68 | 3.89 | 1.92 |
| C, 페인터리 게임 환경 | 38.74 | 6.75 | 11.37 | 7.73 | 1.53 |
| D, 실사 35 mm | 20.12 | 13.88 | 2.86 | 2.86 | 2.22 |

폭은 P95−P5로 계산했다. 바이어스 제거 후는 두 뷰의 잔차 차이에서 그 차이의 중앙값을 뺀 다음 절댓값의 중앙값을 낸 것이다. D의 깊이 추정은 두 시점에서 더 비슷했다. 최종 가우시안은 맵과 일치하는 작은 오차만 사용하고 법선 이동을 최대 3 cm로 제한해, 창과 문의 깊이는 여전히 주로 색과 그림자로 보인다. 이 비교는 한 입면과 고정 시드에서 추정값의 재현성을 확인하며, 실제 창의 깊이에 대한 정답은 없다.

![같은 두 근접 포즈에서 본 게임풍과 사진풍의 원본 및 벽에 대한 DA3 법선 잔차](evidence/town-wall-comparison.jpg)

### 카페 코너의 DA3 직접 복원

실사 D의 기존 W1·W2 SDXL 출력, 실제 합성 마스크와 저장된 DA3 깊이를 사용했다. 두 입력 카메라와 640×360 내부 파라미터는 사전 실행과 일치한다. 두 비교의 색은 같은 최종 DA3 입력 RGB에서 읽었다. 기존 조건은 비교 입면의 가우시안 위치·공분산·불투명도를 보존했다. 직접 복원은 RGB에서 정한 입면 마스크 안의 DA3 깊이를 2픽셀 간격으로 역투영하고, 국소 깊이에서 법선과 공분산을 초기화했다. 맵은 기존 샷 배치와 뷰어 이동 가이드에 쓰였다. 직접 복원의 깊이 보정과 융합은 고정 카메라와 영상 대응에만 의존했다.

왕복 광류·시차·양의 깊이·재투영 검사를 통과한 대응은 31개였고, 재투영 P90은 1.39 px였다. 이 점의 삼각측량 깊이로 각 DA3 배열의 양의 스케일과 오프셋을 맞췄다. W2의 44,225개 후보 중 14,404개가 W1과 근접한 깊이를 지지했고, 29,815개는 겹치는 곳에서 깊이가 어긋났다. W1 표면을 보존하고 이전 투영 지지가 없던 W2 표본 6개를 추가했다. W2에서 새로 합성한 픽셀은 0.37%였으므로 이 결과는 W1의 추정 깊이에 주로 의존한다.

두 방식 모두에서 누적 불투명도 0.5에 도달한 공통 픽셀을 썼다. RGB에서 가리킨 벽돌 부분에 평가용 수직 평면을 맞춘 뒤, 지정한 창 유리와 문의 깊이가 그 뒤에 있는 정도를 측정했다. 보류 중간 시점에도 같은 요철이 렌더됐다. 데이터셋 정답 깊이를 통한 정확도 평가는 별도다.

| 같은 검사 시점 | 벽돌 뒤 창 깊이, 기존 → 직접 | 벽돌 뒤 문 깊이, 기존 → 직접 |
|---|---:|---:|
| W1 | 1.56 → 4.30 cm | 1.14 → 20.08 cm |
| W2 | 1.75 → 4.61 cm | 1.36 → 19.74 cm |

직접 복원의 RGB에서 벽돌 줄눈과 창틀이 선명해졌다. 표본 수가 2,326개에서 43,722개로 늘었으므로 선명도에는 표본 밀도도 영향을 준다. 옆으로 움직이면 문틀 깊이 경계에 가느다란 틈이 보인다. KCLOUD 단일 GRID A100D-20C에서 두 조건의 gsplat 렌더 장치 전체 피크는 **14.59 GB**였다. [카페 코너 오프라인 뷰어](evidence/cafe-corner-viewer.html) · [입력·보정·융합 기록](evidence/cafe-corner-build.json) · [gsplat 검사 지표](evidence/cafe-corner-render.json)

![카페 코너의 W1과 중간 시점. 왼쪽 두 열은 같은 RGB에서 재구성한 두 월드 렌더이고, 오른쪽은 벽돌 평면 기준 깊이 차이다.](evidence/cafe-corner-depth.jpg)

자작 소도시는 배치 가이드로 초기 이미지를 생성한 뒤 DA3로 표면을 복원하는 추론 사례로 사용한다. 정량 학습·평가에는 기존 자료의 분할을 사용한다. RE10K는 실사 포즈·정합 내부 점검, Replica RGB-D는 깊이와 가림·보완 검증, DL3DV 실외는 시점 쌍과 SDXL 어댑터 평가에 사용한다. [프로토콜과 구현](../worldgen-design.tex)

~~~sh
probe=runs/experiment-04/town-wall-probe
result=runs/experiment-04/cafe-corner-reproduction
python -m reconstruction.town_cafe build "$probe" --output "$result"
python -m reconstruction.town_cafe render "$result" --output "$result/inspection"
~~~

### 카페 코너의 단일 월드 왕복

자작 맵과 프롬프트에서 만든 SDXL 레퍼런스로 초기 가우시안을 만들고, 경로에서 새로 드러난 영역에만 보완 층을 추가했다. 같은 포즈의 복귀 렌더에서 문틀·난간을 확인하고, 고정 검사 포즈에서 새 영역의 지지를 비교했다. 직진, 중간 샷 추가, 우회 경로의 수치와 시드를 실행 보고서에 기록했다. [왕복 실행 보고서](cafe-memory-roundtrip.md) · [왕복 영상](evidence/cafe-memory-roundtrip.mp4)

E5에서는 저장한 출력과 카메라로 각 융합 단계를 재현했다. 깊이 스케일·오프셋과 초기화 범위의 효과, 3D affine 및 가림 검사별 지지 마스크와 후속 비교안을 별도로 기록했다. [E5 커버리지 진단](cafe-memory-e5-diagnosis.md)

같은 D3·B4 RGB와 마스크에서 2뷰 DA3-BASE를 사용하면 고정 월드의 E5 지지가 38.58%에서 88.14%로 올랐다. 스케일만 보정한 조건은 가림 검사에서 두 샷이 탈락했다. 복귀 포즈에서 문틀·난간의 신규 가림은 세 조건 모두 0이었다. [동결 월드의 깊이 보정 비교](cafe-memory-depth-ablation.md)

D3에서 채택한 동일한 가우시안의 affine 전후를 재렌더해 SDXL 회색 입면과 보도 접합부를 추적했다. [D3 입면·보도 접합 진단](cafe-memory-d3-facade.md)

고정 D3에서 두 SDXL 프롬프트로 RGB를 재합성하고, 별도로 벽 하단 깊이만 보정했다. E5 화면 이격과 커버리지, 복귀 가림을 함께 기록했다. [D3 국소 대조와 프롬프트 비교](cafe-memory-d3-local.md)

### 항구 S00→S01 한 구간

첨부 S00·S01 프롬프트와 자작 항구 배치로 새 가우시안 월드를 만들었다. 보류 E4L/R의 화면 지지는 0.85% / 0.59%에서 82.27% / 38.69%로 늘었다. 최종 좌우 공통 대응은 0개였고, 보행 조건은 44개 점 중 4개만 통과했다. 동일 A로 돌아왔을 때 관세청 두 아치의 위치는 유지됐다. [실행 보고서](harbor-s00-s01.md) · [왕복 영상](evidence/harbor-roundtrip.mp4)

### CAT3D와 가림 해제에 따른 새 시점 합성

- **CAT3D**는 장면 전체의 기준 뷰를 만들고 가까운 목표 카메라들을 함께 디노이징한다. 생성한 뷰로 3D를 최적화할 때 관측에서 먼 뷰에 낮은 가중치를 준다. **CAT4D**는 이 모델의 직접 후속으로 시간 조건을 추가했다. 정적 소도시에는 거리와 표면 가시성을 함께 써 가까운 기준 뷰를 묶는 부분을 적용할 수 있다. [CAT3D §§3.1–3.3](https://arxiv.org/abs/2405.10314) · [CAT4D](https://arxiv.org/abs/2411.18613)
- **CAMEO**는 재현한 CAT3D 계열의 뷰 간 어텐션에 기하 대응을 지도했다. RealEstate10K 8만 스텝에서 PSNR이 18.99→19.40 dB였다. **Fillerbuster**는 부분 마스크를 여러 뷰와 함께 조건화하고 3DGS 법선에 정규화를 적용했다. 현 SDXL에는 가림 검사를 통과한 같은 면의 RGB 대응을 우선 사용하고, 뷰 간 어텐션 지도는 해당 모듈을 추가한 모델에서 검증할 수 있다. [CAMEO 표 1](https://openaccess.thecvf.com/content/CVPR2026/html/Kwon_Correspondence-Attention_Alignment_for_Multi-View_Diffusion_Models_CVPR_2026_paper.html) · [Fillerbuster](https://ethanweber.me/fillerbuster/)
- **ViewCrafter**는 가려진 곳이 드러나는 시점을 골라 현재 점군 렌더와 참조 RGB로 생성하고, 결과를 점군에 역투영한다. **MultiDiff**는 깊이 재투영에 성공한 영역에서 초기 노이즈도 공유한다. 현재 가이드에는 먼저 코너 앞·뒤의 가까운 참조 두 장을 깊이로 검증해 합치고, 같은 표면이 두 뷰에 보이는 부분에만 노이즈 공유를 비교할 수 있다. [ViewCrafter §III-D](https://arxiv.org/html/2409.02048#S3.SS4) · [MultiDiff §3](https://arxiv.org/html/2406.18524#S3)
- **Layered Depth Inpainting**은 가림 경계 뒤의 RGB와 깊이를 함께 만든다. **ORCA** 프리프린트는 작은 틈을 재구성한 배경으로 복구하고 큰 미관측 면에 생성 예산을 쓴다. E5에는 앞쪽 표면을 고르는 깊이 합성부터 검증한다. 두 참조 모두에 가렸던 면은 새 배경으로 만들어 두 번째 가까운 시점에서 확인한 뒤 확정한다. [Shih et al.](https://openaccess.thecvf.com/content_CVPR_2020/html/Shih_3D_Photography_Using_Context-Aware_Layered_Depth_Inpainting_CVPR_2020_paper.html) · [ORCA §3.3](https://arxiv.org/html/2609.17450#S3.SS3)

후속 비교에서는 현재의 포즈 15개, 보완 호출 1회, 시드와 보류 궤적을 맞춘다. 새 영역의 커버리지, 기존 면의 재투영 RGB·깊이 오차, 신규 가림, 왕복 영상 및 VRAM을 함께 기록한다.

### 소도시 월드 재현

~~~sh
run=runs/experiment-04/small-town-corner-reproduction
python -m reconstruction.town_prompts docs/experiment-04/town-block.json docs/experiment-04/town-prompts.json \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output "$run/prompts"
python -m reconstruction.town docs/experiment-04/evidence/town-selected-plan.json \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output "$run/generation"
python -m reconstruction.town docs/experiment-04/evidence/town-realistic-plan.json \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output "$run/photorealistic"
python -m reconstruction.town_prompts docs/experiment-04/evidence/town-wall-plan.json docs/experiment-04/town-prompts.json \
  --shots W1 W2 --only-styles B C D --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output "$run/wall"
python -m reconstruction.town_wall "$run/wall" --face 3 --report "$run/wall-relief.json"
python -m reconstruction.town docs/experiment-04/evidence/town-selected-plan.json \
  --world docs/experiment-04/evidence/town-world.npz --output "$run/replay"
~~~

## 전체 월드 벤치마크

**WorldScore-Static**은 공식 초기 조건, 카메라 궤적 및 평가 코드로 실행한다. 원 논문은 WonderWorld, LucidDreamer, Text2Room을 포함한 월드 모델들을 비교했다. 고정 경로에서 카메라 제어, 3D 일관성, 광도 일관성 등을 평가하며, 팀 맵의 왕복 주행에서 측정하는 통행 공간과 맵 준수에 더한다. 일부 장면으로 실행할 때는 장면 ID와 범위를 기록한다. [ICCV 2025 논문](https://openaccess.thecvf.com/content/ICCV2025/html/Duan_WorldScore_A_Unified_Evaluation_Benchmark_for_World_Generation_ICCV_2025_paper.html) · [공식 평가 코드](https://github.com/haoyi-duan/WorldScore)

## 카메라 입력과 깊이 보정 검토안

두 소도시 실행의 생성·검사 카메라에서 월드→카메라 변환과 K가 같았다. 핀홀 K는 640×360에서 수평 화각 80°, 주점 (319.5, 179.5)와 초점거리 381.361 px로 정했다. SDXL은 투영 가이드와 마스크를 사용하고, 단안 DA3 깊이는 지정 K의 초점거리로 환산한다. 앞 표면 깊이의 채택 기준과 창·문 요철, 가려진 배경 보완의 검증 설계를 정리했다. [카메라와 깊이 보정 검토안](depth-correction-plan.md)

## 저장 월드의 앞 표면 깊이 비교

KCLOUD에서 흐린 날 사진풍 B와 실사 D의 저장 가우시안을 같은 640×360 카메라로 다시 렌더했다. 각 월드의 초기 기준 이미지 15장과 보완 S1이 반영된 저장본을 사용했다. 검사 E1–E7과 왕복 236프레임에서 한 번의 gsplat 1.5.3 래스터로 RGB와 알파를 공유했다. 비교한 깊이는 기존 기대 깊이(ED), 누적 불투명도 0.5에 처음 도달하는 가우시안의 중심 깊이, 그리고 같은 가우시안의 법선 평면 교차 깊이다. 0.5 미도달 광선에는 ED를 유지했다. 검사 14장의 RGB는 기존 저장 렌더와 픽셀 단위로 일치했다.

커버리지는 맵 표면 광선 중 알파 0.35 이상이면서 깊이 오차가 `max(0.10 m, 0.035 × Z)` 이내인 비율이다. 새 앞쪽 오류는 기존 ED에서 앞쪽 오류가 아니었던 광선이 그 허용폭보다 카메라 쪽으로 나온 경우다. 고정 검사점에서 E5 95% 이상, 다른 뷰별 최대 손실 0.5%p, 새 앞쪽 오류 0.5% 이하를 적용했다. 두 후보 모두 통과했다.

| 고정 뷰 | B ED | B 0.5 중심 | B 법선 평면 | D ED | D 0.5 중심 | D 법선 평면 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 97.83% | 98.54% | 99.40% | 97.96% | 98.61% | 99.46% |
| E2 | 97.79% | 98.71% | 98.87% | 97.80% | 98.63% | 98.78% |
| E3 | 99.66% | 99.67% | 99.67% | 99.66% | 99.67% | 99.67% |
| E4 | 99.25% | 99.23% | 99.28% | 99.34% | 99.33% | 99.34% |
| E5 | 88.21% | **99.44%** | 99.44% | 88.87% | **99.40%** | 99.40% |
| E6 | 99.53% | 99.30% | 99.30% | 99.51% | 99.46% | 99.34% |
| E7 | 99.93% | 99.95% | 99.95% | 99.93% | 99.95% | 99.95% |

E5에서 ED가 표면 뒤로 과대 추정한 광선은 B 22,936개, D 21,477개였으며 0.5 중심 깊이에서 둘 다 0개로 줄었다. 알파 기준을 통과한 광선의 깊이 MAE는 B 7.31→4.63 cm, D 7.35→4.69 cm다. P90은 각각 14.57→5.99 cm, 15.17→5.93 cm다. 맵의 깊이 경계 3픽셀 안에서 3 m를 넘게 앞쪽으로 벗어난 광선은 B 485→515개, D 528→535개였다. 이 긴 꼬리도 반영하는 RMSE는 B 26.69→31.05 cm, D 28.64→31.72 cm였다.

![E5의 같은 RGB와 깊이 판정 마스크. 파랑은 너무 멀고 빨강은 너무 가까운 깊이다.](evidence/town-depth-comparison.jpg)

| 왕복 236프레임 | B ED | B 0.5 중심 | B 법선 평면 | D ED | D 0.5 중심 | D 법선 평면 |
|---|---:|---:|---:|---:|---:|---:|
| 평균 커버리지 | 98.28% | 99.05% | 99.22% | 98.32% | 99.05% | 99.22% |
| 최저 커버리지 | 86.41% | 94.72% | 94.73% | 87.30% | 94.56% | 94.57% |
| 신규 앞쪽 오류의 프레임별 최댓값 | — | 0.221% | 0.202% | — | 0.135% | 0.176% |

ED의 최저는 두 월드 모두 프레임 134(11.17초)였다. 이 프레임은 0.5 중심 깊이에서 B 99.67%, D 99.61%에 도달했다. 남은 최저는 반환 구간 프레임 199(16.58초)이며, 알파 부족은 맵 광선 188,461개 중 B 8,505개, D 8,489개였다. 이 위치에서는 보이는 표면의 렌더 지지가 부족하다. 0.5 중심 깊이의 기존 프레임 대비 최대 손실은 B 0.185%p(104번), D 0.184%p(90번)였다. 왕복 전체에서 알파를 통과했으나 0.5에 도달하지 못한 광선은 B 9,300개, D 9,396개였으며 각 월드 맵 광선 표본의 약 0.02%다.

![왕복 프레임 199의 알파 부족 영역. 노랑 띠가 같은 위치에 남아 있다.](evidence/town-depth-route.jpg)

법선 평면은 중심 깊이보다 평균 경로 커버리지를 약 0.17%p 높이고 E5 P90을 B 2.62 cm, D 2.86 cm로 낮췄다. E6의 전체 MAE도 두 월드에서 1.6 cm 수준으로 낮아졌다. 다만 E6의 4 m 안쪽 벽 중 입사각 코사인이 0.55 미만인 2,072개 광선에서 P90은 B 11.08→11.91 cm, D 7.33→10.96 cm로 높아졌다. 기존 공유 실행의 왕복 뷰당 중앙 시간은 기본 렌더 25.9–27.9 ms, 0.5 깊이 읽기 추가 18.4–21.1 ms, 평면 계산 추가 30.0–31.3 ms였다.

#### 공유 GPU와 단독 렌더의 VRAM

RL의 GPU 점유가 해제된 뒤 같은 KCLOUD GRID A100D-20C에서 B와 D를 한 번에 하나씩 다시 렌더했다. 같은 NPZ 월드와 카메라, gsplat 1.5.3, 세 깊이 계산 조건을 유지했다. 각 월드에서 검사 E1–E7과 왕복 236프레임의 커버리지·깊이·가림 지표가 공유 실행과 모두 일치했다.

| 실행 | 월드 | CUDA 장치 시작 (GB) | CUDA 장치 피크 (GB) | PyTorch 할당 피크 (GB) | PyTorch 예약 피크 (GB) | 렌더 프로세스 NVML 피크 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 공유 GPU | B | 12.82 | 14.35 | 0.46 | 1.01 | — |
| 공유 GPU | D | 13.26 | 14.50 | 0.45 | 1.01 | — |
| 단독 렌더 | B | 3.18 | 4.27 | 0.46 | 1.01 | 1,452 |
| 단독 렌더 | D | 3.18 | 4.27 | 0.45 | 1.01 | 1,452 |

장치 값은 CUDA 전체 용량에서 가용량을 빼서 구했다. 재실행 전후 GPU 사용률은 연속 네 표본에서 0%였다. 기존 CUDA 컨텍스트 두 개의 NVML 점유는 각 532 MiB로 전체 표집 동안 일정했다. 장치 값에는 이 점유가 포함되며, 렌더 PID만의 NVML 피크는 두 월드 모두 **1,452 MiB(1.52 GB)**였다. [메모리 원본 피크와 실행 검증](evidence/town-depth-vram.json)

이 맵의 이동 보완에는 **0.5 중심 깊이**를 기본 후보로 두고 법선 평면은 깊이 정밀도 대조에 쓴다. 이 검증은 이미 생성된 표면의 맵 일치도를 측정한다. 두 벽 경계의 큰 오차와 낮은 알파 구간은 별도의 보완 대상이다. D의 첫 왕복 실행은 CUDA 오류로 중단됐다. 같은 입력으로 재실행을 완료했고, 이후 법선 평면 추가 실행에서도 ED와 중심 깊이 지표가 전 프레임에서 일치했다. [B 검사·프레임별 지표](evidence/town-depth-B.json) · [D 검사·프레임별 지표](evidence/town-depth-D.json)

~~~sh
evidence=docs/experiment-04/evidence
run=runs/experiment-04/town-depth-reproduction
python -m reconstruction.town_depth "$evidence/town-selected-plan.json" \
  "$evidence/town-world.npz" "$evidence/town-metrics.json" --compare-planes --output "$run/B"
python -m reconstruction.town_depth "$evidence/town-realistic-plan.json" \
  "$evidence/town-world-realistic.npz" "$evidence/town-realistic-metrics.json" --compare-planes --output "$run/D"
~~~

각 출력에는 검사별 RGB, 알파·깊이 원본 배열 및 경로의 최저 커버리지·최대 손실·최대 신규 앞쪽 오류 프레임의 진단이 있다. `--inspection-only`는 고정 검사 E1–E7을 실행한다.

## 재현

DA3METRIC-LARGE, SDXL Base FP16, CUDA PyTorch, Diffusers 0.35.2, PEFT 0.17.1과 Replica 자료를 준비한다. `REPLICA_TEST`는 실험 3에서 받은 Apartment-0과 Hotel-0의 상위 폴더다. 각 명령은 프로젝트 루트에서 실행한다.

~~~sh
result=runs/experiment-04/replica-lora
mkdir -p "$result"
python -m reconstruction.lora_replica_fetch "$result"
python -m reconstruction.lora_pairs "$result/data" "$result/replica-scenes.json" \
  --test-data "$REPLICA_TEST" \
  --test-plans docs/experiment-03/replica/apartment-plan.json docs/experiment-03/replica/hotel-plan.json \
  --da3 "$DA3_DIR" --output "$result/pairs"
python -m reconstruction.lora train "$result/pairs" --sdxl "$SDXL_DIR" \
  --steps 300 --development-interval 100 --output "$result/training"
python -m reconstruction.lora evaluate "$result/pairs" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --adapter "$result/training/adapter" --output "$result/evaluation"
~~~

같은 시점 쌍과 최종 갱신 수로 학습률 warmup을 비교한다. `pairs`는 위에서 준비한 시점 쌍 디렉터리다.

~~~sh
trial=runs/experiment-04/replica-lora-warmup-reproduction
pairs=runs/experiment-04/replica-lora/pairs
python -m reconstruction.lora train "$pairs" --sdxl "$SDXL_DIR" --steps 300 \
  --development-probes 10 30 --warmup-steps 0 --save-final --output "$trial/control"
python -m reconstruction.lora train "$pairs" --sdxl "$SDXL_DIR" --steps 300 \
  --development-probes 10 30 --warmup-steps 30 --save-final --output "$trial/warmup"
python -m reconstruction.lora evaluate "$pairs" --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" \
  --baseline-adapter "$trial/control/final-adapter" --adapter "$trial/warmup/final-adapter" \
  --output "$trial/evaluation"
~~~

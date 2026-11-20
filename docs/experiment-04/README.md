# 실험 4. SDXL 시점 쌍 검증과 자작 소도시 월드

자작 맵에서 초기 이미지부터 만든 SDXL Base 소도시 기준선과 왕복 렌더가 있다. [소도시 월드 결과](#자작-소도시-월드)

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

두 소도시 실행의 생성·검사 카메라에서 월드→카메라 변환과 K가 같았다. 핀홀 K는 640×360에서 수평 화각 80°, 주점 (319.5, 179.5)와 초점거리 381.361 px로 정했다. SDXL은 투영 가이드와 마스크를 사용하고, 단안 DA3 깊이는 지정 K의 초점거리로 환산한다. 다음 깊이 비교는 같은 가우시안에서 누적 불투명도 기준으로 앞면 깊이를 읽는 실험이다. 채택 기준과 이후 창·문 요철, 가려진 배경 보완의 검증은 별도로 정리했다. [카메라와 깊이 보정 검토안](depth-correction-plan.md)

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

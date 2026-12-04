# 공유 잠재 파노라마로 만드는 프롬프트 기반 3D 장면

프롬프트로 만든 가우시안 장면에서 시점 간 일관성을 어느 단계에서 맞춰야 하는지 비교한 KAIST CreativeGen 프로젝트입니다. 20 GB KCLOUD vGPU 한 장으로 두 마을과 사진풍 목초지를 생성하고 렌더했습니다.

[English](README.md) · [제출용 코드·데이터 ZIP](submission/CreativeGen-source-data.zip) · [묶음 구성](submission/README.md#source-and-data-package) · [재현 방법](submission/README.md#reproduce-on-kcloud) · [FastGen 결과](submission/experiments/fast_gen/README.md) · [카메라 이동 범위 확장](docs/wider-motion.md)

**메인 결과는 3D 장면의 카메라 이동 범위 확장입니다.** 세 장면의 회전 한계는 ±15°에서 ±50°로 늘었습니다. FastGen은 기존 평면 12스텝과 넓은 원통 6스텝을 대표 비교로 제공합니다. [범위·형태 보존 그래프와 FastGen 영상](docs/results.md)

## 대표작 12초 투어

| 지브리풍 차밭 마을 | 일본 애니풍 골목 |
| --- | --- |
| [![차밭 마을에서 돌담과 집을 지나 계단식 밭을 보는 투어](docs/media/tea-terraces-tour.webp)](submission/candidates/ghibli-tea-valley/tour.mp4?raw=true) | [![일본풍 골목으로 들어가며 양쪽 처마를 살피는 투어](docs/media/indigo-lane-tour.webp)](submission/candidates/anime-indigo-lane/tour.mp4?raw=true) |
| [원본 MP4](submission/candidates/ghibli-tea-valley/tour.mp4?raw=true) · [SuperSplat PLY](submission/candidates/ghibli-tea-valley/scene.ply) | [원본 MP4](submission/candidates/anime-indigo-lane/tour.mp4?raw=true) · [SuperSplat PLY](submission/candidates/anime-indigo-lane/scene.ply) |

두 투어 모두 카메라가 장면 안으로 들어가며 좌우를 둘러봅니다. 차밭은 과슈와 수채화 질감으로, 골목은 처마와 벽의 선이 또렷한 셀 셰이딩으로 표현했습니다. [대표작 파일](submission/candidates/README.md) · [목초지 비교 영상](submission/comparison/meadow/comparison.mp4)

## 연구 질문

좌우 확장이 디노이징 중에 이미지 상태를 공유하고 하나의 깊이 스케일로 3D에 들어가면 시점 전환이 더 자연스러워지는가를 봤습니다. 독립적으로 생성한 뒤 RGB와 깊이를 정합하는 방식과 같은 카메라 경로에서 비교했습니다. 실제 벽의 경계 때문에 접합부 점수가 오른 사례도 측정 위치까지 추적했습니다. [설정과 비교 기록](submission/evidence/unified/selection.json)

겹치는 디퓨전 창과 파노라마 기반 가우시안 생성은 선행연구에도 있습니다. 이번 과제는 원본을 보존하면서 짧은 이동 경로를 생성하는 문제에서 두 단계를 결합하고, 어느 조건에서 지표와 육안 평가가 갈리는지 기록했습니다. 현재 비교는 파이프라인 전체의 효과를 측정합니다. 차밭 마을에서 기하를 고정한 디노이징 비교와 RGB·원시 깊이를 고정한 깊이 스케일 비교를 실행했습니다. 가려짐을 고려해 시점 사이의 같은 표면을 추적하면 구조 경계와 접합부를 함께 평가할 수 있습니다. [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [SyncTweedies](https://arxiv.org/abs/2403.14370) · [DreamScene360](https://arxiv.org/abs/2404.06903)

## 전체 모델 구성

![원본 이미지, 두 확장 창의 공동 디노이징, 깊이 보정 및 가우시안 렌더 경로](submission/figures/unified/model-overview.png)

SDXL Base가 앵커 이미지를 만들고, 512픽셀 겹치는 두 창이 하나의 잠재 상태를 갱신합니다. Depth Anything V2로 앵커와 파노라마의 깊이를 추정하고, 보호한 영역의 깊이 비율 중앙값으로 파노라마를 보정합니다. 보정된 RGB-D를 역투영해 가우시안 씬을 얻습니다. [파이프라인 코드](submission/synchronized_scene.py) · [전체 프롬프트와 설정](submission/inputs/unified-scene.json)

## 차밭 마을의 실제 생성 흐름

![차밭 마을의 SDXL 앵커부터 RGB 파노라마, 보정 깊이, 정면과 오른쪽 가우시안 렌더까지](submission/figures/unified/ghibli-tea-valley/workflow-detail.jpg)

같은 차밭 마을에서 뽑은 여섯 단계입니다. 위쪽에 원본과 겹치는 확장 창, 아래쪽에 보정 깊이와 3DGS의 정면·측면 렌더를 배치했습니다. [단계별 상세 설명](submission/README.md#tea-terraces-workflow)

## 같은 카메라 경로에서 비교

![차밭 마을, 일본풍 골목, 목초지를 정면과 좌우 시점에서 비교한 보고서 그림](submission/figures/unified/three-scenes.jpg)

| 장면 | 커버리지, 독립 생성 → 공유 파노라마 | 기존 접합부 RGB 차이 |
| --- | ---: | ---: |
| 차밭 마을 | 99.718% → 99.948% | 15.64 → 7.30 |
| 일본풍 골목 | 99.767% → 99.839% | 30.32 → 34.86 |
| 목초지 | 99.919% → 99.999% | 19.18 → 4.99 |

커버리지는 공통 97프레임에서 측정했습니다. RGB 차이는 기존 접합부의 고정 좌표를 사용합니다. 일본풍 골목의 오른쪽 시점에서 그 위치에 밝은 벽과 어두운 기둥이 걸리면서 전체 점수가 올랐습니다. [측정 위치 그림](submission/figures/unified/anime-indigo-lane/join-diagnostic.jpg) · [시점별 재측정](submission/evidence/unified/indigo-lane-join-diagnostic.json)

## 차밭 마을 통제 실험

같은 12초 투어의 289개 시점에서 비교했습니다. 기하를 고정하면 공동 디노이징에서 접합부 RGB 차이가 9.55 → 8.77로 줄었습니다. RGB와 원시 깊이를 고정하면 단일 깊이 스케일에서 8.97 → 8.77로 줄었고, 검증용 앵커 깊이와의 오차는 소폭 커졌습니다. [디노이징 비교 영상](submission/comparison/tea-terraces/denoising.mp4) · [깊이 정합 비교 영상](submission/comparison/tea-terraces/depth-alignment.mp4) · [측정치와 통제 조건](submission/comparison/tea-terraces/README.md)

## KCLOUD에서 재현

제출 폴더의 설정과 명령으로 두 대표 장면과 목초지를 생성할 수 있습니다. 동기화 방식으로 장면을 생성할 때 측정한 GPU 메모리 최고치는 16.21 GiB입니다. [환경과 실행 방법](submission/README.md#reproduce-on-kcloud)

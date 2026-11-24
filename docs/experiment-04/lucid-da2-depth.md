# 같은 항구 62장에서 DA2와 DA3 깊이 비교

**DA2는 회전한 두 영상의 깊이를 더 일관되게 예측했다. 항구 지도에서 건물을 제 위치에 놓는 성능은 하락했다.** 같은 카메라에서 각각의 원 깊이와 실제 3D를 비교할 수 있다. [DA2 갤러리](../../runs/experiment-04/harbor-lucid-map/map-first-da2/index.html) · [DA3 갤러리](../../runs/experiment-04/harbor-lucid-map/map-first/index.html) · [같은 세 포즈의 비교 그림](../../runs/experiment-04/harbor-lucid-map/map-first-da2/depth-comparison.png)

## 무엇을 바꿨나

Depth Anything V2는 합성 영상의 깊이 정답으로 교사를 훈련하고 대규모 실제 사진에 붙인 의사 레이블로 학생 모델을 학습했다. 공개 미터 깊이 모델은 실내용을 Hypersim, 야외용을 Virtual KITTI 2로 별도 미세조정했다. 여기서는 항구에 **DA2 Metric Outdoor Large**, Hypersim에 Indoor Large와 Outdoor Large를 모두 적용했다. 합성 훈련 장면과 SDXL이 그린 항구가 얼마나 비슷한지는 실험으로 확인해야 한다. [DA2 논문](https://arxiv.org/abs/2406.09414) · [저자의 metric 학습 설명](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)

- SDXL로 미리 그린 62장, 번호 지도, K·카메라 포즈, 포즈 순서, 각 참조 파일의 SHA-256이 두 실험에서 동일하다. DA2에는 별도 하늘 출력이 없어 같은 DA3 하늘 마스크를 양쪽의 유효 영역에 적용했다. DA2만으로 하늘 분리까지 하는 전체 교체 실험과는 범위가 다르다.
- DA3METRIC-LARGE와 DA2 Metric Large를 동결해 축 깊이만 추정했다. DA3는 종전 공식 전처리와 초점거리 환산을 사용했다. DA2는 해당 모델 카드의 전처리와 미터 출력을 사용했다. 항구에서 실제 네트워크 입력 크기는 DA3 504×280, DA2 518×294, 등록·평가는 공통 384×216이었다. DA2 야외 가중치의 출력 상한은 80m, 실내 가중치는 20m다. [야외 가중치](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) · [실내 가중치](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf)
- 지도는 SDXL 배치 조건으로 사용했다. 두 모델 모두 같은 지면·회전 척도 추정, 다중 시점 융합, 7cm 복셀 대표점 선택, 222스텝의 장면별 가우시안 최적화를 거쳤다. 과제의 비생성 모델 사용 항목에 비추어 DA2의 사용 기능은 생성 RGB의 깊이 분석이다. 가중치 리비전·SHA와 입력 해시를 저장했다. [과제 규정](https://generative-models.kaist.ac.kr/creativegen/#2-non-generative-models) · [항구 DA2 실행 명세](../../runs/experiment-04/harbor-lucid-map/map-first-da2/model.json) · [실내 실행 명세](../../runs/experiment-04/harbor-lucid-map/map-first-da2/hypersim/Indoor/model.json)

## 항구의 실제 결과

| 측정 | DA3 Metric Large | DA2 Metric Outdoor Large |
|---|---:|---:|
| 제자리 회전 시 같은 광선의 원 깊이 평균 상대 차이 ↓ | 50.72% | **23.24%** |
| 8×8 타일 절반으로 척도를 맞춘 뒤 나머지 광선의 평균 상대 차이 ↓ | 21.34% | **14.14%** |
| 별도 49포즈 화면 지지 ↑ | 2,042,045 / 4,064,256 (50.24%) | **2,663,664 / 4,064,256 (65.54%)** |
| 건물을 향한 중앙 광선 중 지도 윤곽 0.75m 이내에 지상 표면이 온 비율 ↑ | **76,790 / 187,392 (40.98%)** | 35,487 / 187,392 (18.94%) |
| 양쪽이 지지하는 2,442,191개 비하늘 픽셀의 참조 RGB MAE ↓ | 0.09584 | 0.09446 |
| 최종 가우시안 | 96,215 | 86,489 |

회전 검사는 같은 카메라 중심의 31쌍이다. 앞선 RGB와 일치하는 픽셀만 남기고 원래 카메라 축과 새 카메라 축 사이의 각도 차이를 보정했다. 척도 추정에 쓰지 않은 401,338개 광선에서 원 깊이와 척도 보정 후 차이를 같은 분모로 계산했다. 이는 깊이의 **시점 간 일관성**이다. 창작 항구에는 절대 거리 정답이 없다. [회전 쌍별 공통 광선과 척도](../../runs/experiment-04/harbor-lucid-map/map-first-da2/pan-depth.json)

DA2는 49개 검사 화면에서 621,619픽셀을 순증시켰다. 목표 구역에 들어온 중앙 광선 비율은 도서관 44.8% → 12.4%, 부두 창고 50.8% → 3.5%, 등대 50.4% → 49.6%였다. 돛 제작소는 12.3% → 25.9%로 올랐다. 이 위치 지표는 표면의 실제 건물 종류를 판별하지 않는다. 카메라마다 맞춘 깊이 척도의 중앙값은 DA3 1.03배, DA2 0.37배였다. 서로 다른 위치의 689쌍에서 두 방식 모두 삼각측량에 필요한 상호 영상 특징 6개를 얻은 쌍이 0개였다. 따라서 이번 실험은 깊이가 회전 일관성의 병목이었음을 보여주면서, 다른 위치에서 같은 외벽을 식별하고 전역 거리를 맞추는 문제가 남았음을 보여준다. [49개 검사 포즈·장소별 결과](../../runs/experiment-04/harbor-lucid-map/map-first-da2/comparison.json) · [포즈별 깊이 척도와 융합](../../runs/experiment-04/harbor-lucid-map/map-first-da2/registration.json)

## Hypersim 정답 깊이와 비교

공식 검증 두 장면·시험 두 장면에서 장면당 두 경로를 사용했다. ‘원 RGB’는 원래 장면 영상에서 바로 추정한 깊이다. ‘SDXL 가림 해제’는 원래 가려졌다가 드러나 SDXL이 편집한 같은 광선에 대해 기존 투영으로 척도와 경계 잔차까지 맞춘 깊이다. 시작 월드의 DA3 투영과 실제 SDXL 편집 그림을 두 방식에 동일하게 제공했다. 모든 수치는 미터 단위 MAE이며, 정답은 가림 해제 광선 선택과 채점에 사용했다.

| 분할·장면 | 원 RGB DA3 | 원 RGB DA2 실내 | 가림 해제 광선 | SDXL 가림 해제 DA3 | DA2 실내 | DA2 야외 |
|---|---:|---:|---:|---:|---:|---:|
| 검증 ai_003_010 | **0.502** | 1.220 | 16,577 | **0.244** | 0.261 | 0.289 |
| 검증 ai_004_003 | **0.305** | 1.189 | 2,263 | 1.988 | 1.895 | **1.509** |
| 시험 ai_001_010 | **0.415** | 1.230 | 22,389 | 0.986 | **0.888** | 1.033 |
| 시험 ai_003_007 | 3.867 | **2.736** | 591 | **1.830** | 1.873 | 2.050 |

SDXL 가림 해제 영역에서 DA2 실내용은 네 장면 중 두 곳에서 MAE를 줄였다. 원 RGB에서 DA2 실내용의 우위는 한 곳이었다. AI 생성 표면의 오차에는 생성한 외관이 원 장면과 다른 효과도 들어간다. 실내용 DA2가 Hypersim에서 미세조정됐으므로 이 결과는 같은 데이터 도메인 안에서의 비교다. [원 RGB·원 깊이·척도만·경계 보정·AbsRel·10% 이내율과 분모](../../runs/experiment-04/harbor-lucid-map/map-first-da2/hypersim/comparison.json)

## 재현

`worldgen/`에서 기존 `lucid_pipeline`에 `--add-da2`를 붙이면 같은 2D 참조로 DA2 월드도 만든다. 이번 비교에 사용한 공식 가중치는 `/private/tmp/harbor-public-models/DA2-Metric-Outdoor-Large`와 `DA2-Metric-Indoor-Large`에 있다. 단계별 실행은 아래와 같다.

```sh
RUNPY=/private/tmp/harbor-public-models/venv/bin/python
"$RUNPY" -m reconstruction.lucid_da2 outdoor --device mps
"$RUNPY" -m reconstruction.lucid_da2 indoor --device mps
"$RUNPY" -m reconstruction.lucid_da2 bench-score
"$RUNPY" -m reconstruction.lucid_reference_fusion --root runs/experiment-04/harbor-lucid-map/map-first-da2
"$RUNPY" -m reconstruction.lucid_export --da2
"$RUNPY" -m reconstruction.lucid_da2_eval
```

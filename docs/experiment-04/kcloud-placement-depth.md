# 항구의 포즈별 생성과 깊이 ablation

2026-11-24 · 영어 배치 조건을 사용하는 KCLOUD 실행

이번 실험의 단위는 **카메라 위치 두 곳과 위치당 방향 두 개**다. 원래 맵의 1,024개 포즈와 시드를 유지하고 D001-01, D001-02, D083-05, D083-06 순서로 실험한다. 두 위치는 약 4.30m 떨어져 있다. 새 시점의 RGB와 깊이를 검사할 때는 같은 위치의 회전, 다른 위치로의 이동, 누적 월드에서 한 번도 입력하지 않은 중간 포즈를 구분한다. [포즈와 시드](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/poses.json)

**맵이 SDXL에 전달하는 정보**는 보일 것으로 예상되는 영어 장소 이름과 화면 좌·중·우 구역이다. 1,024개 조건의 3,779개 이름별 배열을 검사했다. 각 배열은 세로로 일정하며, 같은 구역의 배열은 장소 종류와 관계없이 바이트 단위로 동일하다. 첫 포즈는 중앙에 Customs Hall, 오른쪽에 Quay Warehouse, bay, promenade를 둔다. 계획 뷰어의 도형은 사람이 배치를 확인하는 용도다. 3D 표면의 색은 SDXL RGB에서, 위치는 DA 깊이와 카메라 보정값에서 얻는다. [영어 배치도](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/index.html) · [조건 생성 코드](../../reconstruction/harbor_camera_brief.py)

**생성 순서.** 첫 이미지는 SDXL Base 1.0과 팀 LoRA로 1536×864에서 직접 샘플링한다. 제자리에서 회전하면 같은 시선의 RGB를 호모그래피로 옮긴다. 이동하면 누적 3DGS를 CUDA로 렌더하고 알파 0.8 이상인 표면의 깊이를 과거 RGB-D로 역투영한다. 이전 카메라 깊이와 8% 이내로 맞는 내부 픽셀에서 원본 색을 읽는다. 해당 위치의 이전 방향에서 확실하게 본 픽셀을 우선하고, 남은 픽셀을 SDXL로 인페인팅한다. 완성한 각 RGB에 DA2 Outdoor를 다시 적용한다. 384×216에서 겹치는 표면의 깊이를 보정하고, 기존 관측보다 앞으로 튀는 신규 가우시안을 제외한다. 네 뷰를 융합한 월드는 XYZ를 고정하고 색을 32단계 최적화한다. [생성·융합 코드](../../reconstruction/harbor_kcloud_placement.py)

## 이번 KCLOUD 월드

[생성 참조 네 장](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/index.html) · [3D 뷰어](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/world/viewer.html) · [KCLOUD 이동 렌더](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/world/walk.webp) · [깊이 ablation 전체 결과표](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/results.md)

네 RGB-D를 융합한 가우시안은 18,221개다. D001에서 회전했을 때 561,906픽셀, D083으로 4.30m 이동했을 때 368,000픽셀을 기존 관측에서 가져왔다. 마지막 뷰는 제자리 회전 561,906픽셀과 다른 위치에서만 지지된 168,808픽셀을 사용했다. 네 뷰 모두 확정한 영역의 최종 합성 RGB 변경은 0픽셀이다. D001-01을 동일 KCLOUD에서 같은 조건으로 다시 샘플링했을 때 PNG SHA-256이 일치했다. 저장 월드를 다시 렌더했을 때도 모든 채널의 최대 차이는 0/255였다. 두 위치 중간의 768×432 렌더에서 알파 0.8을 넘는 픽셀은 **220,429/331,776 (66.44%)**였다.

원본을 직접 확인하면 D001의 두 방향은 석벽 일부를 공유한다. 회전 경계에서 하늘·벽의 색이 끊기고, D083-05에서는 이전 뷰에서 가져온 지붕 조각과 새로 생성된 수평선이 서로 다른 높이에 놓인다. D001-02에서 경계 양쪽 인접 픽셀의 채널 평균 절대 차이는 6.33/255, 같은 지점에서 3픽셀 안쪽·바깥쪽의 비교값은 1.64/255였다. D083-05에서는 16.71 대 1.96/255였다. 중간 렌더에는 수면의 가로 줄무늬와 지붕의 빈틈이 남았다. 이 결과로는 영어 장소별 건물 정체성이나 항구 전체의 연결성을 확인할 수 없다. [변환 후 D083-05 원본](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/world/D083-05.png) · [중간 포즈 렌더](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/world/novel.png)

## 깊이 실험 설계

| 실험 | 고정한 항목 | 바꾸는 항목 | 측정 |
|---|---|---|---|
| Hypersim 검증 2장면과 시험 2장면 | 기존 장면 분할, 카메라 K, RGB, 축 깊이 정답, 유효 광선 | DA3 Metric, DA2 Indoor·Outdoor, 기존 미터 감독·Pearson 추가·줌 증강 추가 체크포인트 | 장면별 AbsRel, MAE·RMSE(m), bias(m), Pearson, δ1. 장면 안에서는 프레임별 지표의 평균 |
| 새 항구 보류 뷰 | KCLOUD RGB, 포즈, 소스 3장, 3픽셀 초기화 간격, 32스텝 | 깊이 추정기·보정기, 전역·국소 정렬, 같은 표면 삼각측량, XYZ 고정·학습 | D083-06 비하늘 지지, 새로 생성한 영역의 지지, 공통 지지 RGB MAE, 이전 두 방향의 광선 앞에 새로 나타난 픽셀 |
| 렌더 깊이 | 완성된 동일 월드·카메라·알파·RGB | 기대 깊이(ED), 누적 알파 0.5의 중심 깊이, 해당 표면의 광선·평면 교차 깊이 | 같은 지지 광선에서 소스 DA2와의 차이. 항구의 미터 정확도는 Hypersim에서 별도 측정 |

DA3-BASE 단안·포즈 2뷰·포즈 3뷰는 상대 깊이를 출력한다. 새 항구에서는 각 추론 묶음의 **소스 DA2**로 공통 척도를 정한다. 두 시점 조건에는 서로 다른 위치가 들어간다. D083-06의 RGB는 깊이 피팅, 융합, 최적화에 쓰지 않는다. 다만 그 RGB 자체가 앞선 참조로부터 일부 재투영된 생성 영상이므로, 새로 생성한 영역의 지지와 공통 지지의 RGB 차이도 함께 기록한다. 조건마다 최종 가우시안 수가 달라지며 이를 결과에 보고한다. [평가 코드](../../reconstruction/harbor_kcloud_depth_suite.py)

### 실측에서 바뀐 것

- 원 줌의 Hypersim 시험 ai_001_010에서 DA2 Outdoor의 AbsRel은 2.614, 미터 감독 0.366, Pearson 추가 0.345, 줌 추가 0.332였다. ai_003_007은 같은 순서로 0.310, 0.585, 0.582, 0.591이었다. 네 가지 조건은 같은 RGB와 같은 픽셀에서 비교했다. 데이터 도메인도 영향을 줬다. DA3 Metric과 DA2 Indoor의 AbsRel은 두 장면에서 각각 0.149 대 0.281, 0.514 대 0.154였다.
- 항구의 32조건에서 보류 D083-06의 비하늘 판정 광선은 82,783개였다. 원 DA2 Outdoor+겹침 정렬은 49,688개(60.0%), DA3 Metric+같은 정렬은 65,996개(79.7%)를 지지했다. SDXL이 새로 그린 영역의 지지도 11,734→23,474/37,168로 늘었다. 전체 조건이 지지한 4,927개 광선의 RGB MAE는 0.0391→0.0496이었다. 새로 그린 위치에 3D가 많아져도 참조 외관 오차는 커질 수 있다.
- 이전 두 방향에서 모든 조건이 원래 지지한 공통 광선 60,006개를 고정했다. DA2에서 같은 색·미터·Pearson 손실로 XYZ 고정과 학습을 바꾸면 앞당겨진 광선이 175→651개, 기존 지지 소실은 0→7,417개였다. 이동한 중심은 각 조건의 원자료에 기록했다.
- D001에서 D083으로 이동하는 두 쌍은 각각 상호 특징 11개와 10개 중 6개씩이 두 카메라의 재투영 검사를 통과했다. 양쪽 원 깊이까지 통과한 대응은 모두 0개였다. 깊이 검사를 풀면 삼각측량 깊이/DA2 중앙값은 D083 쪽에서 0.67, 0.71배였지만, 독립적인 국소 평면 지지가 있는 대응은 여전히 0개였다. 소수의 복사된 패치 대응만으로 같은 건물 표면을 독립 확인할 수는 없다. [대응점 단계별 실측](../../runs/experiment-04/harbor-lucid-map/dense-1024/labeled-camera-plan/kcloud-sector-world/ablation/tracks.json)

## 앞선 깊이 방법 전체를 비교할 때의 기준

아래는 기존에 **각 방법이 실제로 평가된 데이터·분모에서의 대조**다. 별도 입력이 필요한 방법의 원자료, 체크포인트 선택, 실패한 결과까지 연결했다. 새 항구의 보류 점수와 원 벤치의 성능은 각 표의 실험 단위로 읽는다.

| 단계 | 포함한 대조 | 원래 실험에서 확인한 차이 |
|---|---|---|
| 카메라·미터 단위 | 단안 DA3의 처리 초점거리 환산, 고정 카메라 역투영, 척도만, 척도+오프셋, 3D affine, 입력·평가 포즈 분리 | 침실과 RE10K에서 같은 카메라로 map/관측 피팅과 affine을 검사했다. 자작 침실의 맵 거리 감독은 배치 제한이 있는 이번 항구로 이전하면 안 된다. [침실·RE10K](../experiment-02/README.md) · [보류 뷰·Replica](../experiment-03/README.md) |
| 단안과 포즈 조건 깊이 | DA3 Metric, DA3-BASE 단안, 두 뷰, 세 뷰. 입력 특징점 삼각측량 척도와 신뢰도 검사 | DL3DV 공통 AbsRel은 9.51%, 8.74%, 6.92%, 6.71%. 신규 영역 321광선의 10% 이내 통과는 200, 177, 179, 162개였다. [DL3DV 포즈 깊이](dl3dv-posed-depth.md) |
| 모델과 도메인 | DA3 Metric, DA2 Indoor·Outdoor, 원본 사진과 SDXL 편집 영역, 척도만과 경계 잔차 | 기존 62장 항구에서 DA3→DA2 Outdoor로 회전 후 미보정 상대 차이는 50.72→23.24%. 실제 Hypersim 편집 영역은 DA2 Indoor가 4장면 중 2곳에서 DA3보다 MAE가 낮았다. [깊이 모델](lucid-da2-depth.md) |
| 생성 후 깊이 정렬 | 뷰별 robust scale, scale+shift, 두 시점의 공통 척도, eye-height 지면 앵커, 겹침 3D L1, 경계 잔차 보간, 독립 타일로 계수 선택 | 카페 보류 E5는 기존 월드 38.58%, scale+offset 38.72%, scale만 38.58%, 포즈 조건 2뷰 88.14%. 마지막 조건은 새 지지 114,188광선과 기존 광선의 신규 가림 249개를 함께 기록했다. [카페 고정 RGB](cafe-memory-depth-ablation.md) · [항구·Hypersim 타일 정렬](lucid-station-first.md) |
| 공간 변환 | 깊이 보정, 전역 3D affine, 연결된 표면별 잔차 affine, A·C 다중 가이드, 입력 재투영으로 변환 채택 | 같은 재학습 RGB, DL3DV 보류 신규 광선 통과 150→157→189/642. 옛 가이드 RGB에서는 표면별 정렬이 130/642로 떨어졌다. [표면별 affine](dl3dv-surface-affine.md) · [중심 깊이 감독](dl3dv-ac-guide-affine.md) |
| 가시성과 가림 해제 | 기하, 깊이만, 회전 시야 호모그래피, 복수 키프레임, RGB 척도·늘어진 투영 제거 유무, CNN, SAM2·3 경계 | 이동 14쌍에서 기하 65.32%, 깊이만 67.41%, SAM2 65.80%, SAM3 65.55% 가림 해제 재현율. 오편집 수도 각각 109,637, 117,432, 111,848, 111,679개다. [기존 기하·마스크 대조](hypersim-visibility.md) · [척도와 stretch 대조](evidence/hypersim-disocclusion-ablation.json) |
| 인페인팅 후 깊이 후보 | 단일·고정 두·세 시점, 앞·뒤 깊이층, 평면 외삽, 후보 범위 확장, 순위와 채택 판단 분리, 어려운 전경 샘플 | 정답 후보 존재, 1위, 채택, 실제 3D 렌더 지지를 분리해 기록했다. 입력으로 제공하는 신호와 진단용 정답 상한도 구분했다. [깊이 피드백](evidence/hypersim-inpaint-depth-feedback.json) · [융합](evidence/hypersim-fusion.json) · [층별 비교](evidence/hypersim-layered-fusion.json) · [순위·채택](evidence/hypersim-commit-rank.json) |
| 보조 카메라와 벽 보호 | 자동 측면 카메라, 전역 역깊이·국소 척도, 두 방향 공유 판정, 왕복 재투영, 경계 대조 학습·안전성 판단 | 기존 항구의 2,932개 잔여 픽셀에서 전역 역깊이 2개, 국소 깊이 후보 142개, 기존 면의 색 변화까지 보호하면 92개를 채웠다. 같은 경로에서 검증을 통과한 공유·벽 판단이 두 시험 장면에서는 기준에 미달했다. [자동 배치](evidence/hypersim-active-camera.json) · [측면 정렬](evidence/hypersim-side-alignment.json) · [공유 표면](evidence/hypersim-shared-surface.json) · [경계 대조](evidence/hypersim-boundary-contrast.json) |
| 누적 3D와 전역 가림 | 투영 사각형, Gaussian footprint와 단독 가림, 학습 판단, 다시 렌더한 다중 시점 보호 | 고정 항구 49포즈에서 1,155개 채움에서 학습+다중 보호 2,326개, 기하 보호만 2,437개. 두 경우 추가 가림 0, 지지 손실 0. [후보별 검사와 렌더](harbor-fusion-references.md) · [카메라 피드백 loss](harbor-camera-feedback.md) |
| 거리 감독과 줌 | 동결 DA2, 미터 감독, 미터+Pearson, 미터+Pearson+광학 줌. K와 정답 깊이를 같은 픽셀로 재표본화 | 같은 학습 4장면, 기존 600스텝 모델, 검증과 시험 분리. 항구에서 C40 최장 연속은 원 깊이 38/57, 줌 보정 14/57. [학습 프로토콜](../../runs/experiment-04/harbor-lucid-map/dense-1024/metric-depth/protocol.json) · [1,024뷰 실험](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/report.md) |
| 같은 표면의 국소 척도·삼각측량 | 원 형상에 줌 척도, 줌 형상에 원 척도, 대응 없는 후보 철회, 전역·국소 깊이, 두 측면 독립·공동 인페인트, 고해상도·방향성·왕복 검증 | 두 척도 교환은 C40 18/57, 24/57. 평가에서 양 끝 직접 지지가 부족했고 보조 카메라의 공동 인페인팅 후에도 기준 47/57에 미달했다. [척도 교환](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/report.md) · [보조 측면](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/endpoint-stereo/report.md) |
| 깊이에서 Gaussian으로 | 같은 참조·가우시안 예산에서 단안, 다중 시점 깊이, 모서리 밀도, XYZ 학습·고정 | 창고 보존율 46.75%에서 51.40%, 50.78%, 51.00%. 옆면 최장 연속은 24, 29, 24, 24. 1,024뷰 전체 국소 보정에서는 XYZ 학습 18/57, 고정 24/57. [밀도 대조](evidence/warehouse-stereo/README.md) · [XYZ 대조](../../runs/experiment-04/harbor-lucid-map/dense-1024/warehouse-local/report.md) |
| 최종 렌더에서 깊이 읽기 | ED, 누적 불투명도 0.5 중심, 해당 Gaussian 접평면 교차, 평면 무효 시 fallback | 저장 월드 B의 E5 커버리지 88.21→99.44→99.44%. 월드 D에서 88.87→99.40→99.40%. [공통 RGB·알파에서의 렌더 대조](README.md#저장-월드의-앞-표면-깊이-비교) |

가림 해제 과제의 기존 통과 기준은 각 장면에서 고정 두 시점 대비 재현율 +5%p 이상, 정밀도 80% 이상, 전경 오배치 증가 0개, 고정 세 시점 이상의 재현율이다. 이 기준에는 가림 해제 정답과 두 시점 기준 월드가 필요하다. 새 항구의 RGB 지지와 새 Hypersim의 단안 깊이 오차는 서로 다른 질문에 답한다. [장면별 기준](fusion-gate.json)

## KCLOUD 재현

활성화된 KCLOUD CUDA 환경에서 `RUN_ROOT` 아래에 `inputs/{poses.json,conditions.json,regions/}`, `models/{da2-outdoor,da2-indoor}/`, `benchmark/{protocol.json,metric.pt,pearson.pt,pearson_zoom.pt,observations/}`를 준비한다. `SDXL`, `ADAPTER`, `DA3`, `DA3BASE`는 각각 SDXL Base, 팀 LoRA, DA3 Metric, DA3-BASE 디렉터리의 절대 경로다. `PY`에는 gsplat이 설치된 프로젝트 Python을 지정한다. 이 실행에는 이전 항구 월드나 지도 RGB가 필요하지 않다.

```bash
export PY SDXL ADAPTER DA3 DA3BASE RUN_ROOT
bash reconstruction/kcloud_placement_replay.sh
```

실행기는 이미지 생성과 깊이 추정, gsplat 렌더·최적화를 단일 CUDA 장치에서 수행한다. 파일 입출력, 카메라 행렬 계산·영상 재표본화, 강건 피팅과 점 초기화는 같은 KCLOUD 인스턴스의 CPU에서 수행한다. 뷰어는 저장된 가우시안을 열람하는 WebGL 클라이언트다. [실행기](../../reconstruction/kcloud_placement_replay.sh) · [출력 검증](../../reconstruction/harbor_kcloud_verify.py)

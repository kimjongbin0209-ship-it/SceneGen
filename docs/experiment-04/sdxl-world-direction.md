# SDXL 기반 텍스트→3D 월드의 다음 실험

이 프로젝트의 목표는 S00의 텍스트와 시드에서 항구를 만들고, 카메라가 건물 모서리를 돌아도 같은 항구를 유지하며 S01을 확장하는 것이다. 검토한 연구에서 SDXL이 맡은 일은 첫 이미지, 여러 방향의 앵커, 지형의 외관, 도시 평면도로 서로 달랐다. 우리 실험에서 직접 비교할 대상은 **다음 뷰에서 어떤 표면이 처음 드러나는지**, 그리고 **생성한 표면이 다른 뷰에서도 같은 3D 위치에 남는지**다.

Hypersim 공식 시험 2장면에서 순수 회전은 기하학적 시야 보정만으로 오편집 0개, 편집 IoU 99.71%를 기록했다. 평행이동에서는 SAM 3로 바꿔도 기존 기하 대비 IoU가 71.39%에서 71.48%가 됐고, 기존 오류의 69.2%가 보정 띠 밖에 있었다. 이 결과를 바탕으로 다중 키프레임 평행이동 마스크를 구현해 별도의 검증 두 장면에서 측정했다. 생성기의 구조 조건과 복수 방향 앵커는 그 효과를 분리해서 측정할 수 있도록 후속 실험에 둔다. [실측과 오류 지도](hypersim-visibility.md#공식-시험-장면에서-다시-측정한-sam-경계-보정)

## 논문과 공개 구현에서 확인한 SDXL의 역할

| 연구 | 저자가 실제 사용한 구성 | 우리 설계에 가져올 부분 |
|---|---|---|
| **RealmDreamer** · 3DV 2025 | 정면 중심의 텍스트→3DGS 장면에서 SDXL은 초기 참조 이미지를 만드는 선택지 중 하나다. 공개 코드에서 초기 점군 확장용 인페인터는 `stabilityai/stable-diffusion-2-inpainting`이다. 저자들은 첫 표면 뒤에서 가려진 3D 공간을 계산하고 새 시점에서 그 공간이 보이는 곳을 찾아 여러 뷰의 인페인팅 결과로 3DGS를 최적화했다. | 기존 키프레임에서 관측한 표면과 그 뒤에서 새로 드러날 수 있는 공간을 구분한 뒤 SDXL 편집 마스크를 만든다. [논문 §4 및 부록 D](https://arxiv.org/html/2404.07199) · [공식 초기 점군 확장 코드](https://github.com/jaidevshriram/realmdreamer/blob/e4b1bab388b09858d207d9edf0d3a5e42cbdc07d/pcd_generator/inpainters/sd2_inpaint.py#L33-L35) |
| **LayerPano3D** · 2024년 초고 | v1은 SDXL을 미세조정해 한 프롬프트에서 네 직교 방향의 앵커 이미지를 한 격자로 함께 생성한 뒤 파노라마를 확장했다. 2025년 개정판은 FLUX 계열의 파노라마 생성·보완을 사용했다. | 같은 장소의 여러 방향을 함께 생성할 때 랜드마크와 수평선이 유지되는지 따로 평가한다. SDXL 실험 근거는 v1이다. [v1 §3.1](https://arxiv.org/html/2408.13252v1) · [개정판](https://arxiv.org/html/2408.13252v2) · [공개 구현의 FLUX 파이프라인](https://github.com/3DTopia/LayerPano3D/blob/05d3bb50ce2dca90b50b49977a7dc48c3d3036db/src/pipeline_flux.py) |
| **TerraCraft** · Graphical Models 2025 | 도시·농촌 레이아웃에 SDXL을 미세조정하고 도로망, 건물 윤곽, 수역 등의 정보를 추출해 절차적으로 3D 도시를 구성했다. SDXL의 출력은 도시 레이아웃이다. | 항구에서는 부두 진행 방향, 수면 높이, 건물 전면처럼 여러 뷰가 공유해야 할 소수의 구조를 월드 좌표로 보존한다. [논문](https://doi.org/10.1016/j.gmod.2025.101285) |
| **ImmerseGen** · IEEE VR/TVCG 2026 | SDXL 기반 파노라마 모델을 미세조정하고 깊이 조건 ControlNet을 학습했다. 지형 메시에서 렌더한 깊이로 파노라마 외관을 제어하고, 전경·중경에는 알파 텍스처를 입힌 단순 기하를 배치했다. | 이미 관측한 수면·부두의 신뢰도 높은 평면을 새 카메라로 투영해 생성기의 구조 조건으로 제공한다. [논문 §2.1, §3.1](https://arxiv.org/html/2506.14315v3) |

## 구현 순서와 판정 기준

1. **회전 시야 재투영과 다중 키프레임 마스크를 생성 전에 적용했다.** 같은 누적 3DGS와 과거 키프레임 최대 세 장으로 비교한 Hypersim 검증 평행이동 16쌍에서 오편집은 36,510→34,210, 누락은 102,020→100,884픽셀이었다. 원래 시야 밖의 새 표면을 2,234픽셀 더 찾았지만 이전 전경에 가려졌던 표면은 1,098픽셀 덜 찾았다. 이어진 깊이 보정에서는 기존 기하와 비교해 두 검증 장면 모두 오편집이 줄고 가림 해제 재현율이 올랐다. 시야 밖까지 합한 전체 누락은 3,349개 늘었다. 기존 기하 대조는 월드 확장 시 `--geometry-mask`로 실행한다. [검증 조건·장면별 결과](hypersim-visibility.md#회전-시야-재투영과-다중-키프레임-평행이동-마스크) · [장면별 가림 해제 보정 결과](hypersim-visibility.md#가림-해제-깊이-판정-재검증) · [마스크 구현](../../reconstruction/keyframe_mask.py)
2. **마스크를 고정한 상태에서 SDXL의 구조 보완을 개선한다.** 기존 제어 분기는 렌더 깊이·RGB 경계·지지를 입력받는다. 다음 대조에서는 관측된 깊이로 추정한 수면·지면 및 벽의 평면을 신뢰 가능한 구간만 새 뷰로 연장해, 미관측 영역에도 예상 깊이와 유효 영역을 제공한다. 동일 마스크·지역 프롬프트·시드·디노이징 예산에서 현재 입력과 제안 입력을 비교한다. Hypersim에서는 신규 표면의 깊이 오차·윤곽 대응·재방문 재투영 오차를, 자작 항구에서는 수면이 벽처럼 서는 비율과 기존 랜드마크 훼손을 측정한다. 이전 항구에서는 정답 마스크로 생성한 수면도 385개 중 382개 광선에서 DA3가 수직에 가깝게 해석했다. 이 지표는 단안 깊이 진단이다. [기존 제어 분기](../../reconstruction/structural_control.py) · [항구 생성 대조](hypersim-visibility.md)
3. **S00의 앵커 수는 같은 생성 예산에서 비교한다.** S00 단일 앵커와 팀이 학습한 SDXL LoRA로 복수 방향을 함께 생성하는 조건을 나눈다. 동일한 S00·S01 프롬프트와 시드 목록으로 회전 후 복귀와 건물 뒤편 평행이동을 각각 렌더한다. 복귀 랜드마크와 이전 표면을 보존하면서 신규 경로에서 3D 일관성도 나아지는지를 본다. 같은 중심의 앵커만으로 건물 뒤의 새 기하를 확인할 수 없으므로 평행이동 경로를 포함한다. 최종 월드 수준에서는 WorldScore-Static의 카메라 제어와 3D 일관성을 별도로 측정한다. [WorldScore 원 논문](https://openaccess.thecvf.com/content/ICCV2025/papers/Duan_WorldScore_A_Unified_Evaluation_Benchmark_for_World_Generation_ICCV_2025_paper.pdf)

채택 기준은 Hypersim 검증 장면의 평행이동에서 **기존 기하의 오편집률 이하로 누락을 줄이는 것**으로 둔다. 카메라 경로와 소스 뷰 예산을 일치시키고, 과거 키프레임은 목표 시점보다 먼저 관측한 것만 허용한다. 구조 조건·앵커 학습은 허용된 SDXL Base와 팀이 학습한 모듈로 진행한다. 다방향 앵커 검증에는 실제로 해당 방향을 함께 관측한 카메라 묶음이 필요하다. S00·S01 프롬프트는 최종 생성 입력으로 고정하고, 벤치 학습·선택에는 학습·검증 분할만 사용한다. 새 방식의 일반화는 이번에 확인한 두 시험 장면 외의 보류 장면과 경로에서도 평가한다. [과제 규정](https://generative-models.kaist.ac.kr/creativegen/)


## 이동 중 보이는 구멍의 보완

항구의 두 앵커 사이 1.19초에서 SDXL로 직접 생성해 깊이를 통합했다. 같은 렌더의 빈 곳 46,653픽셀 중 27,126픽셀에 새 3D 표면이 생겼고 9,865픽셀에는 하늘색을 표시했다. 왼쪽 건물 모서리에서는 4,876개 중 3,601개에 여전히 3D 지지가 부족하다. [중간 시점 전후 비교와 영역별 결과](hypersim-visibility.md#항구-119초-인페인팅)

Text2Room은 경로를 따라 주요 장면을 만든 뒤 남은 구멍을 바라보는 카메라를 추가한다. 그 카메라의 부분 RGB와 깊이를 보완하고 기존 기하에 맞춰 통합한다. 항구 뷰어의 두 앵커 사이에서만 보이는 빈 곳에는 실제로 구멍이 보이는 중간 카메라를 추가하는 방법이 대응한다. [Text2Room, ICCV 2023](https://lukashoel.github.io/text-to-room/)

Shih 등은 전경과 그 뒤의 배경을 별도 층으로 표현하고 새로 드러날 공간의 색과 깊이를 함께 생성했다. WonderWorld는 전경에 가려진 배경색을 별도로 인페인팅하고, 렌더한 깊이로 새 깊이 추정을 유도해 장면을 연결한다. 항구에서는 같은 SDXL Base와 팀 LoRA를 쓰면서 유한 거리의 건축·지면·수면 후보에는 깊이를 붙이고, 단안 모델이 하늘로 판정한 색은 방향 배경으로 표시할 수 있다. 이 논문들의 배포 모델은 이번 실행에 추가하지 않았다. [3D Photography using Context-aware Layered Depth Inpainting, CVPR 2020](https://shihmengli.github.io/3D-Photo-Inpainting/) · [WonderWorld, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_WonderWorld_Interactive_3D_Scene_Generation_from_a_Single_Image_CVPR_2025_paper.pdf)

## 재렌더 깊이를 다음 생성에 쓰는 항구 실험

1.19초에서 보완한 월드의 가우시안 74,445개를 다시 읽고, 1.595초에서 RGB·깊이·유효 영역을 렌더했다. 이 카메라의 유효 깊이 207,814픽셀 중 22,280픽셀은 첫 보완에서 추가된 표면에 의해 비로소 지지가 생겼다. 기존 방향별 하늘색을 보존하고 연결된 빈 영역 10,168픽셀만 편집했다. SDXL의 두 조건은 같은 RGB 가이드·마스크·S01 원문·시드 378431과 팀 LoRA를 썼다. 깊이 조건을 켠 경우에는 팀 ControlNet이 렌더 로그 깊이, RGB 경계, 유효 마스크를 U-Net에 전달한다. 각 결과의 마스크 밖 RGB를 고정한 후 DA3METRIC-LARGE로 깊이를 새로 추정했다.

Text2Room의 식 (5)는 이미 보이는 표면에서 예측 역깊이에 스케일과 이동량을 최소제곱으로 맞춘다. 이 식과 마스크 경계의 5×5 평활화를 구현해 프로젝트의 기존 깊이 정렬 및 국소 보정과 비교했다. 국소 보정은 렌더와 추정 깊이의 로그 잔차를 색과 깊이가 연속되는 이웃으로 전달한다. WonderWorld는 렌더 깊이를 **깊이 확산 모델의 샘플링 도중** 조건으로 준다. 이 실험은 기존 팀 ControlNet으로 **SDXL 색 생성**에 조건을 주고, 생성 후 DA3와 렌더 깊이를 결합한다. 두 논문의 전체 모델을 재현한 실험과는 구성 및 학습 가중치가 다르다. [Text2Room §3.1–3.2](https://arxiv.org/html/2303.11989) · [WonderWorld, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_WonderWorld_Interactive_3D_Scene_Generation_from_a_Single_Image_CVPR_2025_paper.pdf)

**정답 깊이와의 비교.** 이전 실험에서 시드 378503으로 이미 생성한 Hypersim 공식 시험 장면의 첫 평행이동 각 1쌍을 사용했다. 같은 CNN 마스크로 만든 기본·제어 이미지를 각각 DA3로 재추정했다. 아래 값은 실제로 가려졌다가 드러나고 편집된 공통 픽셀에서 계산한 평균 절대 상대 오차(AbsRel, 낮을수록 좋음)다. 정답은 채점 때만 사용했다. 별도로 24×24 블록의 1/5을 깊이 정렬에서 제외해 기존 월드 깊이에 대한 잔차도 검사했다.

| 시험 장면 | 공통 픽셀 | 기본 + 깊이 정렬 | ControlNet + 깊이 정렬 | ControlNet + 역깊이 정렬 | ControlNet + 국소 보정 |
|---|---:|---:|---:|---:|---:|
| ai_001_010 | 14,548 | 16.13% | **12.76%** | 14.99% | 13.01% |
| ai_003_007 | 7,658 | 42.15% | **41.64%** | 43.78% | 41.83% |

두 사례 모두 제어 분기와 기존 깊이 정렬 조합에서 AbsRel이 가장 낮았다. 절대 깊이 오차 중앙값은 첫 장면에서 0.642→0.409m, 두 번째 장면에서 3.294→3.261m였다. 두 번째 장면의 큰 오차는 여전히 남아 있다. 이 비교는 마스크 검증 16쌍과 분할 및 지표가 다르다. [여섯 조건별 정답 깊이 측정](evidence/hypersim-inpaint-depth-feedback.json) · [생성·재추정·융합 코드](../../reconstruction/harbor_depth_feedback.py)

**저장된 항구에서의 결과.** 렌더 깊이를 받은 SDXL의 11회 U-Net 호출 모두에서 제어 잔차가 전달됐다. 두 조건 모두 마스크 밖 RGB는 원본과 픽셀 단위로 일치했다. SDXL은 Mac의 MPS FP16, DA3는 CPU에서 실행했다. 네 개 SDXL 구성요소와 DA3 가중치의 SHA-256은 앞선 서버 실행과 일치했다. 제어 분기와 기존 깊이 정렬로 3D 가우시안 2,316개를 추가했다. 원래 74,445개의 매개변수는 재로딩 후에도 일치했다.

| 항구 측정 | 1차 월드 | 2차 기본 SDXL + 깊이 정렬 | 2차 제어 SDXL + 깊이 정렬 | 2차 제어 SDXL + 역깊이 정렬 |
|---|---:|---:|---:|---:|
| 1.595초에서 새로 채운 3D 픽셀 | — | 3,121 | 2,903 | 3,554 |
| 생성에 쓰지 않은 1.3925초에서 새로 채운 3D 픽셀 | — | 1,814 | 1,707 | 2,446 |
| 원래 1.19초의 오른쪽 아래 수면에 남은 빈 픽셀 | 1,341 | 381 | 461 | 436 |
| 원래 1.19초의 왼쪽 건물에 남은 빈 픽셀 | 3,601 | 3,601 | 3,601 | 3,483 |

역깊이 정렬이 항구의 화면을 가장 많이 채운 조건이었다. Hypersim 정답 깊이 오차가 가장 낮은 조건은 제어 SDXL과 기존 깊이 정렬이었다. 후자의 경우 1.19초에서 기존 표면 앞으로 튀어나온 광선은 0개였고 일곱 시점 중 최대는 1.7975초의 240/207,940개(0.115%)였다. 첫 월드 대비 추가 변화다. 수면 줄무늬와 왼쪽 벽의 틈은 남아 있다. [두 번째 생성 전후 그림](evidence/harbor-depth-feedback.jpg) · [월드 네 가지를 전환하는 뷰어](../../runs/experiment-04/harbor-depth-feedback/evaluation/viewer.html) · [여섯 조건의 시점별·영역별 수치](evidence/harbor-depth-feedback.json)

**왼쪽 모서리를 겨냥한 카메라.** 같은 1차 월드에서 별도 대조를 했다. 1.19초의 왼쪽 55픽셀 폭에서 표면과 하늘색이 모두 없는 광선 3,590개를 추적했다. 인접 렌더 깊이는 카메라를 조준하고 편집 범위를 잡는 데 썼다. 좌우 25cm에 둔 두 후보 중 이 광선이 아직 빈 곳으로 더 많이 투영되는 카메라를 선택했다(2,981 대 2,910). 그 카메라에서 3,447픽셀을 실제 SDXL로 채우고 새 RGB의 DA3 깊이로 다시 배치했다. 경로를 따라 이동한 실험과 같은 시드·프롬프트·생성 예산을 썼고, 카메라와 마스크는 달랐다.

원래 왼쪽 구멍 3,601픽셀 중 제어 SDXL + 기존 깊이 정렬은 **4픽셀**, 제어 SDXL + 역깊이 정렬은 **71픽셀**을 채웠다. 기본 SDXL + 역깊이 정렬의 75픽셀이 이 비교의 최대였다. 제어 SDXL + 기존 깊이 정렬에서는 원래 틈으로 투영되던 후보 중심이 1,049개였지만, 목표 뷰의 편집 경계와 과거 표면의 앞뒤를 검사한 뒤 5개, 과거 뷰의 투영 면적까지 검사한 뒤 0개였다. 넓이가 있는 주변 가우시안 기여로 4픽셀에 지지가 생겼다. 추가 RGB를 얻어도 기존 벽과 양립하는 깊이를 충분히 찾지 못했다. 다음에 검증할 부분은 서로 다른 시점에서 같은 뒤편 표면에 동시에 맞는 깊이를 추정하는 것이다. [모서리 보완 시점 선택과 융합 진단](evidence/harbor-depth-feedback-wall.json) · [모서리 보완 월드 뷰어](../../runs/experiment-04/harbor-depth-feedback/focused/evaluation/viewer.html)

**재현.** 아래는 프로젝트 루트 기준이다. `SDXL_DIR`·`DA3_DIR`에는 앞선 실험과 같은 공식 모델 디렉터리를 지정한다. 이번 로컬 DA3 실행은 공식 소스의 3D 내보내기 모듈을 실제 내보내기 함수 안에서 지연 로드했다. 모델 가중치와 깊이 추론 경로는 원본을 사용했다. 카메라를 겨냥하는 비교는 새 출력 폴더를 사용하고 `prepare`에 `--target-left`를 추가한다. 저장된 각 조건의 월드 디렉터리는 다음 `prepare --parent`의 입력이 된다. 다음 카메라 위치는 예를 들어 `--seconds 0.8`로 지정한다.

~~~sh
plan=docs/experiment-04/harbor-s00-s01-plan.json
parent=runs/experiment-04/hypersim-disocclusion/harbor-repaired
root=runs/experiment-04/harbor-depth-feedback-reproduction
adapter=runs/experiment-04/t23d-harbor/training/adapter
control=runs/experiment-04/hypersim-visibility/control/control.pt
python -m reconstruction.harbor_depth_feedback prepare --plan "$plan" --parent "$parent" --output "$root/inputs"
for arm in plain control; do
  python -m reconstruction.harbor_depth_feedback generate --device mps --arm "$arm" --plan "$plan" \
    --inputs "$root/inputs" --output "$root/generated" --sdxl "$SDXL_DIR" --adapter "$adapter" --control "$control"
done
python -m reconstruction.harbor_depth_feedback estimate --device cpu --plan "$plan" \
  --inputs "$root/inputs" --generated "$root/generated" --da3 "$DA3_DIR"
python -m reconstruction.harbor_depth_feedback fuse --plan "$plan" --inputs "$root/inputs" \
  --generated "$root/generated" --parent "$parent" --output "$root/evaluation"
python -m reconstruction.harbor_depth_feedback benchmark --device cpu --da3 "$DA3_DIR" \
  --comparison runs/experiment-04/hypersim-visibility --frozen runs/experiment-04/hypersim-sam-boundary/frozen \
  --frames data/hypersim-mask --output "$root"
~~~

## 왼쪽 건물 뒤편의 두 시점 공동 인페인팅

1.19초 1차 항구 월드의 왼쪽 55열에서 3D 지지가 부족한 3,601픽셀을 고정했다. 두 카메라는 이 틈의 서로 반대편 25cm에 있으며, 중심 간 거리는 50cm다. 이전 단일 시점 A의 입력 RGB·렌더 깊이·가이드·마스크를 픽셀 단위로 대조했다. 시점 A는 3,447픽셀, B는 1,586픽셀을 편집했다. 같은 S01 원문·시드 378431, SDXL Base, 팀 LoRA와 팀 ControlNet을 사용했다. 두 뷰를 한 배치에 넣고 11회 디노이징마다 공통 편집 영역의 잠재값을 서로 투영해 35%씩 섞었다. 추정한 초기 깊이는 이때 대응 위치를 찾는 데 썼다. 두 시점 독립 대조군은 같은 배치·가중치·시드·스텝에서 교환 비율만 0으로 두었다.

각 생성 RGB의 마스크 밖을 고정한 뒤 뷰별로 DA3를 다시 실행했다. 뷰별 깊이를 기존 월드의 역깊이에 정렬하고, 두 편집 영역이 겹치는 에피폴라 선을 따라 서로 다른 깊이를 탐색했다. 양쪽에서 편집된 3×3 패치의 색 오차와 단안 깊이로 후보를 평가했다. 각 뷰가 독립적으로 고른 깊이로 A→B→A와 B→A→B 두 왕복을 검사했다. 두 왕복 모두 1픽셀 이하, 상대 깊이 차이 3% 이하인 일대일 대응만 남겼다. 두 3D 점의 중점도 양쪽 생성 픽셀에서 1픽셀 이내여야 한다. 마지막으로 가우시안이 차지하는 면적까지 검사해 기존 표면 앞으로 걸치는 후보를 제거했다. 왕복 깊이 검사의 원리는 MVSNet의 깊이 맵 융합을 참고했다. [MVSNet, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Yao_Yao_MVSNet_Depth_Inference_ECCV_2018_paper.pdf) · [구현](../../reconstruction/harbor_wall_stereo.py)

| 조건 | 1.19초에서 채운 픽셀 | 남은 픽셀 | 기존 표면 신규 가림, 1.19초 | 9개 카메라 중 단일 카메라 최대 신규 가림 |
|---|---:|---:|---:|---:|
| 단일 A, 역깊이 정렬 | 71 | 3,530 | 0 | 15 |
| 단일 B, 역깊이 정렬 | 140 | 3,461 | 0 | 0 |
| 두 뷰 독립 생성 + 양방향 깊이 융합 | 355 | 3,246 | 0 | 0 |
| 두 뷰 공동 생성 + 양방향 깊이 융합 | **381** | **3,220** | **0** | **0** |

단일 B보다 순증 241픽셀, 같은 연산량의 독립 두 뷰보다 26픽셀 더 채웠다. 공동 생성에서는 양방향을 통과한 293개 대응 중 면적 검사까지 통과한 70개를 가우시안으로 저장했다. 보호 검사 전 대응의 왕복 오차 중앙값은 0.452픽셀, 최댓값은 0.973픽셀이었다. DA3의 정렬 깊이만으로 모든 조건을 통과한 대응은 0개였다. 원래 왼쪽 영역에 지지가 있던 16,199픽셀 중 신규 가림은 0개였고, 가우시안 색 혼합으로 RGB 채널 중 하나라도 8/255보다 많이 바뀐 픽셀은 40개였다. 깊이상 신규 가림은 기존 표면보다 5cm와 기준 깊이의 2.5% 중 큰 값 이상 앞으로 이동한 경우로 계산했다. 1.19초를 포함한 경로 7곳과 생성 카메라 2곳에서 검사했다. 생성한 항구에는 뒤편 정답 깊이가 없다. 두 영상의 일치성과 기존 표면의 보호를 확인한 결과다. [1.19초 월드 비교 뷰어](../../runs/experiment-04/harbor-wall-stereo/evaluation/viewer.html) · [모서리 확대](evidence/harbor-wall-stereo.jpg) · [마스크·시드·시점별 계측](evidence/harbor-wall-stereo.json)

재현할 때는 위와 같은 가중치를 사용하고 새 출력 디렉터리를 지정한다.

~~~sh
trial=runs/experiment-04/harbor-wall-stereo-reproduction
single=runs/experiment-04/harbor-depth-feedback/focused
python -m reconstruction.harbor_wall_stereo prepare --plan "$plan" --parent "$parent" --single "$single" --output "$trial/inputs"
for mode in independent joint; do
  python -m reconstruction.harbor_wall_stereo generate --plan "$plan" --device mps --mode "$mode" \
    --sdxl "$SDXL_DIR" --adapter "$adapter" --control "$control" --inputs "$trial/inputs" --output "$trial/$mode"
  python -m reconstruction.harbor_wall_stereo estimate --plan "$plan" --device cpu --da3 "$DA3_DIR" \
    --inputs "$trial/inputs" --generated "$trial/$mode"
done
python -m reconstruction.harbor_wall_stereo compare --plan "$plan" --single "$single" --parent "$parent" \
  --inputs "$trial/inputs" --generated "$trial" --output "$trial/evaluation"
~~~

## 1.19초의 잔여 원인과 세 번째 카메라

두 시점에서 남은 3,220개를 원래 640×360 좌표로 추적했다. 기존 벽·투영 면적 보호로 제외된 픽셀은 1,439개였다. 이 중 1,391개는 보호를 해제한 대조 렌더에서 나타났고, 48개는 양쪽 편집 마스크를 지나는 후보 깊이가 모두 기존 시야 보호에 걸렸다. 기존 표면 보호를 유지한 채 편집 경계 바깥으로의 번짐만 허용해서 회복된 픽셀은 0개였다. 두 시점에서 같은 광선에 편집 후보가 없던 픽셀은 406개였다. 원인 분류에는 0.31~199.9m의 역깊이 768개를 검사했고, 해당 광선의 정답 표면은 알려져 있지 않다.

나머지 1,375개 중 28개는 두 DA3 깊이의 허용 범위가 겹치지 않았다. 1,347개는 두 허용 범위에 걸치는 깊이가 있었지만 색 패치의 유일성, 양방향 재투영, 투영 면적을 거친 렌더에서 유효한 표면 지지가 생기지 않았다. 이 수치는 단안 깊이 오차만으로 설명되는 픽셀 수와 구분된다. [픽셀별 원인 지도](../../runs/experiment-04/harbor-wall-third/trace.npz) · [보호 조건을 바꾼 대조 결과](../../runs/experiment-04/harbor-wall-third/diagnosis.json)

잔여 픽셀을 같은 높이의 6구간으로 나누면 위에서부터 475, 608, 541, 375, 469, 752개였다. 가장 많이 남은 300–359행을 기준으로 카메라 후보 10곳을 비교했다. 기준 카메라에서 옆으로 12cm 옮겨 방향각을 30.39도로 맞춘 카메라가 752개 중 700개에서 기존 시점 하나 이상과 검증할 수 있는 깊이 후보를 확보했다. 앞서 생성한 A와 B의 RGB·깊이는 고정했다. C의 편집 영역 2,404픽셀 중 1,783개에 A/B의 색을 깊이순으로 재투영해 가이드를 넣고 기존 제어 분기와 SDXL로 인페인팅했다. 생성 이후에 DA3를 다시 실행했다.

A–C와 B–C를 각각 검증한 뒤 중복을 제거해 신규 가우시안 7개와 48개를 융합했다. 원래 구멍 3,601개 중 두 시점은 381개, 세 시점은 669개를 채웠다. 추가된 288개 중 73개가 목표 구간에 있었고 192개는 기존 보호 조건에서 탈락했던 위치, 96개는 깊이·대응을 확인하지 못했던 위치였다. 보호 조건을 그대로 적용한 경로 7곳과 생성 카메라 3곳에서 추가 전경 가림과 기존 지지 손실은 각각 0이었다. 1.19초 왼쪽 55열에서 이전 두 시점 렌더와 RGB가 한 채널이라도 8/255 넘게 달라진 기존 지지 픽셀은 70개였다. [비교 그림](evidence/harbor-wall-third.png) · [1.19초에서 열리는 뷰어](../../runs/experiment-04/harbor-wall-third/viewer.html) · [세 시점 융합 수치](../../runs/experiment-04/harbor-wall-third/comparison.json)

카메라를 골라 잔여 표면을 보완하는 순서는 Text2Room의 추가 시점 선택을 참고했다. 이 구현은 SDXL과 깊이 추정 후 재투영을 사용하며, 생성 표면의 검증에는 실내 Hypersim의 정답 카메라와 깊이를 사용한다. [Text2Room](https://lukashoel.github.io/text-to-room/) · [Hypersim](https://github.com/apple-aiml-research/ml-hypersim)

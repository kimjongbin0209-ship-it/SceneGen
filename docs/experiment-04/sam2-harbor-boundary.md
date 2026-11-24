# 항구 모서리의 SAM 2·SAM 3 경계 보정

SAM 3 Tracker를 두 모서리의 동일한 181,187픽셀에서 평가했다. 기존 기하 대비 누락은 937픽셀 줄고 오편집은 315픽셀 늘었다. 깊이만 재투영한 대조군은 SAM 3보다 오편집이 152픽셀, 누락이 502픽셀 적었다. 두 곳을 합산한 결과는 경계 보정에 SAM 3를 추가할 근거를 주지 않는다.

## SAM 3 비교 결과

각 칸은 **오편집 / 누락** 픽셀 수다. 오편집은 이전에 보인 표면을 다시 편집하는 오류이고, 누락은 새로 드러난 표면을 편집 대상에서 빠뜨리는 오류다.

| 목표 시점 | 기존 기하 | 깊이만 재투영 | 깊이 + SAM 2.1 Small | 깊이 + SAM 3 Tracker |
|---|---:|---:|---:|---:|
| B2→B4 | 864 / 302 | 1,817 / 1 | 1,019 / 44 | 864 / 302 |
| B4→B6 | 18,767 / 1,284 | 17,977 / 146 | 19,098 / 172 | 19,082 / 347 |
| **합계** | **19,631 / 1,586** | **19,794 / 147** | **20,117 / 216** | **19,946 / 649** |
| **합산 편집 IoU** | **77.42%** | **78.81%** | **78.47%** | **78.15%** |

B2에서 SAM 3가 29개 마스크를 찾았지만 B4의 재투영 결과에 남은 라벨 픽셀이 0개였다. 경계를 움직일 근거가 없어 전체 편집 마스크가 기존 기하와 같았다. B4에서는 22개 마스크를 찾았고 B6의 재투영 결과에는 라벨 픽셀 33,636개가 남았다. 기존 마스크에서 채점 픽셀 1,976개가 바뀌었다. 두 모서리 모두 원래 경계 양쪽 4픽셀 띠 바깥의 변경은 0픽셀이었다. [SAM 3 집계](evidence/sam3-harbor-boundary.json) · [SAM 2 집계](evidence/sam2-harbor-boundary.json)

![동일한 항구 모서리에서 네 방법의 오편집과 누락을 주황과 파랑으로 표시한 비교](evidence/sam3-harbor-boundary.png)

### SAM 3 실행 조건과 재현

SAM 2 실험의 이전 뷰 RGB, 16×16 점 격자, 예측 IoU 0.8, 안정성 0.95, 중복 제거 상자 IoU 0.7과 최소 면적 64픽셀을 사용했다. SAM 3에서는 공식 체크포인트의 이미지 Tracker에 점을 입력했다. 텍스트 프롬프트와 추가 학습은 사용하지 않았다. 두 방법에 동일한 재투영·경계 보정·채점 코드를 적용했다. 이 결과는 소스 깊이가 주어진 자작 항구에서 **어디를 편집할지** 측정한 것이다.

공식 `facebook/sam3` 리비전 `3c879f39826c281e95690f02c7821c4de09afae7`의 `model.safetensors` SHA-256은 `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`이다. 가중치와 모델·전처리 설정 해시를 확인한 뒤 Transformers 5.3.0, PyTorch 2.14.0, 로컬 CPU float32에서 실행했다. 과제 규정은 SAM을 비생성형 지각 가이드의 예로 든다. 단일 KCLOUD vGPU에서의 재현은 미검증이다. [공식 가중치](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) · [모델 카드의 Tracker 사용법](https://huggingface.co/facebook/sam3#sam3-tracker---promptable-visual-segmentation-pvs-for-images) · [과제 규정](https://generative-models.kaist.ac.kr/creativegen/) · [실행 기록과 입력·라벨 해시](../../runs/experiment-04/sam3-harbor-boundary/labels/segmentation.json)

아래 명령은 `worldgen` 디렉터리에서 실행한다. `SAM3_DIR`에는 위 리비전의 `model.safetensors`, `config.json`, `processor_config.json`이 필요하다.

~~~sh
plan=docs/experiment-04/harbor-s00-s01-plan.json
trial=runs/experiment-04/sam3-harbor-boundary-repeat
python -m reconstruction.sam2_corners segment --model sam3 --device cpu --plan "$plan" --checkpoint "$SAM3_DIR" --output "$trial/labels"
python -m reconstruction.sam2_corners compare --plan "$plan" --labels "$trial/labels" --corners runs/experiment-04/hypersim-visibility/comparison --output "$trial/evaluation"
~~~

## 앞선 SAM 2 실험

기존 기하 마스크에 SAM 2.1 Small로 경계 보정을 적용하자 B2→B4와 B4→B6 모두에서 새로 드러난 표면의 편집 누락이 줄고 이미 보인 표면의 오편집이 늘었다. 두 오류를 함께 줄이는 것이 목표이므로, 이번 결과로는 SAM 2 보정을 기본 경로에 넣을 근거가 부족하다.

## 같은 픽셀에서 비교한 세 방법

각 칸은 동일한 정답과 채점 영역에서 센 **오편집 / 누락** 픽셀 수다.

| 목표 시점 | 채점 픽셀 | 기존 기하 | 깊이만 재투영해 경계 보정 | 깊이와 SAM 2로 경계 보정 |
|---|---:|---:|---:|---:|
| B2→B4 | 92,040 | 864 / 302 | 1,817 / 1 | 1,019 / 44 |
| B4→B6 | 89,147 | 18,767 / 1,284 | 17,977 / 146 | 19,098 / 172 |
| **합계** | **181,187** | **19,631 / 1,586** | **19,794 / 147** | **20,117 / 216** |
| **합산 편집 IoU** | | **77.42%** | **78.81%** | **78.47%** |

B2→B4에서 SAM 2는 깊이만 쓴 경우보다 오편집을 798픽셀 줄이고 누락을 43픽셀 늘렸다. B4→B6에서는 같은 대조군 대비 오편집 1,121픽셀과 누락 26픽셀이 모두 늘었다. 특히 B4→B6의 오른쪽 세로 띠와 바닥에는 세 방법 모두 오편집이 남았다. 주황은 오편집, 파랑은 누락이다. [픽셀별 원시 집계](evidence/sam2-harbor-boundary.json)

![두 모서리의 기존 기하, 깊이 재투영, SAM 2 보정 오류 위치](evidence/sam2-harbor-boundary.png)

## 입력과 보정 범위

기존 항구 시험의 두 카메라 쌍과 384×288 해상도를 그대로 사용했다. 두 쌍은 팀이 만든 항구 기하에서 이전 카메라의 RGB와 깊이를 얻을 수 있는 진단 장면이다. 이번 측정 범위는 **편집 마스크 정확도**다. 텍스트와 시드로 생성한 S00의 추정 깊이나 SDXL이 채운 이미지의 품질은 별도 평가 대상이다. [기존 항구 시험과 정답 정의](hypersim-visibility.md)

1. 기존 3DGS 투영에서 알파가 0.35 이상이고 유한한 전면 깊이가 3cm보다 큰 픽셀을 관측 영역으로 잡았다. 나머지 픽셀 중 8방향으로 연결된 면적이 160픽셀 이상일 때 편집 마스크에 넣었다. 두 기준 마스크가 앞선 실험의 저장본과 픽셀 단위로 일치하는지 확인했다.
2. 이전 카메라의 RGB 한 장에 동결한 SAM 2.1 Hiera Small을 적용했다. 16×16 점 격자에 예측 IoU 0.8, 안정성 0.95를 적용하고 64픽셀 이상 마스크를 남겼다. B2에서 30개, B4에서 12개를 얻었다. 겹친 곳은 작은 마스크에 우선권을 줬다.
3. 이전 카메라의 깊이와 포즈로 표면을 목표 시점에 재투영했다. 깊이 급변부를 가로지르는 삼각형은 제외했다. SAM 2 조건에서는 서로 다른 분할 라벨을 잇는 삼각형도 제외했다. 겹치는 표면에서는 가장 가까운 것을 남겼다. 기존 경계 양쪽 4픽셀 안에서 재투영된 윤곽과 가까운 픽셀만 갱신했다. 깊이만 쓰는 조건에서는 같은 코드에 단일 라벨을 넣었다.
4. 후보 마스크를 고정한 뒤 목표 시점 정답과 대조했다. SAM 2가 기존 마스크에서 바꾼 채점 픽셀은 B2→B4에서 413개, B4→B6에서 2,197개였다. 채점 제외 영역까지 포함해 경계 띠 바깥에서 바뀐 픽셀은 두 곳 모두 0개였다.

## 가중치와 재현

공식 SAM 2.1 Small 체크포인트의 SHA-256은 `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`이다. 기능은 이전 뷰의 분할 마스크 추론이며 추가 학습은 0회다. 과제의 비생성형 지각 모델 규정은 가이드용 SAM을 예시로 든다. 이 수치는 로컬 CPU에서 float32로 측정했다. 제출용 단일 KCLOUD vGPU에서의 재현은 미검증이다. [공식 코드 리비전](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [공식 가중치](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03) · [과제 규정](https://generative-models.kaist.ac.kr/creativegen/) · [실행 설정과 소스 마스크 해시](../../runs/experiment-04/sam2-harbor-boundary/labels/segmentation.json)

위 리비전의 SAM 2 패키지와 프로젝트 의존성이 설치된 환경에서 아래 명령을 `worldgen` 디렉터리에서 실행한다. `SAM2_CHECKPOINT`는 위 가중치 파일 경로다. 두 번째 명령은 첫 번째 명령이 저장한 라벨과 기존 시험의 고정 렌더를 읽는다.

~~~sh
plan=docs/experiment-04/harbor-s00-s01-plan.json
trial=runs/experiment-04/sam2-harbor-boundary-repeat
python -m reconstruction.sam2_corners segment --plan "$plan" --checkpoint "$SAM2_CHECKPOINT" --output "$trial/labels"
python -m reconstruction.sam2_corners compare --plan "$plan" --labels "$trial/labels" --corners runs/experiment-04/hypersim-visibility/comparison --output "$trial/evaluation"
~~~

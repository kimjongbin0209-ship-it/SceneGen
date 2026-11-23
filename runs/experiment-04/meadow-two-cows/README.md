# 풀을 뜯는 소 두 마리

[들판 3D 뷰어](completed/viewer.html) · [6초 이동 렌더](completed/walk.webp) · [SDXL 원본](candidates/241113.png) · [두 카메라 사이에서 렌더한 화면](completed/render-09.png)

영어 프롬프트와 좌·중·우 위치 조건으로 KCLOUD에서 SDXL Base 1.0 후보 7장을 생성했다. 소 두 마리가 각각 풀을 뜯고 오두막 한 채의 지붕과 벽이 모두 보이는 시드 **241113**을 골랐다. 같은 KCLOUD에서 이 시드로 다시 생성한 PNG의 SHA-256도 일치했다. [재생성 기록](replay-anchor/241113.json) 기준점에서 좌우로 0.60m, 앞으로 0.38m 이내에 네 카메라를 두었다. 새 시점에서는 렌더 깊이를 이전 RGB-D에 재투영해 관측한 색을 고정하고 SDXL로 빈 부분을 채웠다. 완성된 1536×864 RGB마다 DA2 Metric Outdoor Large로 깊이를 다시 구하고, 겹침에서 척도와 오프셋을 맞췄다. 네 관측을 융합하고 XYZ를 고정해 색을 최적화했다.

마지막에는 네 관측에서 배경 깊이 후보를 가져와 가림이 풀린 틈에 437개 가우시안을 추가했다. 960×540의 같은 73프레임에서 알파 0.8 이상으로 새로 지지된 픽셀 관측 수의 합은 18,121개였다. 이전 지지 소실과 기존 깊이보다 5cm 또는 2.5% 중 큰 값 이상 앞으로 온 광선은 각각 0개였다. 이 경로는 보정 후보의 검사에도 사용했다. 오른쪽 끝에서는 소 뒷다리와 화면 바깥쪽에 이음선이 일부 남는다. 완성된 월드는 가우시안 202,703개다. 카메라가 움직이는 동안 소와 오두막은 고정돼 있다.

[실행 설정](world/generation.json) · [원본 RGB-D 융합](world/world.json) · [보정 전후 비교](completed/completion.json) · [최종 월드·카메라·해시](completed/world.json)

## KCLOUD에서 같은 장면 생성

프로젝트 Python 환경과 단일 CUDA 장치를 사용한다. `SDXL`은 SDXL Base 1.0 fp16 디렉터리, `DA2`는 DA2 Metric Outdoor Large의 Transformers 모델 디렉터리다. 아래 명령은 worldgen 저장소에서 실행한다.

```sh
python -m reconstruction.meadow_sdxl --model "$SDXL" --seeds 241113 --output replay/anchors
python -m reconstruction.meadow_world --model "$SDXL" --depth "$DA2" --anchors replay/anchors --seed 241113 --output replay/world
python -m reconstruction.meadow_disocclusion --source replay/world --output replay/completed
```

## 넓은 들판

[확장 월드 뷰어](expanded/explore/viewer.html) · [12초 산책](expanded/explore/walk.webp) · [여섯 위치의 렌더](expanded/explore/tour.jpg) · [같은 뒤쪽 카메라의 확장 전](expanded/explore/back-before.png) · [확장 후](expanded/explore/back-after.png)

정면을 원점으로 두고 가로 7.2m, 앞뒤 3.58m 범위에 카메라를 놓았다. 중심에서 좌우 20°와 40°를 바라본 네 방향, 뒤로 물러난 두 위치, 양옆과 뒤쪽의 열두 위치에 관측을 추가했다. 정면 카메라의 수평 시야각은 80°이며 회전 관측을 포함한 정면 기준 수평 범위는 160°다. 산책 경로는 뒤쪽 가운데에서 출발해 들판 양옆과 처음 위치를 돌아온다. 뷰어에서는 드래그로 시선을 돌리고 WASD로 이동할 수 있다.

각 시점에서 가까운 RGB-D 키프레임 최대 6장과 누적 월드를 재투영했다. 관측한 픽셀을 고정한 채 남은 부분에 SDXL 인페인팅을 적용했다. 빈 영역 바깥쪽에는 SDXL로 생성한 좌·우·후방 목초지 참고 이미지의 질감을 주고, 경계 안쪽에는 이미 보인 잔디와 능선의 짧은 띠를 반사해 이어 붙였다. 참고 이미지로 만든 결과에 DA2 Metric Outdoor를 다시 적용하고, 기존 표면과 겹치는 영역에서 깊이를 정렬했다. 추가한 가우시안의 XYZ는 해당 깊이와 카메라에서 역투영한 좌표에 고정했다. 기존 73프레임 경로에 대해 전경 침범, 투영 지지 소실, 불투명 픽셀의 색 변화가 발견되면 원인이 된 새 가우시안을 제외하고 재검사했다.

빈 영역의 1차 융합이 끝난 뒤 각 편집 시점에서 가림이 풀린 광선을 다시 검사했다. 주변에서 관측한 깊이 범위 안에서 기존 표면 뒤로 들어갈 수 있는 깊이를 찾아 13,579개를 추가했다. 이렇게 얻은 주 표면은 455,790개 가우시안이다. 그 뒤에도 비는 광선에는 포즈별 SDXL 이미지와 정렬한 DA2 깊이에서 얻은 43,515개 가우시안을 배경층으로 사용했다. 모든 카메라에서 배경층을 먼저 그리고 주 표면을 그 위에 합성한다. 탐험용 NPZ의 `background_start`는 이 두 층의 경계다.

같은 960×540 경로를 각 월드에서 렌더하고 알파 0.8 이상인 픽셀 비율을 측정했다. 아래 138프레임은 참조 생성에 쓰지 않은 보간 포즈다. 물체의 정답 3D 형상과 대조한 평가는 아니다.

| 월드 | 평균 커버리지 | 가장 낮은 프레임 |
| --- | ---: | ---: |
| 작은 목초지를 확장 경로에서 렌더 | 76.49% | 62.27% |
| 18개 포즈 추가 직후 | 92.20% | 88.08% |
| 가림 해제 보정 후 주 표면 | 94.84% | 92.11% |
| 배경층까지 합성한 탐험 뷰 | 99.99% | 99.92% |

기존 73프레임에서는 이전에 지지된 픽셀의 소실, 깊이 허용치(5cm와 기존 깊이의 2.5% 중 큰 값)를 넘은 전경 침범, 원래 알파가 0.97을 넘는 픽셀에서 RGB 평균 절대차가 8을 넘은 사례가 각각 0개였다. 이 경로는 보호 조건을 조정하는 데 사용했다. 새 경로에서는 가장자리에 밝게 보이던 빈 띠 대부분이 사라졌다. 좌우 끝으로 가면 소의 등과 뒷다리 윤곽이 잔디와 섞이고, 일부 풀밭에 경계가 남는다.

[생성 설정과 시드](expanded/expansion.json) · [시점별 생성·깊이·융합 기록](expanded/build.json) · [1차 융합 결과](expanded/world.json) · [주 표면 검증](expanded/refined/world.json) · [최종 렌더 지표와 해시](expanded/explore/world.json)

앞 절에서 작은 목초지를 생성한 디렉터리 또는 이 README가 있는 디렉터리를 `MEADOW`로 지정한다. `MEADOW`에는 `completed/world.npz`, 기존 4장의 RGB-D와 `candidates/sampling.json`이 있어야 한다. 직접 처음부터 재현할 때는 위 명령의 `replay/anchors`에 생성된 `sampling.json`도 `replay/candidates/sampling.json`에 복사한다. 같은 KCLOUD 환경에서 다음 명령을 차례로 실행한다.

```sh
python -m reconstruction.meadow_expand --root "$MEADOW" --model "$SDXL" --depth "$DA2" --output "$MEADOW/expanded"
python -m reconstruction.meadow_expand_viewer --root "$MEADOW" --output "$MEADOW/expanded"
python -m reconstruction.meadow_expand_gaps --root "$MEADOW" --source "$MEADOW/expanded" --output "$MEADOW/expanded/refined"
python -m reconstruction.meadow_expand_viewer --root "$MEADOW" --output "$MEADOW/expanded" --repair "$MEADOW/expanded/refined"
python -m reconstruction.meadow_expand_gaps --root "$MEADOW" --source "$MEADOW/expanded" --output "$MEADOW/expanded/explore" --background
python -m reconstruction.meadow_expand_viewer --root "$MEADOW" --output "$MEADOW/expanded" --repair "$MEADOW/expanded/explore"
```

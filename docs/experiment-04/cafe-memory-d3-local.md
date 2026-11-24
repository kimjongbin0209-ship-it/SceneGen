# 실험 4 · D3 입면 RGB와 하단 깊이의 국소 대조

기존 카페 가우시안 39,674개와 이미 채택한 B4 가우시안 53개를 고정했다. 기준은 같은 D3·B4 2뷰 DA3-BASE 월드였다. D3의 채택된 9,999개 중 지정 영역에 대해서만 색 또는 중심 깊이를 바꿨다. 보류 E5와 복귀 A 카메라, 소스 깊이 20 m 상한, 이미 관측한 카메라의 신규 전경 한도 0.6%를 유지했다. [기준 실행](cafe-memory-depth-ablation.md) · [변경 영역을 정한 진단](cafe-memory-d3-facade.md) · [실행과 원본 수치](evidence/cafe-memory-d3-local.json)

## 결과

| 조건 | E5 화면 커버리지 | E5 벽·보도 화면 이격 | 알파 전이 폭 | 복귀 A의 문틀·난간 추가 가림 |
|---|---:|---:|---:|---:|
| 기존 2뷰 월드 | 88.14% | 6.59 px | 18.01 px | 기준 |
| SDXL RGB · 석재 질감 | 88.14% | 6.59 px | 18.01 px | 0 / 0 |
| 벽 하단 깊이만 | 86.94% | 24.32 px | 30.01 px | 0 / 0 |
| SDXL RGB · 빵집 입면 | 88.14% | 6.59 px | 18.01 px | 0 / 0 |

이격은 같은 E5의 열 165–379에서 고정 보도의 알파 0.35 위치와, D3 층을 따로 렌더한 알파 0.5 위치 사이의 거리다. E5의 화면 커버리지는 알파 0.35 이상과 양의 유효 렌더 깊이의 비율이다. 복귀 신규 가림은 기존 2뷰 월드에서 이미 지지가 있는 문틀 10,923광선과 난간 2,665광선을 기준으로 계산했다.

![동일 E5의 기존 월드, 두 RGB 프롬프트, 하단 깊이 보정 렌더와 보도 확대](evidence/cafe-memory-d3-local-E5.jpg)

## SDXL 프롬프트

원래 D3 입력의 회색 입면 다각형을 기존 미지지 편집 영역과 교차시켜 89,152픽셀을 편집했다. 이미 있는 창호와 보도의 픽셀은 유지했다. 두 프롬프트는 시드 378321, 인페인트 strength 0.73, 768×576 크롭, 같은 마스크와 원래 가우시안 기하를 사용했다. SDXL 결과를 원래 RGB 좌표에서 샘플링하고 마스크 안쪽 7픽셀에서 섞었다.

석재 질감 프롬프트에선 옅은 줄눈과 아래쪽의 작은 사각 표식이 생겼다. 사용자가 요청한 추가 프롬프트는 빵집의 움푹 들어간 창, 돌출 창턱과 벽돌 기둥을 묘사했다. 실제 결과에는 창턱처럼 보이는 두 형태와 짙은 그림자가 생겼으며 큰 회색 면이 여전히 화면을 채웠다. 회색 면의 3D 위치와 깊이는 두 RGB 조건에서 동일하다. 원래 E5 렌더의 알파·깊이가 두 조건에서 원소 단위로 재현됐다. [두 프롬프트 본문과 시드](evidence/cafe-memory-d3-local.json)

![원래 D3 RGB, 공동 마스크와 두 SDXL 프롬프트의 사용 RGB](evidence/cafe-memory-d3-local-source.jpg)

## 벽 하단 보정

고정 월드의 D3 및 B4 렌더를 맞춰 보도에 함께 지지가 있는 8,161픽셀을 얻었다. D3 화면에서 12픽셀 단위로 나눠 보도 상단의 3D 기준점 21개를 취했다. D3 벽 하단 중심을 현재 D3 광선 위에서 인접한 기준점에 가장 가까운 깊이로 이동시키고, 접합대 위쪽에 갈수록 보정량을 줄였다. 소스 깊이 상한을 넘는 17개는 원래 깊이를 사용했다. 최종 806개의 깊이만 바뀌었고, 변화의 중앙값은 뒤쪽으로 5.20 m였다. RGB와 공분산은 원래 배열과 같았다. 입력 보호 카메라의 신규 전경은 최대 0.250%였다.

하단에 가까워 보정 가중치가 0.7 이상인 중심 351개의 고정 보도 표본까지 거리 중앙값은 8.51 m에서 1.26 m로 줄었다. E5에서 움직인 중심은 세로 투영 중앙값 기준 1.85 px 위로 이동했다. 카메라에서 멀어져 같은 3D 공분산의 화면 수직 투영 표준편차 중앙값도 1.36 px에서 0.90 px로 줄었다. D3 층의 알파 0.5 경계가 행 298.41에서 280.68로 올라가 보도와의 화면 이격이 커졌다. E5는 기존 지지 광선 2,911개를 잃고 149개를 새로 얻었다.

![같은 A 복귀 포즈의 문틀과 난간. 표시는 기존 2뷰 월드 대비 추가 가림 광선](evidence/cafe-memory-d3-local-return.jpg)

두 실행의 KCLOUD 단일 GRID A100D-20C 장치 전체 최고 사용량은 **6.93 GB**였다. 추가 프롬프트를 실행할 때는 앞서 계산한 RGB·깊이 조건의 가우시안을 재사용했다.

## 이후 검증용 프롬프트

카페는 고정 월드의 복귀와 입면·보도 접합을 확인하는 회귀 사례로 둔다. 다음 검증에는 첨부된 `creativegen_world_prompts.yaml`의 *The World Beyond the Horizon* 장면과 `load_world_prompts.py`의 단계별 접근 방식을 사용한다. YAML의 S00–S09는 한 세계를 이어가는 10개 장면이다.

첫 검증은 **S00 Ancient Harbor → S01 Harbor-side View Expansion** 한 구간으로 잡는다. 팀이 작성한 러프 맵에서 초기 카메라로 관세청·부두를 본 뒤, 창고 모서리 너머 이어지는 부두를 보완하고 동일 포즈로 복귀한다. 가림을 해제하는 이동과 관세청 아치의 가시성, 부두의 보행 연결 및 고정 검사 포즈의 깊이·커버리지를 함께 본다. 기준을 정한 뒤 과수원에서 수로교와 삼나무 숲으로 이어지는 S04–S05를 별도 지형에서 확인하는 후보로 둔다.

두 SDXL 토크나이저의 길이 제한은 77이다. 각 단계의 `positive`만 넣었을 때 특수 토큰을 포함해 62–73개였고, 로더 기본값으로 공통 접두어를 붙이면 100–111개였다. S00은 65개와 103개, S01은 70개와 108개다. 원문 장면의 핵심 요소를 살리기 위해 `include_prefix=False`로 해당 단계의 positive와 공통 negative를 읽는다. 마스크와 카메라에 사용할 러프 맵은 별도의 팀 입력이다.

## 재현

~~~sh
run=runs/experiment-04/cafe-corner-memory
python -m reconstruction.town_memory_facade_ablation \
  --run "$run/tour-detour" --ablation "$run/depth-ablation" \
  --diagnosis "$run/d3-facade-diagnosis" --sdxl "$SDXL_DIR" \
  --output "$run/d3-facade-ablation-reproduction"
python -m reconstruction.town_memory_facade_ablation \
  --run "$run/tour-detour" --ablation "$run/depth-ablation" \
  --diagnosis "$run/d3-facade-diagnosis" --sdxl "$SDXL_DIR" \
  --compare "$run/d3-facade-ablation-reproduction" --output "$run/d3-prompt-ablation-reproduction"
~~~

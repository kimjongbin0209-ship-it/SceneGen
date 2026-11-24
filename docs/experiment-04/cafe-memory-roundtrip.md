# 실험 4 · 자작 소도시 카페 코너 왕복

자작 소도시 맵의 벽돌 카페 한 블록에서 SDXL Base로 시작 레퍼런스를 만들고, DA3METRIC-LARGE의 깊이로 초기 가우시안을 만든 뒤 gsplat으로 렌더했다. 맵은 카페·도로 배치와 첫 뷰의 RGB 가이드에 사용했다. 최초 및 추가 가우시안의 중심과 공분산은 SDXL 영상에서 추정한 깊이로 정했다. 이 실행에는 LoRA 가중치를 로드하지 않았다. [자작 맵](town-block.json) · [원래 카메라와 프롬프트](cafe-memory-route.json)

기존 W1·W2는 문틀 중심의 근접 뷰였다. 이번 A는 난간의 복귀를 검사할 수 있도록 별도로 준비했다. 시드 378201로 초기 사진을 생성하고, 난간 스케치를 가이드로 하여 시드 378202로 지정한 작은 영역을 합성했다. 이 레퍼런스에서 문틀과 난간 관심 영역을 표시한 뒤 월드를 확장했다. [관심 영역 좌표](cafe-memory-landmarks.json)

![자작 맵의 카페 주변과 이동 경로, A의 맵 RGB 가이드, 가우시안 초기화에 쓴 SDXL 레퍼런스](evidence/cafe-memory-reference.jpg)

## 가우시안 월드 확장

연속된 고정 카메라마다 현재 월드를 렌더해 알파 0.35 이상의 유효 깊이가 있는 광선을 찾았다. 지지되지 않는 160픽셀 이상의 연결 영역만 SDXL 편집 마스크로 사용했다. 합성 RGB의 편집 바깥을 기존 렌더와 픽셀 단위로 일치시킨 뒤 DA3를 실행했다. 겹치는 기존 면의 렌더 깊이에 맞춰 새 깊이의 스케일과 오프셋을 보정했다.

기존 면과 겹치는 깊이와 가시성으로 가우시안을 묶고, 재투영과 깊이 오차를 줄이도록 들어오는 층의 표면별 affine을 최적화했다. 보류 화면 블록의 깊이 잔차로 두 시드의 순서를 정하고, 검사를 통과한 정합과 신규 가림 검사를 모두 고려해 층을 채택했다. 기존 표면이 화면의 14%보다 적게 보이는 경우 생성 호출을 건너뛰었다. 이전 가우시안 배열은 바이트 수준으로 보존했다. 피크 VRAM은 공유 부하를 포함한 장치 전체 사용량이다.

기존 E1–E4는 원래 인접 카메라 사이의 중간 포즈에 고정했다. 커버리지의 분모인 새 영역은 초기 렌더에서 지지가 없는 큰 연결 영역이다. 그 안에서 최종 월드가 유효 깊이와 알파 지지를 함께 제공한 광선을 센다. 자작 장면이므로 이 값은 렌더의 지지 정도를 측정한다. 표면의 깊이 정확도와 시각 품질은 이 수치만으로 판단할 수 없다.

## 직진 경로와 중간 샷

| 포즈 | 편집 전 화면 지지율 | 채운 편집 광선 | 선택 시드와 결과 |
|---|---:|---:|---|
| B1 | 99.44% | 302 / 757 | 378211, 표면별 affine 채택 |
| B2 | 98.54% | 223 / 3,162 | 378221, 표면별 affine 채택 |
| B3 | 79.48% | 40,734 / 46,886 | 378231, 표면별 affine 채택 |
| B3a | 98.06% | 1,286 / 4,169 | 378251, 표면별 affine 채택 |
| B3b | 100.00% | 0 / 0 | 새 편집 영역 없음 |
| B3c | 7.25% | 0 / 213,701 | 겹침 부족으로 생략 |
| B3d | 3.46% | 0 / 222,422 | 겹침 부족으로 생략 |
| B4 | 0.83% | 0 / 228,482 | 겹침 부족으로 생략 |

첫 실행에서 B3가 편집부의 86.9%를 채웠지만 이 보완으로 E4의 지지는 늘지 않았다. 중간 샷을 추가하니 B3a에서 111개가 더 들어갔다. B3b는 화면 전체가 가우시안에 지지되었으나, 그중 화면의 90.1%가 카메라 축 깊이 25 cm 미만이었다. 지원 깊이의 중앙값은 3.84 cm였다. 초기 월드를 단독으로 렌더했을 때도 중앙값은 3.84 cm였다. A가 배치 가이드의 골목 입구 일부분을 이웃 상점의 입면으로 만들었으며, 그 입면을 DA3로 배치한 결과가 직진 카메라와 겹쳤다. 카메라가 그 면을 지나자 B3c와 B4에서 지지가 급감했다. [첫 실행](evidence/cafe-memory-base.json) · [중간 샷 계획](cafe-memory-bridge.json) · [중간 샷 결과](evidence/cafe-memory-bridge-report.json) · [가까운 면과 우회 후보 진단](evidence/cafe-memory-route-diagnostic.json)

![직진 경로가 초기 추정 표면에 접근하고 그 뒤에서 지지를 잃는 세 포즈](evidence/cafe-memory-obstruction.jpg)

## 우회 후 코너 너머 보완

B3a까지 추가한 가우시안 30,345개를 그대로 불러왔다. 새로 선택한 D1–D3로 코너 바깥쪽을 돌아 기존 B4에 도달했다. A, B1–B3a, B4와 E1–E4의 포즈는 같고, D3와 B4 사이에 별도 검사 E5를 뒀다. 가우시안은 최종 39,674개였다. 시작의 25,560개와 앞선 두 실행의 가우시안 배열이 최종 배열의 동일한 접두부인지 독립적으로 비교했다. [우회 포즈와 시드](cafe-memory-detour.json) · [최종 지표와 카메라 기록](evidence/cafe-memory-report.json)

| 포즈 | 화면 지지율, 해당 샷 보완 전 → 후 | 채운 편집 광선 | 채택 시드 | 채택한 정합 |
|---|---:|---:|---:|---|
| D1 | 86.99% → 97.17% | 23,461 / 29,129 | 378292 | 전역 affine |
| D2 | 24.60% → 39.88% | 35,213 / 173,728 | 378301 | 전역 affine |
| D3 | 32.81% → 41.57% | 20,189 / 154,806 | 378311 | 표면별 affine |
| B4 | 28.12% → 32.75% | 10,614 / 163,548 | 378242 | 표면별 affine |

B4의 시드 378241은 보류 블록의 깊이 잔차가 더 작았으나, 깊이 보정만 적용한 층이 이전 카메라 중 하나에서 기존 지지 광선의 1.39% 앞에 놓여 0.6% 기준을 넘었다. 채택한 378242는 이전 카메라 중 최대 0.51%였다. 입면 윤곽을 재투영하면 문틀 주변과 난간의 가는 모서리에 찢어진 듯한 틈이 남았다. 코너 너머의 바닥과 새 입면 사이에도 접합선과 큰 무지지 영역이 보였다.

| 검사 뷰 | 전체 화면 지지율, 초기 → 최종 | 새로 지지된 광선 / 초기 미지지 광선 | 새 영역 커버리지 |
|---|---:|---:|---:|
| E1 | 99.91% → 99.95% | 0 / 0 | — |
| E2 | 98.80% → 99.28% | 1,051 / 2,618 | 40.15% |
| E3 | 92.32% → 98.55% | 14,236 / 17,218 | 82.68% |
| E4 | 35.86% → 45.81% | 22,903 / 147,768 | 15.50% |
| E5 | 3.88% → 38.58% | 79,942 / 221,450 | 36.10% |

E4의 새 영역은 중간 샷만 넣었을 때 0/147,768이었다. 우회가 그 영역 일부에 지지를 추가했으나, E4에서 카메라 가까이에 있던 면은 남았다. E5에서는 초기 지지 광선 8,950개 중 190개에 신규 전경이 생겼다. E1–E5의 초기 지지 광선은 최종 월드에서도 모두 지지를 유지했고, 공통 지지 깊이 차이의 P90은 0이었다.

E5의 남은 구멍은 동일 SDXL·포즈에서 재현했다. D2·D3·B4의 편집 픽셀이 20 m 상한을 넘는 지점과 affine·가림 검사 전후의 변화는 후속 진단에 기록했다. [E5 단계별 진단](cafe-memory-e5-diagnosis.md)

![보류 검사 E1–E5의 초기와 최종 렌더. 오른쪽 패널에서 초록색은 새 지지, 회색은 남은 미지지 영역](evidence/cafe-memory-coverage.jpg)

## 동일 카메라 복귀

전진 중에는 그 시점까지 추가된 월드를 렌더했다. 끝점에서부터는 최종 월드를 유지하면서 같은 위치와 방위를 역순으로 통과했다. 출발과 복귀의 카메라가 일치하는 640×360, 267프레임, 22.25초의 영상이다. [왕복 MP4](evidence/cafe-memory-roundtrip.mp4)

| 시작 관심 영역 | 초기 중심 수 | 최대 중심 이동 | 초기 윤곽의 2 px 내 복귀 | 신규 전경 / 기존 지지 광선 | RGB MAE (0–255) |
|---|---:|---:|---:|---:|---:|
| 문틀 | 1,236 | 0 m · 0 px | 294 / 295 | 0 / 10,923 | 0.18 |
| 난간 | 287 | 0 m · 0 px | 357 / 358 | 26 / 2,665 | 1.34 |

![같은 출발·복귀 카메라에서 확인한 문틀과 난간](evidence/cafe-memory-return.jpg)

원래 문틀과 난간의 위치는 유지됐다. 난간 관심 영역의 0.98%에 새 전경이 생겼고, 장면을 옆에서 보면 가늘고 뒤틀린 경계가 남는다. 따라서 확인한 범위는 한 블록에서 원래 구조를 보존하면서 일부 새 표면을 추가한 왕복이다. E5에서는 여전히 화면의 약 61%에 렌더 지지가 없다.

KCLOUD 단일 GRID A100D-20C에서 장치 전체 피크는 초기 사진 19.34 GB, 난간 편집 17.85 GB, 직진 확장 19.37 GB, 중간 샷 확장 19.34 GB, 우회 확장 8.08 GB였다. 우회 단계의 공유 GPU 시작 사용량은 3.18 GB로 앞선 실행의 14.44 GB보다 낮았다. 전체 최고 피크는 **19.37 GB**였다.

## 재현

~~~sh
root=runs/experiment-04/cafe-corner-memory-reproduction
exp=docs/experiment-04
python -m reconstruction.town_memory_anchor "$exp/town-block.json" "$exp/cafe-memory-route.json" \
  --sdxl "$SDXL_DIR" --output "$root/anchor"
python -m reconstruction.town_memory_anchor "$exp/town-block.json" "$exp/cafe-memory-route.json" \
  --sdxl "$SDXL_DIR" --rail-from "$root/anchor" --output "$root/anchor-railed"
python -m reconstruction.town_memory --geometry-mask --plan "$exp/cafe-memory-route.json" \
  --anchor "$root/anchor-railed" --regions "$exp/cafe-memory-landmarks.json" \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --output "$root/base"
python -m reconstruction.town_memory --geometry-mask --plan "$exp/cafe-memory-route.json" \
  --anchor "$root/anchor-railed" --regions "$exp/cafe-memory-landmarks.json" \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --bridge "$exp/cafe-memory-bridge.json" \
  --resume "$root/base" --output "$root/bridge"
python -m reconstruction.town_memory --geometry-mask --plan "$exp/cafe-memory-route.json" \
  --anchor "$root/anchor-railed" --regions "$exp/cafe-memory-landmarks.json" \
  --sdxl "$SDXL_DIR" --da3 "$DA3_DIR" --bridge "$exp/cafe-memory-detour.json" \
  --resume "$root/bridge" --output "$root/detour"
~~~

문틀·난간 좌표 파일은 실제 사용한 A의 SHA-256에 묶여 있다. 동일 A로 재생할 때는 아래처럼 보존한 입력을 복사하고 월드 확장부터 실행한다. [실행에 사용한 A](evidence/cafe-memory-anchor.png) · [A 메타데이터](evidence/cafe-memory-anchor.json)

~~~sh
mkdir -p "$root/anchor-railed"
cp "$exp/evidence/cafe-memory-anchor.png" "$root/anchor-railed/sdxl.png"
cp "$exp/evidence/cafe-memory-anchor.json" "$root/anchor-railed/anchor.json"
~~~

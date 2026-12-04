# 대표 결과와 비교 기준

## 메인 기여 · 카메라 이동 범위 확장

평면 공유 파노라마를 세 타일의 원통 캔버스로 넓히고, 이동하면서 새로 보이는 영역을 배경 가우시안으로 채웠습니다. 먼 깊이를 조정할 때 물체 내부의 깊이 굴곡을 보존해 앞뒤로 늘어나는 정도를 줄였습니다. 기본 속도 설정은 넓은 캔버스의 30스텝입니다. [파이프라인과 대조](wider-motion.md#바뀐-점)

![원래 장면과 확장 장면의 회전·전진 범위와 커버리지, 1차 깊이 보정과 최종 보정의 물체 늘어남 비교](media/wider-motion/motion-and-geometry.png)

| 장면 | 회전 한계 | 전진 한계 | 넓은 투어 최저 커버리지 | 깊이 방향 늘어남, 1차 → 최종 |
| --- | ---: | ---: | ---: | ---: |
| Tea Terraces | ±15° → ±50° | 2 → 12 m 이상 | 51.8% → 98.77% | 7.1 → 1.6배 |
| Indigo Lane | ±15° → ±50° | 1 → 12 m 이상 | 63.4% → 99.95% | 1.8 → 1.6배 |
| Alpine Pasture | ±15° → ±50° | 3 → 10 m | 63.5% → 99.51% | 3.1 → 1.9배 |

범위는 960 × 540, 수평 화각 80°에서 축을 하나씩 옮길 때 구멍이 1% 이하인 거리입니다. 앞 이동은 12 m까지 측정했습니다. 최저 커버리지는 같은 361프레임 경로에서 알파 0.8 이상이고 깊이가 유효한 픽셀 비율의 최솟값입니다. [축별 스윕](wider-motion.md#이동-범위) · [KCLOUD 재현 수치](../submission/experiments/fast_gen/results/wider-motion/summary.json)

깊이 방향 늘어남은 같은 RGB와 대응 픽셀에서 초기 disparity 보정과 형태 보존 보정을 비교한 상위 10%의 변형입니다. 원통 좌표의 역투영·재투영 왕복 오차는 약 0.00003 px였습니다. 전자는 깊이 조정에 따른 물체 모양을, 후자는 카메라 좌표 변환을 점검하는 값입니다. 복잡한 실제 장면의 절대 깊이나 독립적인 새 뷰의 위치를 재는 지표는 별도입니다. [물체 모양 보정과 원통 투영](wider-motion.md#바뀐-점) · [Tea 위에서 본 형상](media/wider-motion/top-tea.jpg) · [Tea 전진·회전 렌더](media/wider-motion/forward-tea.jpg)

같은 앵커에서 비교한 Tea Terraces 넓은 투어를 메인 데모로 사용합니다. 왼쪽은 원래 평면 장면, 오른쪽은 최종 30스텝 원통 장면입니다. [Tea 메인 영상](media/wider-motion/wide-compare-tea.mp4) · [Indigo](media/wider-motion/wide-compare-indigo.mp4) · [Pasture](media/wider-motion/wide-compare-pasture.mp4)

## 서브 기여 · FastGen 대표 두 조건

| 캔버스 | 대표 가속 | 파노라마 U-Net | 시간 | 품질 |
| --- | --- | ---: | --- | --- |
| 기존 평면 | 25 → 12스텝 Euler Karras | 50 → 24회 | 앵커·파노라마 15.07 → 12.13초, 같은 계측 구간 합계 35.34 → 32.83초 | 19스텝 참조 대비 평균 복귀 깊이 오차 3.54%, 5% 성능 기준 3/3 통과 |
| 넓은 원통 | 30 → 6스텝 종점 증류 | 90 → 18회 | 앵커·파노라마 20.83 → 13.45초, 월드 생성·가림 채움 174.50 → 149.71초 | 30스텝 참조 대비 평균 정면 깊이 오차 25.15%, 편집 PSNR 22.81 dB |

기존 캔버스의 시간 합계는 같은 KCLOUD 재현에서 앵커·파노라마 생성, DA2와 3DGS, 97프레임 렌더 구간을 더한 값입니다. 넓은 캔버스의 월드 시간은 가림 채움을 포함합니다. 각 값은 장면 세 개의 평균입니다. 6스텝 학습 crop은 기존 캔버스에서 5% 기준을 1/3 통과했습니다. 넓은 캔버스와 같은 6스텝으로 맞춘 대조와 LCM 결과도 함께 기록했습니다. [기존 시간 원본](../submission/experiments/fast_gen/results/reproduction/flat-fastgen-timing.json) · [19스텝 품질 참조](../submission/experiments/fast_gen/results/error-roi/demo/summary.json) · [넓은 캔버스 비교](../submission/experiments/fast_gen/results/wider-motion/fidelity.png) · [LCM 대조](../submission/experiments/fast_gen/RESEARCH.md#wider-motion-lcm-lora-재현)

![기존 캔버스의 앵커와 파노라마 시간, 계측 구간 합계, 복귀 깊이 및 U-Net 호출 수](media/wider-motion/flat-fastgen.png)

두 대표 영상은 같은 Tea Terraces 앵커·시드를 사용합니다. 기존 캔버스는 289프레임 전진 경로, 넓은 캔버스는 361프레임 넓은 경로입니다. 장면 생성의 두 조건은 각각 자기 캔버스의 기준과 비교합니다. [기존 12스텝 전진 투어](../submission/experiments/fast_gen/results/error-roi/demo/ghibli-tea-valley/karras12-forward.mp4) · [넓은 6스텝 투어](media/wider-motion/tea-terraces-distilled6-wide.mp4) · [넓은 30·6스텝 같은 카메라 비교](../submission/experiments/fast_gen/results/wider-motion/ghibli-tea-valley/wide-comparison.mp4)

## 피겨 재생성

Matplotlib 3.10.8에서 저장한 KCLOUD 계측과 [기존 확대 연구 수치](media/wider-motion/motion-overview-inputs.json)를 사용합니다. 저장소 루트에서 실행합니다.

```bash
study=submission/experiments/fast_gen
plot_dir="$(mktemp -d)"
python "$study/plot_wider_motion.py" \
  --flat-timing "$study/results/reproduction/flat-fastgen-timing.json" \
  --flat-demo "$study/results/error-roi/demo/summary.json" \
  --summary "$study/results/wider-motion/summary.json" \
  --motion-inputs docs/media/wider-motion/motion-overview-inputs.json --output "$plot_dir"
```

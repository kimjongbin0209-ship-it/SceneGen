# 제출본의 공유 파노라마 샘플링 19·40스텝 비교

후속 연구 질문, 선행 연구, ablation 순서와 새 결과는 [공유 파노라마 FastGen 연구 기록](RESEARCH.md)에 모은다.

## 연구 질문

동일한 초기 장면과 생성 조건에서, 제출본이 시선을 돌렸을 때 보여 주는 새 영역을 몇 스텝으로 생성해야 기존 장면의 외관과 구조를 유지할 수 있는가?

## 결과와 기준 선택

**19스텝을 후속 가속 실험의 기준으로 채택한다.** 두 장면에서 19스텝이 40스텝보다 제출 25스텝의 새 영역과 정면 재방문 RGB에 가까웠다. Indigo Lane에서 왼쪽으로 돌리면 기존 처마에 이어지는 건물 전면이 보이고, 오른쪽의 긴 지붕과 흰 벽도 접합 구간을 가로질러 이어진다. Tea Terraces에서 오른쪽의 산등성이와 차밭 윤곽이 세 조건에 공통으로 이어진다.

| 씬 | 새 영역 PSNR 19 / 40 | 재방문 RGB PSNR 19 / 40 | 경로 평균 커버리지 19 / 40 | 전체 시간 19 / 40 |
| --- | ---: | ---: | ---: | ---: |
| Indigo Lane | 31.36 / 29.14 dB | 35.78 / 35.17 dB | 99.852 / 99.776% | 42.34 / 45.91초 |
| Tea Terraces | 34.66 / 32.90 dB | 39.18 / 37.34 dB | 99.978 / 99.820% | 41.55 / 46.53초 |

파노라마 SDXL은 두 씬 모두 약 4.56초와 8.83초였다. 공통 경계 샘플의 가중 평균 RGB 점프는 Indigo Lane에서 34.31과 35.08, Tea Terraces에서 7.41과 8.35였다. 19·40스텝의 가이드, 보호 마스크, 원시 노이즈와 첫 두 crop 입력은 일치했다. 출력의 RGB 보호 코어도 제출 25스텝과 일치했다. 이 결과는 두 대표 씬의 조건별 한 번 실행에서 얻었다.

| 씬 | 생성·회전 화면 | 전체 투어 | 수치·해시 |
| --- | --- | --- | --- |
| Indigo Lane | [파노라마](results/anime-indigo-lane/panorama.jpg) · [좌우 회전 확대](results/anime-indigo-lane/rotation-details.jpg) · [재방문 포함 렌더](results/anime-indigo-lane/matched-views.jpg) | [19·25·40 투어](results/anime-indigo-lane/matched-tour.mp4) | [JSON](results/anime-indigo-lane/measurements.json) |
| Tea Terraces | [파노라마](results/ghibli-tea-valley/panorama.jpg) · [좌우 회전 확대](results/ghibli-tea-valley/rotation-details.jpg) · [재방문 포함 렌더](results/ghibli-tea-valley/matched-views.jpg) | [19·25·40 투어](results/ghibli-tea-valley/matched-tour.mp4) | [JSON](results/ghibli-tea-valley/measurements.json) |

## 사용한 제출 경로

`submission/final` 커밋 `b3ee82c0f94499b1a2557aeabd71c466f5e2c323`의 [공유 파노라마 재현 명령](../../README.md#synchronized-scenes-and-forward-tours)을 실행했다. 정면 앵커를 1,792 × 768 캔버스에 배치하고, 좌우 crop에서 겹치는 512픽셀의 예측을 매 Euler 스텝 합쳐 새 영역을 먼저 만든다. 이 전체 파노라마에서 깊이를 추정해 하나의 3DGS에 올리므로, 좌우 카메라는 같은 장면을 볼 수 있다. [공유 샘플러](../../synchronized_scene.py#L59) · [생성 설정과 카메라](../../inputs/unified-scene.json)

앞선 화면은 제출 보고서의 독립 생성 비교군에서 나온 것이었다. 독립 생성은 좌우 뷰를 따로 만든 뒤 정합하고, 남은 빈 픽셀은 `complete_turns`에서 추가로 채운다. 이 단계의 샘플링 횟수를 늘려도 이미 별도로 만들어진 처마와 벽의 연결은 달라지지 않았다. 제출본은 겹치는 영역의 예측을 생성 중에 공유한다. 이전 Tea Terraces 고정 기하 실험에서도 동기화한 파노라마가 이음새 주변 RGB 점프를 9.55에서 8.77로 낮췄다. [제출 비교군 설명](../../README.md#independent-comparison-and-indigo-lane-audit) · [생성·깊이 정합 분리 실험](../../comparison/tea-terraces/README.md)

실험 변수는 공유 파노라마의 **활성 샘플링 스텝 수**다. 제출본의 30스텝 설정과 strength 0.84는 25회 공유 업데이트에 해당한다. 매 업데이트에서 두 crop이 각각 U-Net을 한 번 호출하므로 19·25·40스텝의 순전파 수는 38·50·80회다. [실험 계측 코드](stage.py)는 원본 Euler Karras의 시작·끝 sigma 사이의 활성 스케줄 길이를 조절한다. 원래 앵커, 보호 영역, 프롬프트, 시드, 노이즈, 첫 두 crop의 U-Net 입력을 비교할 수 있도록 기록한다. 이후의 VAE 디코딩, 원본 앵커 혼합, 깊이 추정, 3DGS 생성, 97프레임 투어와 PLY 내보내기는 제출 코드를 실행한다.

참조 25스텝 장면은 KCLOUD에서 이전에 재현한 제출본이다. 두 씬의 앵커와 Gaussian 월드 SHA-256이 제출 기록과 일치했다. [Indigo Lane 참조 기록](../../evidence/unified/anime-indigo-lane.json) · [Tea Terraces 참조 기록](../../evidence/unified/ghibli-tea-valley.json)

## 화면과 지표

- `panorama.jpg`는 원본 앵커의 범위와 19·25·40스텝의 파노라마를 보여 준다. `rotation-details.jpg`의 첫 열은 정면 앵커만 3DGS에 올려 같은 각도에 투영했을 때의 실제 화면이다. 나머지 세 열은 각 파노라마를 3DGS로 만든 결과다.
- `matched-views.jpg`와 `matched-tour.mp4`는 같은 카메라를 사용한다. 왼쪽부터 19스텝, 제출 기준 25스텝, 40스텝이다. `return`은 투어의 마지막 정면 카메라다.
- 새 영역 PSNR은 파노라마에서 원래 앵커 이미지가 닿지 않는 픽셀을 대상으로 제출 25스텝과 비교한다. 회전 뷰의 새 영역 지표는 앵커만 렌더했을 때 지지가 낮고 세 조건에서 모두 완성된 픽셀을 대상으로 한다. 커버리지는 알파 0.8 이상이고 깊이가 유효한 픽셀 비율이다.
- 경계 RGB 점프는 제출 비교군에서 구한 이음새 주변의 공통 픽셀 쌍에서 잰 8비트 채널 평균 절대차다. 실제 구조물의 경계도 점수에 영향을 줄 수 있어서 확대 화면을 함께 확인한다.
- 전체 벽시계 시간에는 모델 로딩과 깊이 추정, 3DGS, 투어·PLY·뷰어 내보내기가 포함된다. 파노라마 샘플링 시간에는 VAE와 프롬프트 인코딩, 디코딩이 들어간다. Indigo Lane은 19→40, Tea Terraces는 40→19 순으로 같은 GPU에서 각 조건을 한 번 실행했다.

## KCLOUD 재현

[제출본의 모델과 CUDA 설정](../../README.md#reproduce-on-kcloud)을 사용한다. 서버에서 검증된 SDXL Base, DA2 Metric Outdoor Small, GRID A100D-20C, PyTorch 2.6.0+cu124, Diffusers 0.36.0, gsplat 1.5.3, FFmpeg 7.0.2를 썼다. `study`는 이 디렉터리, `submission`은 제출 코드 디렉터리, `reference`는 제출본의 25스텝 재현 결과가 있는 디렉터리다.

```bash
export PYTHONPATH="$submission:$submission/src:${PYTHONPATH:-}"
python "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
  --cuda-bootstrap "$bootstrap" --output "$runs"
python "$bootstrap" "$study/compare.py" --runs "$runs" --source "$submission" \
  --reference "$reference" --depth "$depth" --output "$evidence" \
  --revision b3ee82c0f94499b1a2557aeabd71c466f5e2c323 \
  --scene anime-indigo-lane --scene ghibli-tea-valley
```

서버의 19·40스텝 씬과 실행 로그는 `/root/creativegen-fast-gen.keAeG6/sync_generation`에 있다. 참조 25스텝은 `/root/creativegen-final-validation.FjmkK4/results/shared`에 있다.

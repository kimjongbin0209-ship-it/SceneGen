# 공유 파노라마 FastGen 연구 기록

## 연구 질문

1. **같은 정면 앵커·마스크·시작 노이즈에서, 공유 파노라마의 샘플링을 19스텝에서 4스텝이나 2스텝으로 줄여도 새로 보이는 영역과 최종 3DGS의 회전·재방문을 재현할 수 있는가?**
2. **같은 2·4스텝 예산에서 학생이 실제로 지나가는 중간 상태에 교사의 방향을 가르치면 도착점 지도보다 충실도가 좋아지는가? 앵커 접합부를 따로 감독하면 최종 회전 경계에도 추가 개선이 남는가?**

4스텝을 주력으로 검증하고, 같은 품질 기준을 통과하는 가장 짧은 스케줄을 고른다. 19스텝이 교사와 평가 참조다. 8·12스텝을 포함해 속도와 품질의 변화 폭을 기록한다. [19스텝 기준 선정과 실제 화면](README.md#결과와-기준-선택)

기준 경로는 제출본의 좌우 crop 예측을 같은 latent에 합치고 매 스텝 보호 영역을 같은 노이즈로 복원한다. 이후 파노라마에서 깊이를 추정해 하나의 3DGS를 만든다. 두 crop을 평가하므로 공유 스텝 2·4·8·12·19는 파노라마 U-Net 평가 4·8·16·24·38회다. 정면 앵커 생성과 3DGS 저장도 전체 시간에 포함한다. [제출 샘플러](../../synchronized_scene.py#L59) · [스텝 계측](stage.py)

## 강연과 가까운 선행 연구

2026년 12월 2일 KAIST Julius Berner 강연의 공개 소개에는 flow maps와 Parallel Decoding Distillation이 명시되어 있고, 대표 그림의 출처도 PDD다. 아래 후보의 구분은 공개 소개와 원문을 바탕으로 한 해석이다. [KAIST 강연 공지](https://generative-models.kaist.ac.kr/guest-lecture-julius-berner/) · [Berner 연구 목록](https://jberner.info/research.html)

| 연구 | 확인한 핵심과 적용 지점 |
| --- | --- |
| **Parallel Decoding Distillation** | 한 번의 학생 순전파에서 여러 소구간의 평균 속도를 예측한다. 이 예측으로 만든 중간 상태에서 교사를 다시 평가해 그 구간의 속도 타깃을 만든다. 강연 단서와 가장 직접 연결되는 방법이다. [PDD §3, 식 9–11](https://arxiv.org/html/2607.26004#S3) |
| **Parametric Trajectory Distillation** | 학생이 한 구간의 평균 속도와 곡률을 예측한다. 학생 곡선 위에서 교사 속도를 샘플링해 그 지점의 접선과 맞춘다. 곡률 헤드는 학습에만 쓰며 추론에서는 평균 속도로 이동한다. 본 실험의 곡률 확장 후보에 해당한다. [PTD §3.1–3.3](https://arxiv.org/html/2610.11498#S3) |
| **Align Your Flow, MeanFlow** | 교사 방향으로 시작점을 조금 옮겨도 같은 목표 시점에 도착하도록 만드는 해석은 Eulerian flow-map 계열에 해당한다. 순간 속도에서 구간 길이와 방향 미분의 곱을 빼는 식을 기억한다면 MeanFlow의 평균 속도 타깃과도 맞는다. [Align Your Flow](https://research.nvidia.com/labs/toronto-ai/AlignYourFlow/) · [MeanFlow 식 5–9](https://arxiv.org/html/2505.13447) |
| **Progressive Distillation, AnyFlow** | 교사의 여러 구간 이동을 학생의 한 번 이동으로 학습하는 비교 기준과, 다양한 길이의 이동을 한 모델에 학습시키는 확장의 근거다. [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [AnyFlow](https://arxiv.org/abs/2605.13724) |
| **TurboFill** | 4스텝 인페인팅과 배경을 보존하는 손실에 대한 가까운 선행 연구다. DMD2 위에 인페인팅 어댑터를 학습했다. 여기서는 같은 seed의 공유 파노라마와 최종 회전 렌더를 재현하는 문제를 평가한다. [TurboFill](https://arxiv.org/abs/2504.00996) |
| **MultiDiffusion, GaMO, DD3G** | MultiDiffusion은 공유 제약으로 여러 crop을 묶는다. GaMO는 기하를 이용해 기존 카메라의 화각을 확장한다. DD3G는 다중 뷰 확산 모델의 궤적을 직접 3D Gaussian 생성기에 전달한다. 이 연구들과 함께 인용하고, 본 실험의 기여는 공유 파노라마에서 같은 호출 예산으로 얻는 경계·재방문 충실도의 변화로 검증한다. [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [GaMO](https://arxiv.org/abs/2512.25073) · [DD3G](https://ieeexplore.ieee.org/document/11622881) |

## 우리 궤적에 적용하는 손실

여기서 **궤적은 두 crop을 합친 파노라마 latent가 노이즈 수준 \(\sigma\)에 따라 이동하는 경로**다. 동일한 시작점과 구간 길이에서 교사의 구간 끝점을 맞추는 것과, 그 두 점으로 만든 평균 속도를 맞추는 것은 오차의 스케일만 다르다. 중간 궤적을 감독하려면 학생이 만든 중간 latent에서 교사가 가리키는 방향을 계산한다.

- **도착점 지도** \(L_{\mathrm{end}}\)는 각 짧은 학생 스케줄의 다음 \(\sigma\)에서 19스텝 교사 latent를 맞춘다. 양쪽 끝을 교사의 노이즈 격자에 맞추고, 같은 공유 입력과 편집 마스크를 쓴다.
- **중간 방향 지도** \(L_{\mathrm{dir}}\)는 학생이 예측한 이동으로 구간 안의 \(z_{\mathrm{mid}}^S\)를 만든 뒤, 그 상태의 교사 방향을 구한다. 교사의 좌우 clean 예측을 원래 가중치로 합친 \(\hat z_{0}^{T}\)를 써서 \(v_T=(z_{\mathrm{mid}}^S-\hat z_{0}^{T})/\sigma_{\mathrm{mid}}\)를 계산한다. \(\sigma\)가 감소하는 방향으로 적분하며, 보호 latent는 같은 노이즈로 복원한다. 위치와 교사 타깃에 stop-gradient를 적용하고, 편집 영역에서 학생 구간 기울기 \(\partial_\sigma z_S\)와 \(v_T\)의 평균 제곱 오차를 계산한다. 첫 실험은 직선 구간과 중간 지점 한 개로 시작한다.
- **접합부 지도** \(L_{\mathrm{seam}}\)는 앵커와 새 영역을 가로지르는 좁은 띠에서 최종 학생·교사 파노라마의 RGB 기울기를 맞춘다. 보호 코어가 손실을 대부분 차지하지 않게 각 영역의 유효 픽셀 수로 정규화한다. crop 합치기 자체는 기준 코드로 적용한다. crop 중첩부 감독이 필요하면 합치기 **직전** 교사와 학생의 좌우 clean 예측 불일치를 비교하는 실험으로 추가한다.

처음에는 \(L_{\mathrm{end}}+\lambda_{\mathrm{dir}}L_{\mathrm{dir}}\)로 중간 지도의 효과를 확인한다. 접합부 항 \(\lambda_{\mathrm{seam}}L_{\mathrm{seam}}\)은 다음 대조에서 추가한다. 두 가중치의 0이 각 비교의 대조군이다. 교사 질의는 학습 비용으로 기록하며, 배포 모델은 학생의 2·4스텝 예산으로 렌더한다. [PDD 학습 알고리즘](https://arxiv.org/html/2607.26004#S3) · [PTD 곡선과 손실](https://arxiv.org/html/2610.11498#S3.SS2)

## 권장 ablation 순서

| 순서 | 바꿀 변수 | 확인할 결과 |
| --- | --- | --- |
| 1 | **고정 Karras 스텝 수만 변경.** 2·4·8·12·19에서 같은 앵커, 가이드, 마스크, 시작 sigma와 노이즈를 쓴다. | 새 영역, 접합부, 좌우 회전, 재방문의 품질이 처음 크게 떨어지는 스텝과 실제 시간. |
| 2 | **학습 없는 스케줄과 solver 대조.** 2·4에서 시작·종료 sigma를 고정하고, 19스텝 격자의 중간 sigma 후보를 검증 장면에서 고른다. 선정 시간표에서 Euler와 DPM-Solver++(2M) 또는 UniPC를 한 번에 하나씩 바꾼다. solver별 latent 스케일·이력·보호 복원을 점검한다. | 스텝 배치와 수치 적분으로 회복되는 양. 기존 코드의 2스텝 sigma는 약 \(5.696\to0.041\to0\)이므로 중간 sigma를 풀어 준 대조가 중요하다. [현재 sigma 구성](stage.py#L20) · [Align Your Steps](https://proceedings.mlr.press/v235/sabour24a.html) · [DPM-Solver++](https://arxiv.org/abs/2211.01095) · [UniPC](https://arxiv.org/abs/2302.04867) |
| 3 | **도착점 증류.** 19스텝 공유 latent를 캐시하고, 고른 Euler 시간표의 구간 끝점을 맞추는 팀 학습 LoRA를 붙인다. 4스텝을 먼저 검증한 뒤 2스텝에 같은 비교를 적용한다. | 같은 시간표에서 모델 학습만으로 회복되는 양. |
| 4 | **중간 방향 증류.** 우선 같은 중간 sigma의 캐시된 교사 경로에서 방향을 얻는다. 이어서 같은 지점 선택과 손실로 질의 위치만 학생 중간 상태로 바꾼다. 학생의 이전 예측에서 다음 구간을 시작하는 방식도 질의 위치 효과를 확인한 뒤 한 변수로 추가한다. | 구간 중간 감독의 효과와 학생 상태에서 질의하는 효과. 같은 LoRA·스케줄·학습 입력을 사용하고 교사 호출 수와 학습 시간을 함께 기록한다. [PDD](https://arxiv.org/html/2607.26004#S3) · [PTD](https://arxiv.org/html/2610.11498#S3) |
| 5 | **접합부 손실.** 채택된 방향 증류에서 \(\lambda_{\mathrm{seam}}=0\)과 개발 장면에서 선정한 값을 비교한다. | 처마·담장 경계와 같은 좌우 회전 렌더에서의 개선이 새 영역의 질감·커버리지와 함께 유지되는지. |
| 6 | **2스텝 확장.** 긴 구간에서 오차가 남으면 직선 학생 구간에 PTD 방식의 학습용 곡률 항 하나를 추가한다. 필요하면 PDD 방식의 소구간 방향 헤드 또는 4스텝 예산 안에서 학생 3회+마지막 보정 1회를 별개 대조로 검토한다. | 동일한 추론 예산에서 구간 표현 또는 마지막 보정이 주는 개선. 추가 U-Net 평가를 쓰는 보정은 다른 조건에서도 같은 총 호출 예산을 적용한다. [PTD 추론](https://arxiv.org/html/2610.11498#S3.SS3) · [FastGen 구현](https://github.com/NVlabs/FastGen) |
| 7 | **시스템 시간.** 선택된 품질 설정에서 프롬프트·VAE·교사 latent 캐시, 두 crop 배치 처리, 커널 최적화와 비동기 내보내기를 한 항씩 확인한다. | 논리적인 crop 평가 수, GPU 순전파·파노라마 시간, 3DGS 준비 시간과 영상 포함 벽시계 시간. 배치 처리 전후의 픽셀과 VRAM, 캐시 전후의 첫 실행과 반복 실행을 기록한다. |

2·4스텝에서 도착점·방향·접합부를 같은 스케줄로 비교하는 것이 본문 실험이다. CFG의 시간별 조절, 구간마다 다른 교사 질의 수, DMD2나 TurboFill 같은 분포 손실은 어떤 품질이 남아 있는지 본 뒤 한 요인씩 추가할 후속 대조다. [DMD2](https://arxiv.org/abs/2405.14867) · [TurboFill](https://arxiv.org/abs/2504.00996)

## 판정과 기록 방식

- **입력과 예산**은 팀이 작성한 동일 프롬프트·앵커·가이드·보호 마스크·시드·시작 노이즈·카메라·해상도를 기록한다. 각 조건이 파노라마와 최종 3DGS에 사용한 U-Net 호출을 계측한다. 중간 교사 질의, 정면 앵커, 추론 보정이나 refiner 호출이 있으면 단계별로 합계를 남긴다.
- **훈련과 검증**은 장면과 프롬프트 계열로 나눈다. 개발 장면에서 sigma와 손실 가중치, 품질 허용 오차를 정한 뒤 홀드아웃 장면에 고정해 적용한다. 20 GB KCLOUD에서 각 훈련 방식의 메모리와 시간을 확인한다. 교사는 gradient를 끄고, 첫 시도에서는 캐시한 공동 latent와 학습용 LoRA만 사용한다.
- **품질**은 19스텝 기준과 비교한다. 새 영역 PSNR, 접합부 기울기 오차, 동일 좌우 카메라의 확대 렌더, 재방문 RGB·깊이, 공통 지지 영역과 경로 커버리지를 함께 기록한다. 공통 지지 영역에서만 계산되는 오차는 커버리지 변화와 함께 해석한다. 이 기준은 교사 씬 재현을 측정한다.
- **시간**의 기존 기준은 19스텝 파노라마 약 4.56초와 전체 41.6~42.3초다. 파노라마가 전체의 약 11%이므로 씬 생성과 영상 내보내기 각각에서 실제 개선 폭을 측정한다. [기존 결과와 타이밍](README.md#결과와-기준-선택)
- **과제 범위**는 CreativeGen 제출본에서 출발한 가속 연구다. CreativeGen 공개 안내는 허용 SDXL Base와 팀 학습 어댑터를 명시한다. 문헌의 TurboFill·DMD2·LCM-LoRA는 방법 참고용이다. 자체 교사 신호는 팀 입력으로 허용 모델을 실행해 직접 계산하는 설계이며, 공개 안내의 학습 데이터 조항은 이런 증류 타깃을 별도로 명시하지 않는다. 별도 과제인 FastGen Challenge는 포켓몬 데이터와 처음부터 학습한 모델의 기준을 사용한다. [CreativeGen 규정](https://generative-models.kaist.ac.kr/creativegen/#important-notes) · [FastGen Challenge](https://generative-models.kaist.ac.kr/fastgen/)

### 누적 기록

| 날짜 | 상태 | 결정과 근거 |
| --- | --- | --- |
| 2026-12-02 | 기준 확정 | 공유 파노라마 19·40 비교에서 19스텝을 교사와 기준 출력으로 선택했다. [KCLOUD 결과와 화면](README.md#결과와-기준-선택) |
| 2026-12-02 | 설계 | 4스텝을 주력, 2스텝을 최저 예산으로 두었다. PDD·PTD를 토대로 같은 스케줄에서 도착점 지도, 중간 방향 지도, 접합부 지도를 순서대로 검증한다. [강연](https://generative-models.kaist.ac.kr/guest-lecture-julius-berner/) |
| 2026-12-02 | 깊이 비교 | 동일한 19스텝 Indigo Lane 파노라마에서 DA3에 K를 전달했다. DA2에서 처마 경계가 더 매끈했고 평균 커버리지도 높았다. [실행 기록](#da3-깊이-단독-교체) |
| 2026-12-02 | 장면 확장 검증 | Tea Terraces와 Alpine Pasture를 추가했다. Alpine Pasture는 두 조건이 비슷했고 Tea Terraces의 DA3는 전진 시 포인트 스케일 문제가 드러났다. [세 장면 비교](#세-제출-장면에서의-깊이-비교) |

후속 기록은 이 표에 연구 질문의 변경, 시행한 대조, 결론, 코드 커밋, 서버 기록과 결과 화면의 링크를 추가한다.

## DA3 깊이 단독 교체

KCLOUD에서 Indigo Lane의 기존 19스텝 결과와 DA3 + K를 비교했다. 앵커, 파노라마 PNG, 생성 설정, 경로가 일치했고 두 조건에서 파노라마 U-Net 호출은 38회였다. DA3에는 1,024 × 576 앵커와 1,792 × 768 파노라마 각각의 K를 전달했다. 공식 전처리가 보정한 K를 카메라 인코더에서 확인했다. 두 깊이 호출은 각 카메라의 로컬 좌표계에서 수행했고, 깊이 스케일 정합과 3DGS 리프팅은 제출 코드로 실행했다. [DA3 체크포인트](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7) · [어댑터](da3_depth.py)

| 지표 | DA2 | DA3 + K |
| --- | ---: | ---: |
| 97프레임 평균 커버리지 | 99.852% | 99.519% |
| 경로 최저 커버리지 | 99.129% | 98.409% |
| 깊이 및 3DGS 리프팅 단계 | 3.52초 | 23.45초 |
| 전체 실행 시간 | 42.34초 | 64.26초 |

전진과 후진 화면에서 DA3 + K의 왼쪽 처마 끝 주변에 흩어진 점이 눈에 띈다. 오른쪽 지붕 윤곽도 DA2 쪽이 매끈하다. DA2가 Indigo Lane의 이 설정에서 더 자연스럽고 커버리지가 높았다. 커버리지는 알파 0.8 이상이고 깊이가 유효한 픽셀의 비율이다. 시간은 모델 로딩과 체크섬 계산을 포함한 조건별 한 번의 실행에서 얻었다. [동일 카메라 화면](results/da3-depth/anime-indigo-lane/matched-views.jpg) · [전체 투어](results/da3-depth/anime-indigo-lane/matched-tour.mp4) · [K·타이밍·해시](results/da3-depth/anime-indigo-lane/measurements.json)

### 지붕 경계에서 본 깊이와 포인트 좌표

저장된 두 `world.npz`의 포인트를 원래 파노라마 카메라로 다시 투영했다. 오른쪽 지붕의 x=1313~1433 구간에서 8픽셀 간격으로 16개 열을 골랐다. 각 열에서 y=226~247 사이 밝기가 가장 크게 떨어지는 곳을 RGB 경계로 잡고, 경계에서 떨어진 위치의 카메라 깊이 중앙값을 비교했다. 표의 값은 리프팅에 사용된 장면 좌표 단위다.

| 지붕 위에서 아래로 | DA2 | DA3 + K |
| --- | ---: | ---: |
| 약 18픽셀 위, 하늘 | 21.60 | 43.56 |
| 약 2픽셀 아래, 지붕 경계 부근 | 26.52 | 33.18 |
| 약 18픽셀 아래, 지붕 안쪽 | 26.57 | 11.67 |

이 구간에서 DA3의 하늘과 지붕 순서는 그림의 가림 관계와 맞는다. 지붕 윤곽 부근에는 내부보다 멀리 배치된 포인트가 남는다. 제출 리프팅은 깊이로 각 Gaussian의 중심을 정하고, 깊이가 급변할 때 footprint가 경계를 가로질러 늘어나는 것을 제한한다. 중간 깊이로 이미 배치된 중심은 남기 때문에 카메라를 이동하면 흩어진 점으로 보일 수 있다. DA3의 파노라마 깊이는 504 × 210에서 1,792 × 768로 bicubic 보간했고, 공식 모델은 하늘 깊이를 별도로 처리한다. 두 단계가 경계에 미친 영향은 현재 기록에서 각각 추정할 수 없다. [제출 리프팅](../../src/reconstruction/geometry.py#L173) · [DA3 하늘 처리](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/da3.py#L418)

생성한 RGB에는 정답 3D나 촬영 거리 정보가 없다. K는 픽셀의 시선 방향을 정하고, 단일 시점에서 그 방향을 따라 얼마나 떨어져 있는지는 깊이 모델이 추정한다. 여기서는 가까운 면과 먼 면의 순서, RGB 윤곽과 깊이 변화 위치, 시점 이동에서의 렌더 품질을 관찰했다.


KCLOUD 재현에는 [DA3 소스 `3d835ec`](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)와 위 체크포인트의 로컬 폴더 `$da3`를 사용한다. `$da2_runs`는 [기존 19스텝 실행](README.md#kcloud-재현) 결과가 있는 디렉터리다. 제출 코드와 `gsplat`·FFmpeg 설정은 그 실행과 같다.

```bash
export PYTHONPATH="$da3_source/src:$submission:$submission/src:${PYTHONPATH:-}"
python "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$da3" \
  --depth-backend da3 --scene anime-indigo-lane --steps 19 \
  --cuda-bootstrap "$bootstrap" --output "$da3_runs"
python "$study/compare_depth.py" --da2 "$da2_runs" --da3 "$da3_runs" \
  --scene anime-indigo-lane --output "$evidence"
```

서버의 DA3 전체 출력과 로그는 `/root/creativegen-fast-gen.keAeG6/da3_depth_runs/anime-indigo-lane/19`에 있다.

## 세 제출 장면에서의 깊이 비교

Indigo Lane 결과에 Tea Terraces와 Alpine Pasture를 추가해 [제출 설정](../../inputs/unified-scene.json)에 있는 세 장면을 모두 비교했다. KCLOUD의 GRID A100D-20C에서 Tea Terraces는 DA2→DA3, Alpine Pasture는 DA3→DA2 순으로 실행했다. 각 장면의 두 조건에서 앵커와 파노라마 PNG 해시, 생성 설정, 97프레임 카메라 경로가 일치했다. 공유 샘플링 19스텝과 좌우 crop을 합한 U-Net 호출 38회를 확인했다. DA3는 앵커와 파노라마의 K를 받아 깊이를 출력했고, 두 조건 모두 제출 리프팅을 사용했다.

| 장면 | 평균 커버리지 DA2 / DA3 + K | 최저 커버리지 DA2 / DA3 + K | 전체 시간 DA2 / DA3 + K |
| --- | ---: | ---: | ---: |
| Indigo Lane | 99.852% / 99.519% | 99.129% / 98.409% | 42.34초 / 64.26초 |
| Tea Terraces | 99.978% / 86.828% | 99.843% / 38.859% | 44.01초 / 67.58초 |
| Alpine Pasture | 99.999% / 99.964% | 99.993% / 99.862% | 42.75초 / 69.22초 |

시간은 모델 로딩, 체크섬, 렌더와 내보내기를 포함한 조건별 한 번의 벽시계 측정이다. 커버리지는 알파 0.8 이상이고 카메라 깊이가 0.1보다 큰 픽셀의 비율이다. [커버리지 계산](../../src/reconstruction/rendering.py#L41) · [전진 시점 비교](results/da3-depth/matched-forward.jpg)

- **Indigo Lane**에서 DA3는 처마와 지붕 끝에 흩어진 점이 눈에 띈다. [좌우·전후 시점](results/da3-depth/anime-indigo-lane/matched-views.jpg) · [투어](results/da3-depth/anime-indigo-lane/matched-tour.mp4) · [측정 기록](results/da3-depth/anime-indigo-lane/measurements.json)
- **Tea Terraces**의 DA3 월드는 전진 시점에 마을 형태가 흐려지고 후진과 좌우 시점에서 파노라마 바깥이 드러난다. 정면 출발과 정면 복귀의 커버리지는 두 조건 모두 100%였다. [좌우·전후 시점](results/da3-depth/ghibli-tea-valley/matched-views.jpg) · [투어](results/da3-depth/ghibli-tea-valley/matched-tour.mp4) · [측정 기록](results/da3-depth/ghibli-tea-valley/measurements.json)
- **Alpine Pasture**에서는 두 깊이 추정 모두 소와 오두막을 유지했다. 오른쪽 시점의 DA3 렌더에서 오두막 옆 수목과 지붕의 가장자리가 조금 더 퍼져 보인다. [좌우·전후 시점](results/da3-depth/meadow/matched-views.jpg) · [투어](results/da3-depth/meadow/matched-tour.mp4) · [측정 기록](results/da3-depth/meadow/measurements.json)

Tea Terraces의 `world.npz`에서 Gaussian 중심의 원래 파노라마 카메라 깊이 중앙값은 장면 단위로 DA2 8.41, DA3 0.98이었다. DA3의 앵커 대비 파노라마 깊이 보정 배율은 제출 코드의 상한인 1.85에 도달했다. 같은 경로의 1.18단위 전진 시점의 카메라 좌표로 중심을 변환했을 때 깊이가 0 이하인 중심의 비율은 DA2 0%, DA3 57.28%였다. 이 시점이 DA3의 최저 커버리지 프레임이다. 이 기록은 생성 RGB의 정답 깊이 없이도 현재 리프팅과 카메라 이동에서 깊이 스케일이 얼마나 달라졌는지 보여 준다. [깊이 보정 코드](../../synchronized_scene.py#L199) · [세 장면의 좌표 진단](results/da3-depth/geometry-diagnostics.json)

추가 장면은 [위 재현 명령](#da3-깊이-단독-교체)의 `--scene`에 `ghibli-tea-valley`와 `meadow`를 각각 지정한다. DA2 실행은 `--depth-backend da2`와 기존 DA2 체크포인트를 사용한다. 새 `world.npz`, 렌더, 로그는 서버의 `/root/creativegen-fast-gen.keAeG6/da3-multiscene.PN5qXD`에 있다. 세 장면의 커버리지와 실행 시간은 현재 19스텝 리프팅의 기준으로 DA2를 지지한다.

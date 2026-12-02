# 공유 파노라마 FastGen 연구 기록

실험 설계와 근거는 [3차 도착점과 PF-ODE 일관성 증류](#3차-도착점과-pf-ode-일관성-증류-비교-설계)와 [4차 중간 방향 비교](#4차-같은-중간-sigma에서-교사-질의-위치-비교)에 있다. 앞선 무학습 결과는 [2차 노이즈 배치와 solver 비교](#2차-동일-호출-수-노이즈-배치와-solver-비교)에 있다.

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
- **훈련과 검증**은 장면과 프롬프트 계열로 나눈다. 개발 장면에서 sigma와 손실 가중치, 성능 기준를 정한 뒤 홀드아웃 장면에 고정해 적용한다. 20 GB KCLOUD에서 각 훈련 방식의 메모리와 시간을 확인한다. 교사는 gradient를 끄고, 첫 시도에서는 캐시한 공동 latent와 학습용 LoRA만 사용한다.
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
| 2026-12-02 | 1차 실행안 검토 | DA2를 고정하고 기존 Euler Karras의 2·4·8·12·19스텝을 비교하는 설계를 작성했다. 노이즈 시간표, solver, 학습 조건은 앞 단계의 수치와 화면을 검토한 뒤 정한다. [승인 범위](#평가-승인-범위-이후-결정) |
| 2026-12-02 | 1차 완료 | 19스텝 참조 3건을 정확히 재현하고, 같은 고정 Karras의 2·4·8·12스텝을 비교했다. 2·4스텝에서 새 영역의 질감과 경계 품질이 감소했다. [결과와 재현](#1차-고정-karras-스텝-비교-결과) |
| 2026-12-02 | 2차 완료 | 복귀 깊이 오차 5% 이하는 동일 예산의 미학습 기준을 넘기 위한 성능 기준, 1% 미만은 목표로 삼았다. 동일 격자의 4스텝 DPM-Solver++는 평균 오차를 낮췄고 12스텝만 단축 조건에서 세 장면 5%를 통과했다. [결과와 재현](#2차-동일-호출-수-노이즈-배치와-solver-비교) |
| 2026-12-02 | 3차 설계 검토 | 같은 4스텝 Euler에서 미학습, 도착점 LoRA, PF-ODE 일관성 LoRA를 비교하는 안을 작성했다. 학습 후보 원문과 CreativeGen 규정을 확인했다. [검토안](#3차-도착점과-pf-ode-일관성-증류-비교-설계) |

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

## DA2 고정 후 실행안

2026-12-02 검토안. **같은 입력에서 19스텝 공유 파노라마와 최종 3DGS를 어느 정도까지 재현하면서 생성 시간을 줄일 수 있는가?** 후속 질문은 **4스텝의 같은 시간표에서 학생이 실제로 지나가는 중간 상태에 준 교사 방향이 도착점 감독에 더해 경계와 회전 렌더를 개선하는가?**로 둔다. 4스텝을 첫 학습 후보, 2스텝을 최저 호출수 후보로 둔다. DA2와 19스텝 Euler Karras를 기준으로 삼는다. [19스텝 기준 선정](README.md#결과와-기준-선택) · [세 장면의 DA2 비교](#세-제출-장면에서의-깊이-비교)

### 공통 경로와 변경 지점

```mermaid
flowchart LR
    A[SDXL 정면 앵커] --> B[공유 가이드와 마스크]
    B --> C[좌우 crop 예측을 합치는 파노라마 샘플러]
    C --> D[DA2 깊이와 3DGS 리프팅]
    D --> E[97프레임 카메라 경로]
    C -. 19스텝 latent 기록 .-> T[교사 상태와 방향]
    T -. 학습 .-> S[팀 학습 LoRA]
    S -. 학습 비교 조건 .-> C
```

스텝·solver 대조는 `outpaint`에서 좌우 clean 예측을 합친 다음 공통 latent를 업데이트하는 지점에 둔다. 학습 대조는 좌우 crop의 U-Net에 동일한 LoRA를 적용하고, 손실을 합친 latent에 건다. 같은 정면 앵커, 프롬프트·CFG, guide, 보호 마스크, 원시 노이즈, 시작 latent·sigma, crop 위치·가중치, 카메라를 모든 짝에 사용한다. 보호 영역은 각 업데이트 뒤 원래 guide latent에 같은 노이즈를 더해 복원한다. RGB 혼합과 DA2 정합부터 경로 렌더까지는 제출 코드를 실행한다. 첫 승인 범위에서는 `run.py`의 스텝 옵션과 `stage.py`의 계측을 확장하고, `compare.py`의 마스크·렌더 비교를 19스텝 참조에 적용한다. [파노라마 업데이트](../../synchronized_scene.py#L86) · [마스크와 경로 비교](compare.py#L38) · [활성 스텝 계측](stage.py#L52)

| 공유 업데이트 | 2 | 4 | 8 | 12 | 19 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 파노라마 U-Net 순전파 | 4 | 8 | 16 | 24 | 38 |

좌우 crop이 매 업데이트에 각각 한 번 호출된다. 각 호출 안에서 CFG의 두 입력을 배치로 처리한다. 정면 앵커의 33회는 전체 생성 호출수에 따로 합산한다. 2·4스텝 결과에서 파노라마 호출은 각각 약 89%·79% 줄어든다. 기존 19스텝 파노라마가 전체 벽시계 시간의 약 11%였으므로 파노라마 시간과 전체 벽시계 시간을 둘 다 측정한다. [정면 샘플러](../../src/reconstruction/sdxl.py#L21) · [기존 타이밍](README.md#결과와-기준-선택)

### 실험 순서와 대조군

| 단계 | 한 번에 바꾸는 변수 | 비교 조건과 확인할 것 |
| --- | --- | --- |
| 1. 스텝 수 | 기존 Euler Karras 규칙의 활성 스텝 | Indigo Lane, Tea Terraces, Alpine Pasture에서 각각 2·4·8·12·19, 총 15조건. 19를 재실행해 참조와 맞는지 확인한다. 스텝별 이미지 충실도, 회전·전진에서의 손실, 실행 시간을 잰다. |
| 2a. 시간표 | 같은 스텝 안의 양수 sigma 위치 | 시작 sigma와 종료 0을 고정하고 기존 Karras와 교사 격자에서 선택한 노이즈 위치를 비교한다. 2스텝은 내부 양수 sigma 한 개가 변수다. 4스텝은 3개 중 한 점씩 바꾼다. |
| 2b. 적분기 | 같은 4스텝 시간표의 Euler / DPM-Solver++(2M) | SDXL 입력에 실제로 들어간 sigma·timestep과 보호 latent가 같도록 VP 좌표를 맞춘다. 일치가 확인된 경우를 solver 대조로 기록한다. 첫·마지막 업데이트의 차수와 실제 호출수를 함께 확인한다. [시간표 선행 연구](https://proceedings.mlr.press/v235/sabour24a.html) · [DPM-Solver++](https://arxiv.org/abs/2211.01095) |
| 3. 도착점 지도 | 선택한 4스텝 Euler 경로에 팀 학습 LoRA 추가 | 초기 가중치 그대로인 4스텝과 도착점 손실로 학습한 4스텝을 비교한다. 교사와 학생의 구간 끝 sigma가 같도록 교사 격자 위에서 시간표를 정한다. |
| 4a. 중간 방향 | 도착점 손실에 중간 방향 손실 추가 | 중간 sigma의 캐시된 교사 방향을 사용한다. 3번과 같은 초기 LoRA, 데이터, 옵티마이저 업데이트 수, 추론 호출수에서 중간 감독의 효과를 잰다. |
| 4b. 교사 질의 위치 | 교사 중간 상태 / 학생 중간 상태 | 같은 sigma와 손실에서 질의 위치만 바꾼다. 학생 중간 상태에 교사를 다시 평가했을 때 4a보다 새 영역·경계·최종 3DGS가 19스텝에 가까워지는지 검증한다. [PDD §3, 식 11](https://arxiv.org/html/2607.26004#S3) |
| 5. 접합부 | 선택한 학습 경로의 접합부 가중치 0 / 양수 | 마지막 구간에서 디코딩하고 기존 RGB 혼합을 적용한 뒤, 접합 띠의 교사·학생 RGB 기울기를 맞춘다. 자연스러운 경계가 회전 렌더에서도 이어지는지 확인한다. |
| 6. 2스텝 | 4스텝에서 확인된 학습 대조를 같은 2스텝 내부에서 반복 | 2스텝의 도착점과 중간 방향을 직접 비교한다. 오차 양상에 따라 학생 rollout 시작 상태, PDD의 소구간 속도 헤드, PTD의 곡률 항을 후보로 둔다. [PDD 구조](https://arxiv.org/html/2607.26004#S3) · [PTD §3](https://arxiv.org/html/2610.11498#S3) |
| 7. 시간 재측정 | 품질 기준을 통과한 조건과 19스텝을 반복 | 같은 KCLOUD GPU에서 실행 순서를 교대해 파노라마, 3DGS 생성, 내보내기 시간을 측정한다. 실제 병목을 확인한 뒤 캐시나 crop 배치 최적화가 필요한지 결정한다. |

1차 Karras 규칙은 마지막 양수 sigma를 고정한다. 이를 2스텝으로 줄이면 첫 업데이트가 시작 sigma에서 마지막 양수 sigma까지 바로 이동한다. 2a에서 그 지점을 풀어 줘야 호출 수와 간격의 영향을 구분할 수 있다. 2b의 solver 결과가 채택되더라도, 방향 손실의 대조는 한 Euler 시간표를 공통 기반으로 쓰고 선택된 무학습 solver 결과를 함께 비교한다. [현재 Karras 시간표](stage.py#L20)

### 학습 프로토콜

각 sigma에서 교사의 업데이트 직전 latent와 그 지점의 합쳐진 clean 예측을 저장한다. 종료 sigma 0에서는 보호 복원 직후의 latent를 저장한다. 학생은 두 crop에서 같은 SDXL U-Net과 LoRA를 사용한다. 학생 조건의 정면 앵커는 SDXL Base로 생성한다. VAE와 텍스트 인코더는 고정하고 LoRA는 공유 파노라마 U-Net의 attention에 학습한다. 메모리 확인은 KCLOUD에서 구간 단위 배치 1과 gradient checkpointing으로 시작한다. 학습 출력과 교사 질의에는 제출 경로의 CFG와 crop 가중치를 적용한다.

1. 구간 \(\sigma_a\to\sigma_b\)에서는 교사 상태 \(z_a^T\)를 학생 시작점으로 사용한다. 이 지점에서 학생의 공유 예측으로 \(v_S=(z_a^T-\hat z_{0,S})/\sigma_a\)를 구한다. 학생을 \(\sigma_b\)까지 한 번 이동시키고 보호 영역을 복원한다. \(L_{\rm end}\)는 19스텝 교사의 같은 \(\sigma_b\) 상태와 편집 영역에서 계산한 MSE다.
2. \(\sigma_m\)은 교사 격자에서 구간 내부의 중간에 가장 가까운 양수 지점 하나다. 학생 경로를 \(\sigma_m\)까지 이동시키고 보호 영역을 복원해 \(z_m^S\)를 만든다. \(L_{\rm dir}\)는 그 sigma에서 학생 속도와 교사 속도의 편집 영역 MSE다. 4a는 \(z_m^T\)의 캐시, 4b는 \(z_m^S\)에서의 교사 질의를 쓴다. 중간 상태와 교사 타깃은 gradient를 끊는다. 내부 교사 격자점이 없는 구간은 두 조건 모두 도착점 손실로 학습한다.
3. 총 손실은 \(L_{\rm end}+\lambda_{\rm dir} L_{\rm dir}+\lambda_{\rm seam} L_{\rm seam}\)다. 편집 또는 접합부 유효 원소 수로 각 항을 정규화한다. 학습 중에는 같은 시작 상태, 선택된 스케줄과 optimizer 예산에서 손실 항을 하나씩 추가한다. 추론 시에는 학생의 이전 출력을 다음 시작 상태로 사용하며 각 구간마다 좌우 crop을 한 번씩 평가한다. 교사 추가 호출은 학습 비용으로 계측한다.

PDD에서 가져오는 첫 기술은 학생이 만든 중간 상태에서 교사를 다시 질의하는 것이다. PDD의 병렬 속도 출력이나 PTD의 곡률 헤드는 구간 형태가 한계로 드러날 경우에 검토한다. [PDD 학습](https://arxiv.org/html/2607.26004#S3) · [PTD의 학생 경로 질의](https://arxiv.org/html/2610.11498#S3.SS2)

### 평가, 승인 범위, 이후 결정

- **동일성 확인**은 앵커·가이드·보호 마스크·노이즈와 첫 crop 입력 해시, 시작·종료 sigma, 호출수, 보호 코어의 픽셀 일치로 한다. 19스텝 재실행은 기존 파노라마와 경로 기록을 대조한다.
- **품질**은 앵커 바깥 PSNR을 19스텝 파노라마에 대해 잰다. 기존 RGB 혼합 띠에서 참조와의 RGB 기울기 오차를 잰다. 같은 좌·우·전진·정면 복귀 카메라에서 RGB와 깊이를 비교하고 97프레임 평균·최저 커버리지를 함께 남긴다. 교사와 학생 렌더의 RGB·깊이 오차는 공통 유효 영역에서 계산한다. 판정 근거가 되는 확대 화면과 비교 투어를 수치와 함께 보존한다.
- **속도**는 실제 U-Net 호출, 파노라마 GPU 시간, 3DGS 생성, 렌더·내보내기를 포함한 벽시계 시간, 최대 VRAM을 남긴다. KCLOUD의 같은 GPU에서 조건별 실행 횟수와 실행 순서를 기록한다. 1차의 시간은 조건당 한 번의 탐색 측정이다.
- **결과를 본 뒤 정할 것**은 2·4스텝의 구체적인 sigma 목록, solver 채택, 성능 기준, LoRA 학습 예산과 손실 가중치다. 1차의 세 장면은 탐색 비교에 쓴다. 튜닝에 쓰지 않을 팀 작성 프롬프트와 시드는 설정을 고르기 전에 따로 확정한다. 수용할 품질 범위는 탐색 결과의 회전 화면을 보고 확정한 뒤 홀드아웃에 적용한다.
- **과제 규정**에 맞춰 허용 SDXL Base와 팀 작성 입력으로 실행한다. 자체 latent 증류는 같은 허용 모델에서 팀 입력으로 계산하는 후속 계획이다. 공식 FAQ는 직접 구현한 가속과 팀 학습 LoRA를 허용하며, 자체 생성 latent를 증류 타깃으로 쓰는 경우는 과제 반영 전에 해석을 확인한다. [CreativeGen 규정과 FAQ](https://generative-models.kaist.ac.kr/creativegen/#important-notes)

**승인된 1차 범위는 15조건이다.** 해당 결과와 확대 화면을 본 뒤 시간표·solver 대조 범위와 학습 계획을 확정한다.

## 1차 고정 Karras 스텝 비교 결과

2026-12-02에 KCLOUD의 GRID A100D-20C에서 3장면 × 5스텝을 실행했다. 재실행한 19스텝의 앵커 PNG, 파노라마 PNG, 보호 마스크와 `world.npz`가 세 장면 모두 기존 DA2 참조와 바이트 단위로 일치했다. 각 장면에서 모든 조건의 가이드, 보호 마스크, 시작 노이즈와 첫 두 crop의 U-Net 입력 해시, 카메라 경로가 일치했다. 보호 코어는 원본 RGB와 동일했다. 고정된 DA2 깊이와 제출 리프팅으로 97프레임을 렌더했다. [실행 코드](run.py) · [동일성·지표 검증](compare_steps.py) · [2·4·19 파노라마 개요](results/step-sweep/panorama-overview.jpg)

| 공유 스텝 | 파노라마 / 전체 U-Net 순전파 | 새 영역 PSNR ↑ | 접합 띠 RGB 기울기 오차 ↓ | 정면 복귀 깊이 AbsRel ↓ | 파노라마 CUDA 경과시간 | 전체 벽시계 시간 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 / 37 | 18.48 dB | 4.35 | 25.64% | 1.24초 | 40.59초 |
| 4 | 8 / 41 | 21.64 dB | 3.59 | 18.06% | 1.67초 | 41.29초 |
| 8 | 16 / 49 | 27.18 dB | 2.77 | 5.31% | 2.40초 | 41.64초 |
| 12 | 24 / 57 | 31.12 dB | 2.05 | 3.54% | 3.18초 | 41.65초 |
| 19 | 38 / 71 | 기준 | 0.00 | 0.00% | 4.58초 | 43.69초 |

표는 장면별 지표의 산술평균이다. 새 영역 PSNR은 원래 정면 앵커 바깥의 파노라마 RGB를 같은 장면의 19스텝과 비교한다. 접합 띠에서는 원래 RGB 혼합이 진행되는 픽셀에 닿는 가로·세로 RGB 차분의 절대 오차를 8비트 단위로 잰다. 정면 복귀의 깊이 AbsRel은 두 렌더에서 공통으로 지지되는 안정적인 픽셀의 19스텝 대비 상대 깊이 오차다. 각 조건의 렌더·깊이 계산에 사용된 공통 유효 픽셀 비율은 측정 JSON에 있다.

| 장면 | 2스텝 새 영역 PSNR | 4스텝 | 8스텝 | 12스텝 | 결과와 수치 |
| --- | ---: | ---: | ---: | ---: | --- |
| Indigo Lane | 16.65 dB | 19.36 dB | 23.70 dB | 26.71 dB | [파노라마](results/step-sweep/anime-indigo-lane/panoramas.jpg) · [같은 카메라](results/step-sweep/anime-indigo-lane/matched-views.jpg) · [확대](results/step-sweep/anime-indigo-lane/blend-and-turn-details.jpg) · [투어](results/step-sweep/anime-indigo-lane/matched-tour.mp4) · [JSON](results/step-sweep/anime-indigo-lane/measurements.json) |
| Tea Terraces | 19.48 dB | 22.93 dB | 27.31 dB | 30.98 dB | [파노라마](results/step-sweep/ghibli-tea-valley/panoramas.jpg) · [같은 카메라](results/step-sweep/ghibli-tea-valley/matched-views.jpg) · [확대](results/step-sweep/ghibli-tea-valley/blend-and-turn-details.jpg) · [투어](results/step-sweep/ghibli-tea-valley/matched-tour.mp4) · [JSON](results/step-sweep/ghibli-tea-valley/measurements.json) |
| Alpine Pasture | 19.32 dB | 22.63 dB | 30.53 dB | 35.66 dB | [파노라마](results/step-sweep/meadow/panoramas.jpg) · [같은 카메라](results/step-sweep/meadow/matched-views.jpg) · [확대](results/step-sweep/meadow/blend-and-turn-details.jpg) · [투어](results/step-sweep/meadow/matched-tour.mp4) · [JSON](results/step-sweep/meadow/measurements.json) |

- **2·4스텝은 3DGS를 만들기 전부터 새 영역의 세부 묘사가 부족했다.** Indigo Lane의 흰 벽과 바닥이 2스텝에서 줄무늬처럼 번지고, 4스텝에서 지붕 윤곽은 돌아와도 꽃과 벽의 질감은 흐리다. Tea Terraces의 왼쪽 집과 오른쪽 차밭은 4스텝에서도 뭉개진다. Alpine Pasture의 4스텝 오른쪽 회전에서는 오두막 옆 풀밭의 색이 접합부에서 바뀐다. 세 장면 모두 저스텝 중 12스텝의 새 영역 PSNR이 가장 높았다.
- **커버리지만 보면 저스텝의 품질 저하를 놓친다.** Tea Terraces의 2스텝 최저 커버리지는 100.000%였고 새 영역 PSNR은 19.48 dB였다. Alpine Pasture의 4스텝 최저 커버리지는 99.995%였고 정면 복귀 깊이 AbsRel은 26.05%였다. [Tea Terraces 지표](results/step-sweep/ghibli-tea-valley/measurements.json) · [Alpine Pasture 확대](results/step-sweep/meadow/blend-and-turn-details.jpg)
- **2·4스텝의 파노라마 시간이 약 73%·64% 줄었고, 전체 시간은 약 7.1%·5.5% 줄었다.** 시간은 조건별 한 번의 실행에서 측정했다. 전체 시간에는 정면 앵커, 모델 로딩, 깊이·리프팅, 투어와 PLY 내보내기가 들어간다. 실측 최대 GPU 메모리는 모든 스텝에서 약 16.21 GiB였다.

2스텝의 실제 sigma는 `5.6958 → 0.0413 → 0`이었고 4스텝은 `5.6958 → 1.5663 → 0.3212 → 0.0413 → 0`이었다. 이번 측정은 시작과 마지막 양수 sigma를 유지한 Karras 배치의 결과다. 같은 2·4스텝 호출 수에서 양수 sigma의 위치를 바꾸는 대조를 설계할 근거로 사용한다. [실제 노이즈 시간표](results/step-sweep/anime-indigo-lane/measurements.json)

### KCLOUD 재현

`submission/final`의 `b3ee82c0f94499b1a2557aeabd71c466f5e2c323` 소스와 [기존 검증 모델·환경](README.md#kcloud-재현)을 사용한다. `runs`와 `evidence`에 새 경로를 지정한다. `depth`는 DA2 Metric Outdoor Small의 로컬 폴더다. 아래 호출 순서로 초기 19스텝을 먼저 확인한 뒤 세 장면의 저스텝을 실행했다.

```bash
export PYTHONPATH="$study:$submission:$submission/src:${PYTHONPATH:-}"
run_steps() {
    python "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
        --depth-backend da2 --cuda-bootstrap "$bootstrap" --output "$runs" "$@"
}
run_steps --scene anime-indigo-lane --scene ghibli-tea-valley --scene meadow --steps 19
run_steps --scene anime-indigo-lane --steps 2 --steps 4 --steps 8 --steps 12
run_steps --scene ghibli-tea-valley --steps 12 --steps 8 --steps 4 --steps 2
run_steps --scene meadow --steps 4 --steps 12 --steps 2 --steps 8
python "$bootstrap" "$study/compare_steps.py" --source "$submission" --runs "$runs" \
    --output "$evidence" --revision b3ee82c0f94499b1a2557aeabd71c466f5e2c323 \
    --scene anime-indigo-lane --scene ghibli-tea-valley --scene meadow
```

서버의 `/root/creativegen-fast-gen.keAeG6/da2-step-ablation.OANfgp`에 `runs`, `replay`, `evidence`를 보존했다. `replay`에는 기존 출력에 `cmp`를 통과한 19스텝 산출물의 SHA-256이 있다.

## 2차 동일 호출 수 노이즈 배치와 solver 비교

정면 복귀 카메라의 19스텝 대비 깊이 AbsRel을 기준으로 **장면별 5% 이하**를 동일 예산의 미학습 기준을 넘기 위한 성능 기준으로, **1% 미만**을 목표로 정했다. DA2와 19스텝 참조를 사용하고, 1차의 12스텝을 가장 강한 무학습 단축 대조군으로 재사용했다. 같은 앵커, 시작 노이즈, 보호 마스크, 카메라 경로와 리프팅으로 비교했다. [1차 실행 결과](#1차-고정-karras-스텝-비교-결과)

### 노이즈 배치 선택과 solver 동일성

Indigo Lane과 Tea Terraces에서 2스텝 노이즈 배치 9개와 4스텝 배치 7개를 각각 평가했다. 2스텝은 양수 sigma 한 점을 바꾸고, 4스텝은 기존 위치에서 한 점씩 움직였다. 시작 sigma와 최종 0을 공유했다. 후보마다 실제 파노라마를 생성해 DA2로 리프팅하고 정면 복귀 카메라를 렌더했다. 앵커와 모델 로딩을 공유하는 탐색의 2·4스텝 Karras 통제 조건은 기존 파노라마와 Gaussian 배열을 정확히 재현했다. 두 장면 중 큰 깊이 오차가 가장 작은 후보를 골랐고, 동률은 평균 새 영역 PSNR로 판정했다. Alpine Pasture는 시간표 선택에서 홀드아웃했다. [32조건 탐색 기록](results/schedule-ablation/probe/selection.json) · [탐색 코드](probe_schedules.py)

| 조건 | 19스텝 격자 인덱스 | 양수 sigma 및 종점 |
| --- | --- | --- |
| 2스텝 선택 Euler | 0, 2 | 5.6958 → 3.8011 → 0 |
| 4스텝 선택 Euler 및 DPM-Solver++ | 0, 6, 12, 17 | 5.6958 → 1.5663 → 0.3212 → 0.0608 → 0 |

세 장면에서 선택 Euler 2·4스텝과 동일 격자의 DPM-Solver++ 4스텝을 각각 전체 경로로 실행했다. 개발 장면의 선택 Euler는 탐색 파노라마를 바이트 단위로 다시 만들었다. 4스텝 두 solver의 실제 sigma와 fractional timestep, 첫 두 crop의 U-Net 입력 해시, 보호 코어 RGB가 일치했다. DPM-Solver++ 내부 계산에 필요한 VP 좌표로 latent를 변환하고 업데이트 뒤 원래 좌표로 되돌렸다. 실제 차수는 Euler 1·1·1·1, DPM-Solver++(2M) 1·2·2·1이었다. 양쪽 모두 파노라마 U-Net을 8회 호출했다. [solver 어댑터](stage.py) · [Diffusers 0.36.0 구현](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_dpmsolver_multistep.py)

### 전체 파이프라인 결과

| 조건 | Indigo Lane 복귀 깊이 | Tea Terraces | Alpine Pasture | 평균 깊이 오차 ↓ | 평균 새 영역 PSNR ↑ | 파노라마 / 전체 시간 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 Karras | 35.02% | 13.59% | 28.30% | 25.64% | 18.48 dB | 1.24 / 40.59초 |
| 2 선택 Euler | 29.78% | 12.79% | 32.50% | 25.02% | 21.50 dB | 1.16 / 39.57초 |
| 4 Karras | 19.69% | 8.44% | 26.05% | 18.06% | 21.64 dB | 1.67 / 41.29초 |
| 4 선택 Euler | 19.25% | 8.39% | 26.23% | 17.96% | 21.69 dB | 1.61 / 39.64초 |
| 4 같은 격자 DPM-Solver++ | 17.62% | 8.58% | 23.66% | 16.62% | 22.31 dB | 1.57 / 40.76초 |
| 12 Karras | **3.87%** | **3.06%** | **3.70%** | **3.54%** | **31.12 dB** | 3.18 / 41.65초 |
| 19 참조 | 0.00% | 0.00% | 0.00% | 0.00% | 기준 | 4.58 / 43.69초 |

시간은 KCLOUD GRID A100D-20C에서 조건별 한 번 측정한 결과의 장면 평균이다. 1차의 Karras 대조 시간을 참조로 사용했다. 전체 시간에는 정면 앵커, 모델 초기화, 깊이·리프팅과 영상·PLY 내보내기가 포함된다. [집계 JSON](results/schedule-ablation/summary.json)

- 2스텝 sigma 배치를 바꾸자 새 영역 PSNR이 평균 3.02 dB 높아졌다. 선택에서 제외했던 Alpine Pasture에서는 깊이 오차가 28.30%에서 32.50%로 증가했다. 3.5초 전진 프레임의 커버리지는 95.37%에서 82.65%로 떨어졌고 이미지 상하와 오두막 오른쪽에 빈 점이 드러났다.
- 동일한 4스텝 격자에서 DPM-Solver++는 평균 복귀 깊이 오차를 1.34%p 줄였고 접합부 RGB 기울기 오차를 3.59에서 3.38로 낮췄다. Tea Terraces에서는 복귀 깊이 오차가 8.39%에서 8.58%로 증가했다. Alpine Pasture의 경로 최저 커버리지는 99.995%에서 97.797%로 줄었으며, DPM-Solver++의 최저는 전진 시점이었다.
- 세 장면에서 5% 성능 기준을 통과한 단축 조건은 12스텝이다. 비교한 단축 조건 중 1% 미만 목표에 도달한 조건은 없었다. 선택 2·4스텝은 지붕, 풀밭과 벽의 접합부에서 질감 손실이 남았다. [실제 3DGS 카메라 비교](results/schedule-ablation/camera-overview.jpg) · [3DGS 전 파노라마](results/schedule-ablation/panorama-overview.jpg)

| 씬 | 같은 카메라 렌더 | 생성 직후 접합부 | 투어 | 수치와 시간표 |
| --- | --- | --- | --- | --- |
| Indigo Lane | [화면](results/schedule-ablation/anime-indigo-lane/matched-views.jpg) | [확대](results/schedule-ablation/anime-indigo-lane/blend-details.jpg) | [영상](results/schedule-ablation/anime-indigo-lane/matched-tour.mp4) | [JSON](results/schedule-ablation/anime-indigo-lane/measurements.json) |
| Tea Terraces | [화면](results/schedule-ablation/ghibli-tea-valley/matched-views.jpg) | [확대](results/schedule-ablation/ghibli-tea-valley/blend-details.jpg) | [영상](results/schedule-ablation/ghibli-tea-valley/matched-tour.mp4) | [JSON](results/schedule-ablation/ghibli-tea-valley/measurements.json) |
| Alpine Pasture | [화면](results/schedule-ablation/meadow/matched-views.jpg) | [확대](results/schedule-ablation/meadow/blend-details.jpg) | [영상](results/schedule-ablation/meadow/matched-tour.mp4) | [JSON](results/schedule-ablation/meadow/measurements.json) |

파노라마 비교판은 실제 확장 생성 사이즈인 1,792 × 768의 중간 이미지를 축소해서 보여 준다. `Left`·`Right`·`Forward`·`Return`은 이 이미지를 DA2 깊이와 함께 3DGS로 올린 후 각 카메라에서 렌더한 960 × 540 화면이다. `camera-overview.jpg`는 Indigo Lane의 `right.jpg`와 Alpine Pasture의 `forward.jpg`를 모은 것이다. 투어의 왼쪽 열부터 선택 2 Euler, 선택 4 Euler, 같은 격자 4 DPM-Solver++, 12, 19 순으로 배치했다.

### KCLOUD 재현

동일한 [검증 환경](README.md#kcloud-재현)에서 `references`는 1차 `runs` 경로를 가리킨다. `probes`, `full`, `evidence`에는 새 경로를 지정한다. 아래 위치는 탐색에서 고른 값이다.

```bash
export PYTHONPATH="$study:$submission:$submission/src:${PYTHONPATH:-}"
python "$bootstrap" "$study/probe_schedules.py" --source "$submission" --sdxl "$sdxl" \
    --depth "$depth" --references "$references" --output "$probes"
run_case() {
    local scene="$1" group="$2" solver="$3" steps="$4"
    shift 4
    python "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
        --depth-backend da2 --cuda-bootstrap "$bootstrap" --scene "$scene" --output "$full/$group" \
        --steps "$steps" --solver "$solver" --teacher-indices "$@"
}
for scene in anime-indigo-lane ghibli-tea-valley meadow; do
    run_case "$scene" euler2 euler 2 0 2
    if [[ "$scene" == ghibli-tea-valley ]]; then
        run_case "$scene" dpm4 dpmpp-2m 4 0 6 12 17
        run_case "$scene" euler4 euler 4 0 6 12 17
    else
        run_case "$scene" euler4 euler 4 0 6 12 17
        run_case "$scene" dpm4 dpmpp-2m 4 0 6 12 17
    fi
done
python "$bootstrap" "$study/compare_schedules.py" --source "$submission" \
    --references "$references" --full "$full" --selection "$probes/selection.json" \
    --output "$evidence" --revision b3ee82c0f94499b1a2557aeabd71c466f5e2c323
```

원본은 서버의 `/root/creativegen-fast-gen.keAeG6/da2-schedule-ablation.Y76E0j`에 보존했다.

## 3차 도착점과 PF-ODE 일관성 증류 비교 설계

**같은 4스텝 Euler 추론 예산에서, 교사가 다음 시간으로 이동한 상태를 맞추는 LoRA와 같은 PF-ODE 궤적의 두 상태가 같은 최종 latent를 예측하도록 학습한 LoRA 중 어느 쪽이 19스텝 장면을 더 잘 재현하는가?** [2차 시간표와 solver 결과](#2차-동일-호출-수-노이즈-배치와-solver-비교)

### CreativeGen 규정과 입력 확인

- 공개 규정은 `stabilityai/stable-diffusion-xl-base-1.0`, 팀이 직접 학습한 LoRA와 자체 가속을 허용한다. DA2는 비생성 깊이 추정기로 사용한다. 공개 LCM-LoRA 가중치는 금지 항목이다. LCM 논문의 식을 참고해 팀의 공유 파노라마 코드에 구현한다. 팀이 작성한 프롬프트·시드를 최종 추론에 사용하고, 모델과 입력 출처를 기록한다. [CreativeGen 모델 규정](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models) · [가속 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq) · [수업 코드 정책](https://generative-models.kaist.ac.kr/#ai-coding-assistant-tool-policy)
- 실제로 확보된 제출용 입력은 Indigo Lane, Tea Terraces, Alpine Pasture의 앵커·확장 프롬프트와 앵커 시드 `483112`, 확장 시드 `483123`이다. 세 장면과 이 시드 쌍은 최종 평가에 사용한다. 현재 실험 기록에 훈련용 공유 latent 캐시는 없다. 이전 RE10K·DL3DV 포즈 검사 자료, Replica 학습 데이터와 기존 LoRA는 이번 입력·가중치 목록에서 제외한다. [제출 입력과 시드](../../inputs/unified-scene.json)
- 원본 작업 폴더의 `worldgen/docs/experiment-04`에서 장면 원문이 남아 있는 텍스트 계획 여섯 계열을 확인했다. **학습 후보**는 놀이공원·아를 광장·옥스퍼드 중정·프로방스 들판, **개발 후보**는 파리 거리·타임스퀘어다. 이 초안에서 팀이 확정한 장면·스타일 텍스트만 가져와 새 앵커와 확장 프롬프트를 작성한다. 기본 사진풍과 팀 작성 일러스트 변형을 넣어 학습 32개의 앵커·확장 시드 쌍(4계열 × 2스타일 × 4쌍), 개발 8쌍(2계열 × 2스타일 × 2쌍)으로 시작한다. 장면 계열별 분할과 실제 시드 목록을 학습 전에 기록한다.
- 지도 신호는 팀 작성 입력에 동일한 허용 SDXL Base를 실행하는 과정에서 계산한다. 두 LoRA가 같은 19스텝 계산을 재사용하도록 학습 중간 상태를 저장한다. 공개 규정은 기존 데이터의 사용을 명시하고, 동일 허용 모델의 내부 latent를 자체 증류 타깃으로 쓰는 경우를 따로 명시하지 않는다. 학습 결과를 과제에 반영하기 전에 이 해석을 수업 측에 확인할 항목으로 둔다. **확인 문구**는 “팀 프롬프트와 시드로 허용 SDXL Base를 실행하면서 계산한 19스텝 중간 latent를 동일 SDXL의 팀 학습 LoRA 감독에 사용할 수 있나요?”다. [데이터·입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

### 공통 파이프라인과 비교 조건

팀 입력 → SDXL Base 정면 앵커 → 현재 공유 가이드·보호 마스크 → 좌우 crop을 합친 4스텝 Euler → DA2 → 제출 리프팅과 97프레임 카메라 경로. 앵커, 시드, 시작 노이즈, CFG 5.45, crop 위치·가중치, 보호 복원과 최종 RGB 혼합을 동일하게 사용한다. 2차에서 측정한 4스텝 노이즈 격자 `[0, 6, 12, 17]`의 실제 sigma는 `5.6958 → 1.5663 → 0.3212 → 0.0608 → 0`이다. 앵커는 SDXL Base에서 33회, 파노라마는 좌우 crop 합계 U-Net 8회로 총 41회다. [제출 샘플러](../../synchronized_scene.py#L86) · [실제 시간표와 무학습 결과](results/schedule-ablation/summary.json)

| 조건 | 학습 프로토콜 | 추론 프로토콜 |
| --- | --- | --- |
| 4스텝 무학습 | SDXL Base 그대로 | 위의 동일 4스텝 Euler |
| 4스텝 도착점 LoRA | 편집 영역에서 학생의 한 번 Euler 업데이트 결과를 19스텝 교사의 같은 sigma 상태에 맞춘다. | 위의 동일 4스텝 Euler와 팀 학습 어댑터 |
| 4스텝 PF-ODE 일관성 LoRA | 두 교사 상태에서 학생과 EMA 학생이 같은 끝점을 예측하도록 LCM의 consistency distillation loss로 학습한다. | 위의 동일 4스텝 Euler와 팀 학습 어댑터 |

19스텝 Euler는 지도와 평가 참조다. 12스텝 Euler Karras는 무학습 단축 대조군이다. 두 학습 조건의 LoRA는 파노라마 U-Net의 attention `to_q`, `to_k`, `to_v`, `to_out.0`에만 적용한다. 좌우에서 같은 어댑터를 사용하고, SDXL Base·텍스트 인코더·VAE와 DA2를 고정한다. 도착점과 일관성의 차이를 확인할 때 초기 어댑터, 학습 예제와 구간 순서, 옵티마이저 업데이트 수, 추론 호출수를 맞춘다.

### 두 손실의 타깃

교사는 각 예제에서 지금의 19스텝 공유 파노라마를 실행한다. 보호 복원 직후의 실제 상태에서 `[0, 6, 12, 17, 19]`에 해당하는 다섯 latent를 기록한다. 마지막 인덱스 `19`는 종료 sigma `0`의 저장 상태다. 네 구간의 교사 Euler 업데이트 수는 각각 6·6·5·2회다. 두 학습 조건은 같은 시작·끝 상태, sigma/timestep, 텍스트 임베딩, 가이드 latent와 편집 마스크를 읽는다. 네 구간을 같은 비율로 샘플링하며, 손실은 가중치로 합쳐진 파노라마에서 편집할 latent 위치에 계산한다.

**도착점 loss.** 교사의 구간 시작 상태 \(z_a^T\)에서 학생의 좌우 CFG 예측을 합쳐 \(\hat z_{0,\theta}\)를 얻는다. Euler로 한 번 이동하고 기존 보호 복원을 적용한 상태를 \(z_b^S\)로 두고, 같은 종료 sigma의 교사 상태와 \(\operatorname{MSE}_{M}(z_b^S,z_b^T)\)를 잰다. 각 구간은 교사가 여러 번 이동한 거리를 한 번의 학생 업데이트로 맞춘다.

**PF-ODE consistency loss.** LCM-LoRA 알고리즘 1의 teacher ODE state pair, boundary-conditioned consistency function, stop-gradient와 EMA 타깃을 적용한다. Euler 좌표의 입력 \(z_\sigma\)를 VP 좌표 \(x_t=z_\sigma/\sqrt{1+\sigma^2}\)로 놓고, \(F_\theta(z_\sigma,t)=c_{\rm skip}(t)x_t+c_{\rm out}(t)\hat z_{0,\theta}\)를 쓴다. 경계 계수는 공개 구현의 식에 따라 \(t\)를 10배 스케일하고 \(\sigma_{\rm data}=0.5\)로 둔다. SDXL에 전달하는 원래 fractional timestep은 유지한다. 두 상태의 손실은 \(\operatorname{MSE}_{M}(F_\theta(z_a^T,t_a),\operatorname{sg}[F_{\bar\theta}(z_b^T,t_b)])\)다. EMA는 LoRA 가중치에 적용한다. \(\sigma_b=0\)이면 타깃은 저장된 \(z_b^T\)다. [LCM-LoRA 알고리즘 1](https://arxiv.org/html/2311.05556v1#S3.SS1) · [LCM의 스킵 구간](https://arxiv.org/html/2310.04378#S4.SS3) · [경계 계수](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_lcm.py#L468)

이 대조의 LCM 차용 범위는 **PF-ODE 학습 목적식**이다. 동일 추론 경로에서는 두 어댑터가 예측한 noise를 현재 공유 Euler에 그대로 넘긴다. 원 논문의 추론 알고리즘에는 매 단계 새 노이즈를 주입하는 샘플링이 있으므로, 이 실험의 결과명은 **PF-ODE 일관성 LoRA + Euler**로 기록한다. [LCM 다단계 샘플링](https://arxiv.org/html/2310.04378#A2)

### KCLOUD 실행과 성능 판정

1. 입력 목록과 규정 해석을 확인한 뒤 KCLOUD에서 19스텝 상태 캐시를 만든다. 기존 평가 장면의 19스텝과 무학습 4스텝 파노라마를 해시로 재현한다. LoRA는 한 행렬을 0으로 둬 초기 가중치 변화가 0이 되게 하고, 초기 어댑터에서 같은 4스텝 파노라마가 나오는지 확인한다. 두 손실에서 각각 한 번의 optimizer update로 유한 loss·gradient와 최대 VRAM을 확인한다.
2. 파일럿 기본값은 두 어댑터 모두 rank와 alpha 4, dropout 0, learning rate `1e-4`, AdamW, microbatch 1과 4회 누적, 500 optimizer update다. consistency의 EMA 계수는 `0.99`로 시작한다. 학습 프로세스는 U-Net과 LoRA만 GPU에 두고 gradient checkpointing을 사용한다. 두 crop의 activation 동시 보관이 예산을 넘으면 합친 출력에 대한 gradient를 계산한 뒤 crop별로 재계산해 역전파한다. 양쪽 조건의 학습 호출수·시간과 메모리를 기록한다. 기존 512 × 384 rank-8 실험에서도 피크가 18.06 GiB였으므로, 현재 해상도의 학습 여부는 실제 20 GB KCLOUD 점검에서 확인한다.
3. 같은 시점과 시드로 최종 평가 세 장면의 새 영역 PSNR, 접합부 RGB 기울기 오차, 좌·우·전진·정면 복귀 RGB와 상대 깊이, 97프레임 경로 최저 커버리지를 계산한다. 시간은 파노라마와 전체 경과를 함께 잰다. 각 조건의 파노라마와 실제 회전 렌더, 비교 투어, 입력·가중치·설정 해시를 남긴다. 체크포인트 점검과 판정에 사용한 개발 입력은 최종 세 장면과 겹치지 않게 한다.

**5%는 동일 예산의 무학습 4스텝을 넘기 위한 성능 기준**이다. 각 평가 장면의 19스텝 대비 정면 복귀 깊이 AbsRel이 5% 이하인지를 확인하고 **1% 미만**을 목표로 둔다. 2차 무학습 4스텝 Euler의 평균은 17.96%, 12스텝의 평균은 3.54%이고 장면별 최악은 3.87%였다. 12스텝과의 주장은 같은 장면의 오차·커버리지·회전 화면과 전체 시간을 직접 비교해 판정한다. [기존 수치](results/schedule-ablation/summary.json)

### 승인 후 확정한 입력과 서버 점검

[입력 목록](distillation_inputs.json)에 학습 32개와 개발 8개의 프롬프트, 시드, 텍스트 원문 출처를 기록했다. 장면 계열과 시드를 기준으로 분할하고, 예제마다 두 LoRA가 같은 캐시를 읽는다. 세 평가 장면은 LoRA 학습과 개발에서 제외했다. 그중 Indigo Lane과 Tea Terraces는 2차 시간표 선택에 사용했고 Alpine Pasture는 시간표를 고른 뒤 검증했다. 이 구분을 시간표와 LoRA의 일반화 해석에 적용한다.

19스텝 교사를 KCLOUD에서 세 장면에 재실행해 앵커, 파노라마, 보호 마스크와 `world.npz`를 기존 데이터와 바이트 단위로 대조했다. 학습 캐시는 실제 제출 샘플러의 호출을 계측해 만들었다. 최종 평가의 19스텝 파일은 점수의 참조로 사용한다. 추론 경로의 입력은 [제출의 텍스트·시드](../../inputs/unified-scene.json), DA2, 현재 파이프라인이 생성한 가이드와 마스크다. 자체 교사 latent를 과제에 반영하기 전에는 수업 측의 답변을 확인할 항목으로 남겨 둔다. [CreativeGen 데이터·입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

19스텝 전체 경과는 Indigo Lane 43.70초, Tea Terraces 43.68초, Alpine Pasture 43.03초였다. 캐시에 기록한 순수 생성 시간의 합은 304.69초였고, 각 캐시 프로세스의 로딩·인코딩·저장을 포함한 경과 합은 348.07초였다. 최대 VRAM은 16.21 GiB였다. [재현 해시와 시간·메모리 원본](results/distillation/preflight/preflight.json) · [40개 캐시별 기록](results/distillation/preflight/teacher-cache.json)

| 1회 업데이트 실측 | 도착점 LoRA | PF-ODE 일관성 LoRA |
| --- | ---: | ---: |
| crop별 재계산 | 9.70초 / 8.32 GiB | 10.30초 / 8.34 GiB |
| 두 crop의 공동 역전파와 gradient checkpointing | 7.68초 / 9.11 GiB | 9.34초 / 9.13 GiB |
| 공동 역전파의 loss | 0.015623 | 0.052952 |
| 공동 역전파의 업데이트 전 gradient L2 | 0.135340 | 0.307260 |

전체 학습은 두 crop의 공동 역전파와 gradient checkpointing을 사용한다. 같은 예제의 손실은 crop별 재계산과 소수점 여섯 자리까지 일치했고, gradient L2의 차이는 두 조건에서 각각 0.1% 미만이었다. 공동 역전파에서 gradient checkpointing을 끄면 두 손실 모두 VRAM 예산에서 OOM이 발생했다. VRAM은 프로세스의 CUDA 컨텍스트를 포함한 장치 사용량의 표본 최대값이다. [두 경로와 OOM 로그 요약](results/distillation/preflight/preflight.json)

### 3차 실측 결과

무학습 4·12스텝의 앵커, 파노라마, 보호 마스크와 `world.npz`가 세 장면에서 기존 파일과 일치했다. 한 행렬을 0으로 둔 초기 LoRA를 넣은 Indigo Lane도 무학습 4스텝과 일치했다. 세 4스텝 조건에서 실제 sigma와 timestep, 첫 두 U-Net 입력, 카메라 및 DA2 체크포인트를 대조했다. 세 조건 모두 파노라마 U-Net 8회와 앵커 33회를 호출했다. [4·12스텝 및 초기 LoRA 해시](results/distillation/replay) · [3차 종합 기록](results/distillation/stage-3/summary.json)

| 조건 | 편집 영역 PSNR 평균 | 접합부 RGB 기울기 오차 평균 | 복귀 깊이 AbsRel 평균 / 최악 | 경로 최저 커버리지 | 파노라마 / 전체 생성 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19스텝 참조 | ∞ | 0 | 0% / 0% | 99.13% | 4.57 / 43.47초 |
| 12스텝 무학습 | 30.95 dB | 2.05 | 3.54% / 3.87% | 99.37% | 3.18 / 41.65초 |
| 4스텝 무학습 | 21.65 dB | 3.59 | 17.96% / 26.23% | 99.60% | 1.62 / 41.74초 |
| 4스텝 도착점 LoRA | 24.28 dB | 2.91 | 7.75% / 14.62% | 99.57% | 2.13 / 39.49초 |
| 4스텝 PF-ODE 일관성 LoRA | 22.34 dB | 3.26 | 7.90% / 10.76% | 98.98% | 1.99 / 40.22초 |

PSNR은 파노라마의 편집 마스크에서, 기울기 오차는 접합 띠의 8비트 RGB에서 각각 19스텝과 대조했다. 복귀 AbsRel은 마지막 정면 카메라에서 양쪽의 유효한 깊이가 공통으로 잡힌 픽셀을 사용한다. 경로 최저 커버리지는 세 장면의 97프레임씩에서 관찰한 전체 최솟값이다. 이 결과는 장면별 고정 시드 한 쌍의 재현 충실도다. [지표 구현](compare_distillation.py)

| 조건 | Indigo Lane 복귀 오차 | Tea Terraces 복귀 오차 | Alpine Pasture 복귀 오차 |
| --- | ---: | ---: | ---: |
| 12스텝 무학습 | 3.87% | 3.06% | 3.70% |
| 4스텝 무학습 | 19.25% | 8.39% | 26.23% |
| 4스텝 도착점 LoRA | 14.62% | 3.14% | 5.48% |
| 4스텝 PF-ODE 일관성 LoRA | 6.39% | 6.56% | 10.76% |

같은 4스텝에서 도착점 지도는 무학습보다 평균 PSNR이 2.63 dB 높고 평균 복귀 깊이 오차가 10.21%p 낮았다. PF-ODE 지도는 Indigo Lane의 4스텝 중 복귀 오차가 가장 낮았고, Tea Terraces 왼쪽 건물의 외곽을 더 또렷하게 생성했다. Alpine Pasture의 전경에는 교사보다 도드라지는 풀 질감이 생겨 평균 참조 PSNR과 복귀 깊이에서 도착점 결과에 못 미쳤다. 도착점의 전체 생성 시간은 19스텝 재실행 대비 평균 9.15% 줄었으며, **세 장면에서 5% 성능 기준을 모두 충족한 단축 조건은 12스텝**이었다. [실제 투어와 지표](results/distillation/stage-3)

| 장면 | 실제 좌·우·전진·복귀 렌더 | 파노라마 접합 확대 | 97프레임 투어 | 측정 원본 |
| --- | --- | --- | --- | --- |
| Indigo Lane | [회전 렌더](results/distillation/stage-3/anime-indigo-lane/matched-views.jpg) | [경계 확대](results/distillation/stage-3/anime-indigo-lane/blend-details.jpg) | [영상](results/distillation/stage-3/anime-indigo-lane/matched-tour.mp4) | [JSON](results/distillation/stage-3/anime-indigo-lane/measurements.json) |
| Tea Terraces | [회전 렌더](results/distillation/stage-3/ghibli-tea-valley/matched-views.jpg) | [경계 확대](results/distillation/stage-3/ghibli-tea-valley/blend-details.jpg) | [영상](results/distillation/stage-3/ghibli-tea-valley/matched-tour.mp4) | [JSON](results/distillation/stage-3/ghibli-tea-valley/measurements.json) |
| Alpine Pasture | [회전 렌더](results/distillation/stage-3/meadow/matched-views.jpg) | [경계 확대](results/distillation/stage-3/meadow/blend-details.jpg) | [영상](results/distillation/stage-3/meadow/matched-tour.mp4) | [JSON](results/distillation/stage-3/meadow/measurements.json) |

도착점 500업데이트는 60분 11초와 9.14 GiB, PF-ODE 일관성 500업데이트는 64분 8초와 9.16 GiB였다. 첫 모델 로딩, 학습과 개발 손실 확인, 체크포인트 저장을 포함했다. [도착점 학습 원본](results/distillation/endpoint-training.json) · [PF-ODE 학습 원본](results/distillation/consistency-training.json)

## 4차 같은 중간 sigma에서 교사 질의 위치 비교

**4스텝 Euler의 각 구간에서 학생이 실제로 지나갈 중간 상태에 교사를 질의하면, 같은 중간 sigma의 캐시된 교사 방향을 쓸 때보다 새 영역과 최종 회전 장면을 더 충실히 생성하는가?**

도착점 LoRA의 400번째 업데이트에서 LoRA·AdamW·loss scaler를 함께 저장한다. 이 체크포인트에서 세 팔 모두 같은 샘플과 순서로 업데이트 401–500을 수행한다. 기존 도착점 500번째 결과를 공통 기준으로 쓰고, 두 분기는 같은 도착점 손실에 방향 항만 추가한다. 이렇게 하면 데이터 순서, 앞 400업데이트, 추가 100업데이트와 추론의 차이를 통제할 수 있다. 방향 항의 가중치는 사전에 0.25로 고정했다. 최종 감쇠 격자와 추론은 3차와 같다.

| 조건 | 401–500번째 업데이트 |
| --- | --- |
| 도착점 고정 | 도착점 손실을 이어서 최적화 |
| 교사 중간 상태 | 도착점 손실에 해당 중간 sigma의 캐시된 교사 방향 추가 |
| 학생 중간 상태 | 도착점 손실에 학생이 이동한 중간 상태에서 새로 질의한 교사 방향 추가 |

19스텝 교사의 활성 인덱스 2, 8, 14, 18을 중간 시점으로 사용한다. 구간 시작 교사 상태에서 예측한 Euler 속도를 \(v_S\)라 둘 때 학생 중간 상태는 \(\Pi_m[z_a^T+(\sigma_m-\sigma_a)v_S]\)다. \(\Pi_m\)은 같은 가이드와 노이즈의 보호 좌표를 복원한다. 두 방향 조건 모두 총 손실은 \(L_{\rm end}+0.25\operatorname{MSE}_{M}((\sigma_b-\sigma_a)v_S,(\sigma_b-\sigma_a)\operatorname{sg}[v_T])\)다. 구간 길이를 곱해 도착점 위치 오차와 같은 latent 단위에서 방향 지도의 크기를 정한다. 학생 중간 상태와 교사 타깃의 gradient를 끊는다. 고정된 학생 속도로 중간 교사 방향을 얼마나 재현하는지 보는 실험이다. [PDD의 학생 상태 질의](https://arxiv.org/html/2607.26004#S3)

같은 optimizer 업데이트 수와 추론 U-Net 호출 수로 비교한다. 학생 상태에서 교사를 질의하는 분기에는 구간당 좌우 2회가 추가되므로 그 차이를 학습 시간에 반영한다. 5% 판정, 경계 기울기, 편집 영역 PSNR, 안정적으로 겹치는 깊이 비율과 경로 최저 커버리지를 3차와 같은 방식으로 계산한다. 교사와 외관이 비슷해도 DA2의 장면 스케일이 달라질 수 있어, 정면 복귀와 좌·우·전진 카메라를 따로 기록한다. [학습 구현](train_distillation.py) · [동일 카메라 평가](compare_distillation.py)

### 4차 실측 결과

두 중간 방향 분기는 같은 400번째 도착점 체크포인트 해시로 복원하고 각각 100회 업데이트했다. 단독 도착점 조건도 같은 500회까지 수행했다. 장면 전체에서 세 조건의 카메라, 마스크, 원시 노이즈, 시간표와 호출수 41회를 대조했다. [4차 종합 기록](results/distillation/stage-4/summary.json)

| 조건 | 편집 영역 PSNR 평균 | 접합부 RGB 기울기 오차 평균 | 복귀 깊이 AbsRel 평균 / 최악 | 경로 최저 커버리지 | 파노라마 / 전체 생성 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4스텝 도착점 LoRA | 24.28 dB | 2.91 | 7.75% / 14.62% | 99.57% | 2.13 / 39.49초 |
| 4스텝 도착점 + 교사 중간 방향 | 24.35 dB | 2.88 | 8.05% / 15.55% | 99.57% | 1.87 / 39.78초 |
| 4스텝 도착점 + 학생 상태 질의 | 24.27 dB | 2.88 | 7.71% / 14.83% | 99.63% | 1.89 / 39.98초 |

학생 상태 질의는 캐시된 교사 방향보다 평균 복귀 오차를 0.35%p 낮췄다. 도착점 단독과의 차이는 평균 0.04%p 감소, 최악 장면에서 0.21%p 증가였다. 복귀 장면별로는 Indigo Lane 14.83%, Tea Terraces 3.17%, Alpine Pasture 5.12%였다. Indigo Lane 왼쪽 처마와 벽의 번짐, 오른쪽 전경 수풀의 질감 손실은 세 조건에 모두 남았다. 이 설정에서 중간 질의 위치를 바꿔 얻은 효과는 작았고, 편집 영역 PSNR과 최악 장면에서도 동시에 개선되는 패턴은 관찰되지 않았다. [Indigo Lane 경계 확대](results/distillation/stage-4/anime-indigo-lane/blend-details.jpg) · [장면별 지표](results/distillation/stage-4/summary.json)

| 장면 | 실제 좌·우·전진·복귀 렌더 | 파노라마 접합 확대 | 97프레임 투어 | 측정 원본 |
| --- | --- | --- | --- | --- |
| Indigo Lane | [회전 렌더](results/distillation/stage-4/anime-indigo-lane/matched-views.jpg) | [경계 확대](results/distillation/stage-4/anime-indigo-lane/blend-details.jpg) | [영상](results/distillation/stage-4/anime-indigo-lane/matched-tour.mp4) | [JSON](results/distillation/stage-4/anime-indigo-lane/measurements.json) |
| Tea Terraces | [회전 렌더](results/distillation/stage-4/ghibli-tea-valley/matched-views.jpg) | [경계 확대](results/distillation/stage-4/ghibli-tea-valley/blend-details.jpg) | [영상](results/distillation/stage-4/ghibli-tea-valley/matched-tour.mp4) | [JSON](results/distillation/stage-4/ghibli-tea-valley/measurements.json) |
| Alpine Pasture | [회전 렌더](results/distillation/stage-4/meadow/matched-views.jpg) | [경계 확대](results/distillation/stage-4/meadow/blend-details.jpg) | [영상](results/distillation/stage-4/meadow/matched-tour.mp4) | [JSON](results/distillation/stage-4/meadow/measurements.json) |

캐시된 교사 방향의 추가 100회는 11분 51초, 학생 상태 질의는 12분 53초였다. 두 경우 최대 VRAM은 9.14 GiB였다. 학생 상태 질의는 학습 구간당 좌우 교사 호출 2회, 전체 학습에서 800회를 추가했다. 두 조건 모두 추론은 4스텝 그대로다. [교사 중간 방향 학습 로그](results/distillation/cached-direction-training.json) · [학생 상태 질의 학습 로그](results/distillation/student-direction-training.json)

**3·4차 판정.** 세 장면에서 5% 성능 기준을 통과한 단축 방법은 12스텝 Euler다. 4스텝 도착점 LoRA는 무학습 4스텝보다 충실도를 높였고 19스텝 대비 파노라마 시간을 4.57초에서 2.13초로 줄였다. 장면 전체 시간의 감소는 43.47초에서 39.49초로 9.15%였다. 기준 출력에 가까운 4스텝 방법을 평가할 때는 파노라마 속도, 전체 시간, 접합부와 최악 장면의 복귀 오차를 함께 사용한다. [3차 종합 기록](results/distillation/stage-3/summary.json) · [4차 종합 기록](results/distillation/stage-4/summary.json)

**경과 시간.** KCLOUD에서 사전 검증 후 시작한 본실험은 2시간 43분 12초였다. 3차는 무학습 4·12스텝과 초기 LoRA의 재확인, 두 학습, 카메라 렌더와 평가에 2시간 13분 47초가 걸렸다. 이후 4차 분기 학습과 렌더·평가는 29분 25초였다. 네 실제 학습 프로세스의 시간 합은 2시간 29분 3초다. 19스텝 재현과 교사 캐시·메모리 점검은 본실험 시작 전에 별도로 계측했다. [실행 시각과 구간별 시간](results/distillation/run-timing.json)

## 3·4차 KCLOUD 재현

`study`는 이 실험 디렉터리, `submission`은 위 제출 커밋의 코드 디렉터리, `references`와 `grid_archive`는 [1·2차의 19·12스텝과 선택 4스텝 Euler 결과](#2차-동일-호출-수-노이즈-배치와-solver-비교)다. CUDA·DA2·SDXL 경로는 [기존 KCLOUD 환경](README.md#kcloud-재현)을 따른다. 모델 가중치는 SDXL Base와 Depth Anything V2 Metric Outdoor Small을 사용하고, 저장한 LoRA와 캐시는 실험에서 생성한다.

```bash
export PYTHONPATH="$study:$submission:$submission/src:${PYTHONPATH:-}"
mkdir -p "$batch/replay"
for scene in anime-indigo-lane ghibli-tea-valley meadow; do
    "$python" "$study/run.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
        --cuda-bootstrap "$bootstrap" --scene "$scene" --steps 19 --output "$batch/teacher-replay"
    for file in anchor.png panorama.png protected-mask.npy world.npz; do
        cmp "$references/$scene/19/$scene/$file" "$batch/teacher-replay/$scene/19/$scene/$file" || exit 1
    done
done
touch "$batch/replay.done"
cache=(--manifest "$study/distillation_inputs.json" --settings "$submission/inputs/unified-scene.json" \
       --sdxl "$sdxl" --output "$batch/cache")
"$python" "$bootstrap" "$study/cache_teacher.py" "${cache[@]}" --limit 1
for loss in endpoint consistency; do
    "$python" "$bootstrap" "$study/train_distillation.py" --cache "$batch/cache" --sdxl "$sdxl" \
        --output "$batch/smoke/$loss-joint" --objective "$loss" --updates 1 --memory joint --save-initial || exit 1
done
"$python" "$bootstrap" "$study/cache_teacher.py" "${cache[@]}"
date -u +%FT%TZ > "$batch/cache.done"
bash "$study/run_distillation.sh" "$submission" "$sdxl" "$depth" "$bootstrap" "$batch" \
    "$references" "$grid_archive" "$python" joint "$batch/smoke/endpoint-joint/initial-adapter.safetensors"
```

학습용 캐시와 가중치, 원본 출력은 KCLOUD의 `/root/creativegen-fast-gen.keAeG6/da2-distillation.yjlKf0`에 보존한다. 전체 생성 경과는 Python 프로세스 시작부터 PLY·투어·뷰어 내보내기 완료까지다. 파노라마 CUDA 시간, DA2·리프팅, 경로 렌더 시간과 학습 경과는 개별 필드에 기록한다.

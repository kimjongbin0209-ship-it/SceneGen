# 공유 파노라마 FastGen 연구 기록

[4차 보완 최종 실측](#4차-보완-최종-실측)에서 5% 복귀 깊이 성능 기준을 통과한 가속 대조는 12스텝 무학습 Euler Karras였다. [개발 8개의 교사 latent 교체 진단](#4차-보완-개발-장면의-교사-latent-교체)에서 정상 4스텝의 6→12 구간에서 latent 오차 증가가 가장 컸다. [0→12 피드포워드 A/B 실측](#피드포워드-kcloud-실측)에서는 이 구간을 포함한 처음 두 스텝을 하나로 압축했을 때 복귀 오차와 전체 경과가 모두 증가했다. [후속 손실 검토안](#012-앞-구간의-오차-전달-손실-검토안)은 이 오차가 후반 두 스텝을 거치며 얼마나 남는지 직접 학습하는 대조와 새 평가 분할을 제안한다. [3차 도착점·일관성 증류](#3차-실측-결과)와 [4차 중간 방향 비교](#4차-실측-결과)에서 출발한 [5·6차 검토안](#5차-접합부-손실과-6차-2스텝-증류-검토안)도 기록한다.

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
| 4 보완 | **LCM-LoRA 학습과 추론.** 같은 일관성 LoRA로 Euler와 LCM 다단계 추론을 대조하고, DDIM 교사 쌍·CFG 증류·LCM 추론을 갖춘 팀 LoRA에서 손실을 비교한다. | 재노이즈 샘플러의 영향과 MSE·Pseudo-Huber의 후반 학습 효과. [4차 보완안](#4차-보완-lcm-lora-학습과-다단계-추론) |
| 5 | **접합부 손실.** 4스텝 도착점 LoRA에서 최종 VAE 디코딩과 RGB 혼합 뒤의 접합부 기울기를 감독한다. | 23픽셀 전이 띠의 개선이 실제 좌우 3DGS 회전에서도 나타나는지. [5차 검토안](#5차-4스텝-접합부-감독) |
| 6 | **2스텝 확장.** 같은 종점과 시간표에서 교사 시작 상태와 학생 시작 상태를 대조한다. 개발 오차가 남는 양상에 따라 학습용 곡률을 검토한다. | 자체 첫 스텝 결과에 대한 학습 효과와, 필요시 같은 교사 질의수에서 곡률의 추가 효과. [6차 검토안](#6차-2스텝-도착점-증류) |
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
| 2026-12-03 | 5·6차 설계 검토 | 4스텝은 최종 RGB 접합부를, 2스텝은 학생의 첫 업데이트 결과를 후속 스텝에 넣는 효과를 직접 검증하도록 설계했다. [손실과 대조군](#5차-접합부-손실과-6차-2스텝-증류-검토안) |
| 2026-12-03 | 4차 보완 설계 | 기존 일관성 LoRA의 추론을 LCM으로 교차 검증하고, SDXL LoRA의 CFG 증류·DDIM 구간 학습·다단계 추론을 연결해 손실을 대조하는 안을 작성했다. [4차 보완안](#4차-보완-lcm-lora-학습과-다단계-추론) |
| 2026-12-03 | 4차 보완 완료 | 후반 Pseudo-Huber는 새 LCM LoRA의 9개 최종 비교에서 MSE보다 복귀 오차를 줄였다. 4스텝 조건이 모두 5% 성능 기준에 미달해 12스텝 무학습을 가속 대조로 채택했다. [화면과 시드별 실측](#4차-보완-최종-실측) |
| 2026-12-03 | 교사 latent 교체 진단 | 개발 8개에서 19스텝의 중간 상태를 한 지점씩 넣었다. 4스텝 정상 경로의 latent 오차 증가가 가장 큰 구간은 6→12였다. [지점별 결과와 다음 비교안](#4차-보완-개발-장면의-교사-latent-교체) |
| 2026-12-03 | 0→12 학습 설계 검토 | 같은 시작 상태에서 \(T_{12}\)를 한 번에 예측하는 앞 구간 LoRA와 기존 4스텝을 비교하는 손실·학습·계측안을 작성했다. [A/B 검토안](#피드포워드-ab-학습-설계) |
| 2026-12-03 | 0→12 A/B 완료 | 3스텝은 파노라마 계산을 0.26초 줄였지만, 개발 8개 모두 복귀 깊이 오차가 증가했고 전체 생성은 평균 0.67초 길었다. [수치와 화면](#피드포워드-kcloud-실측) |
| 2026-12-03 | 0→12 손실 설계 검토 | 같은 후반기 내의 오차 전달과 19스텝 종점 보정을 대조하고, 기존 장면 재현과 새 계열의 일반화 평가를 구분한다. [손실과 분할](#012-앞-구간의-오차-전달-손실-검토안) |
| 2026-12-03 | 0→12 파일럿 통과 | 평가 4계열 8개를 고정하고, 실제 Euler의 세 상태를 일치시킨 뒤 세 조건 모두 1·10회 손실별 그래디언트와 메모리 점검을 통과했다. [KCLOUD 증거](#오차-전달-손실-kcloud-실측) |
| 2026-12-03 | 0→12 손실 대조 완료 | C1·C2의 접합 오차와 최저 커버리지는 개선됐다. 48회 3스텝 개발 비교에서 평균·최악 복귀 깊이 오차는 C0가 가장 낮았다. [화면과 전체 계측](#개발-8개-전체-경로-비교) |
| 2026-12-03 | 공간 교체 진단 설계 | 3스텝 중간 상태에서 접합부와 같은 면적의 확장부를 대조해 복귀 품질 회복에 필요한 위치를 확인하는 안을 작성했다. [두 장면 검토안](#012-중간-상태의-접합부와-확장부-교체-진단안) |
| 2026-12-03 | 공간 교체 진단 완료 | 접합부 312셀 교체는 전체 교체의 복귀 개선 폭을 Paris 0.6%, Times Square 11.9% 회복했다. 앞 구간 샘플링 단축 폭을 다시 검토한다. [두 장면 화면과 실측](#kcloud-접합부-교체-실측) |
| 2026-12-03 | 19스텝 종점 지도 검토 | 같은 공유 샘플링 경로에서 최종 도착점 단독과 중간 상태 보조를 대조하고, 종점 그래디언트를 앞·후반으로 전달하는 설계를 작성했다. [검토안](#19스텝-종점-중심의-전체-경로-증류-검토안) |
| 2026-12-03 | 전체 경로 증류 파일럿 통과 | 종점 단독과 중간 지도 보조가 모두 10회까지 같은 가중치와 입력에서 정상적으로 학습되었고, 최종 손실이 두 어댑터에 전달됐다. [파일럿 수치](#19스텝-종점-학습-kcloud-파일럿) |
| 2026-12-03 | 전체 경로 증류 비교 완료 | 개발 8개에서 두 조건 모두 평균 복귀 오차가 약 9.5%로 낮아졌다. 중간 지도 조건은 최악 24.33%로 앞섰고 5% 성능 기준은 두 조건 모두 2/8이었다. [실측과 화면](#19스텝-종점-학습-kcloud-실측) |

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

## 4차 보완 LCM-LoRA 학습과 다단계 추론

2026-12-03 실행 전 검토. **19스텝으로 만든 장면을 같은 프롬프트·앵커·초기 노이즈에서 재현할 때, LCM의 학습과 다단계 추론을 연결하면 4스텝에서 장면 충실도와 실제 생성 시간을 함께 개선할 수 있는가?** 앞선 3차 비교는 세 조건에서 Euler와 시간표를 통제하기 위해 일관성 LoRA도 noise 예측을 Euler에 넘겼다. 그 결과인 복귀 평균 AbsRel 7.90%, 편집 영역 PSNR 22.34 dB는 **일관성 목적식 + Euler**의 기준값이다. 기존 4차의 결과는 도착점에 중간 방향 지도를 더한 실험이다. [기존 일관성 목적식과 추론](#두-손실의-타깃) · [3차 실측](#3차-실측-결과) · [4차 실측](#4차-실측-결과)

LCM-LoRA의 기술 보고서는 노이즈를 섞은 학습 latent, 건너뛴 시간 구간의 교사 PF-ODE 해와 경계 계수를 쓴 일관성 함수를 제시한다. 보고서의 일반 LCD 알고리즘은 EMA 타깃을 쓴다. 저자들이 공개한 **SDXL LoRA** 구현은 DDIM으로 교사 구간을 만들고, 현재 학생을 stop-gradient 타깃으로 쓰며, 교사 CFG를 양성 프롬프트 분기 하나의 학생에 흡수한다. 다단계 추론은 매 스텝의 clean 예측에서 다음 노이즈 수준으로 다시 노이즈를 섞는다. 여기서는 공개 SDXL LoRA 구현의 학습과 LCM 다단계 추론을 기준으로 삼고, 팀 앵커에서 시작하는 마스크 복원과 rank-4 attention LoRA를 적용한다. [LCM-LoRA 3.1절](https://arxiv.org/html/2311.05556v1#S3.SS1) · [저자 SDXL LoRA 학습 구현](https://github.com/luosiallen/latent-consistency-model/blob/main/LCM_Training_Script/consistency_distillation/train_lcm_distill_lora_sdxl_wds.py#L1108-L1215) · [LCM 다단계 샘플링](https://arxiv.org/html/2310.04378#A2)

### 먼저 같은 체크포인트로 추론 대조

기존 일관성 LoRA와 외부 CFG 5.45를 두 조건에서 사용한다. 양수 sigma `[5.6958, 1.5663, 0.3212, 0.0608]`와 fractional timestep은 3차 경로의 실제 값을 사용한다. 하나는 Euler, 다른 하나는 같은 스텝에서 LCM의 clean 예측과 재노이즈를 적용한다. 첫 U-Net 입력, 앵커, 가이드, 보호 마스크와 시작 노이즈의 해시를 일치시킨다. 이 대조의 변수는 추론 업데이트 한 가지다. [현재 Euler 적용 지점](stage.py#L77) · [기존 스케줄 원본](results/distillation/stage-3/anime-indigo-lane/measurements.json) · [LCMScheduler 업데이트](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_lcm.py#L521-L561)

Euler 좌표의 노이즈 비율을 \(s_t\), VP 계수를 \(a_t=1/\sqrt{1+s_t^2}\) 및 \(b_t=s_ta_t\)로 놓는다. U-Net에는 VP latent \(x_t\)가 들어간다. 좌우에서 얻은 예측을 현재 overlap 가중치로 먼저 융합해 \(\hat z_0\)를 얻고 \(F_\theta(x_t,t)=c_{\rm skip}(t)x_t+c_{\rm out}(t)\hat z_0\)를 계산한다. \(M\)은 편집 가능 latent 셀, \(g\)는 기존 가이드 latent, \(\epsilon_0\)는 원시 시작 노이즈다. 다음 시점이 \(t'\)일 때 편집 영역에 새로 뽑은 표준 정규 노이즈 \(\eta_k\)를 사용한다.

$$
x_{t'}=M\odot(a_{t'}F_\theta+b_{t'}\eta_k)
          +(1-M)\odot(a_{t'}g+b_{t'}\epsilon_0),\qquad
z_{\rm out}=M\odot F_{\theta,\rm last}+(1-M)\odot g.
$$

4스텝은 재노이즈 3회와 마지막 clean 출력 1회다. 두 crop에 같은 파노라마 상태를 넘긴다. 각 재노이즈 텐서는 확장 시드·시드 묶음 번호 `[0,1,2]`·스텝 번호에서 해시로 결정한 시드로 생성한다. 텐서 해시를 저장하고 LCM 조건 간에 같은 시드 묶음을 재사용한다. [기존 crop 융합과 보호 복원](../../synchronized_scene.py#L83)

### 팀 학습 LCM-LoRA

새 LoRA는 기존 rank 4와 학습 32개·개발 8개 분할을 사용한다. 기존 19스텝 교사 캐시의 최종 latent \(T_{19}\)에 새 노이즈를 섞은 값을 편집 영역 \(x_a\)의 입력으로 사용한다. 보호 영역은 항상 가이드와 원시 노이즈로 채운다. SDXL의 1,000 학습 timestep에서 간격 20의 50노드 격자를 만들고 기존 시작점보다 낮은 `[19,39,…,819]` 및 실제 시작점 \(t_*=823.3435\)를 학습에 사용한다. 교사 목표는 고정 SDXL Base가 같은 \(x_a\)에서 현재 양성과 음성 프롬프트의 CFG 5.45를 계산하고 DDIM으로 한 번 건너뛴 다음 상태다. 종점 보호 복원도 같은 규칙을 적용한다. [SDXL Base의 noise schedule](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/raw/main/scheduler/scheduler_config.json) · [기존 교사·프롬프트 캐시](cache_teacher.py)

$$
x_a=M\odot(a_aT_{19}+b_a\xi)+(1-M)\odot(a_ag+b_a\epsilon_0),\qquad
x_b^T=M\odot(a_b\hat z_{0,T}+b_b\hat\epsilon_T)+(1-M)\odot(a_bg+b_b\epsilon_0).
$$

\(t_b=\max(0,t_a-20)\)로 두며, 같은 가이드 시작 sigma를 유지하기 위해 넣은 \(t_*\)의 다음 학습 노드는 799로 둔다. 교사의 CFG는 현재 규약 \(\hat\epsilon_T=\epsilon^-+5.45(\epsilon^+-\epsilon^-)\)을 따른다. 학생과 타깃 예측은 양성 프롬프트로만 평가한다. 타깃은 같은 학생을 gradient 없이 평가한 \(F_\theta(x_b^T,t_b)\)다. 4스텝 추론은 잘린 50노드 부분에서 고른 `[819,619,419,219]`의 첫 노드에 기존 시작점을 적용해 `[823.3435,619,419,219]`로 구성한다. 실제 sigma는 약 `[5.6958,2.4473,1.2392,0.6176]`이다. 첫 입력은 기존 SDEdit 가이드 시작 상태이고, 학생 추론의 외부 CFG는 표준 규약에서 1.0이다. 각 스텝은 두 crop에 한 번씩, 파노라마 전체는 U-Net 8회와 조건 샘플 8개다. 기존 CFG 배치 경로는 호출 8회 안에 조건 샘플 16개를 평가한다. 앵커 33회의 비용과 파노라마 벽시계 시간을 따로 잰다. [저자 구현의 단일 조건 학생·stop-gradient 타깃](https://github.com/luosiallen/latent-consistency-model/blob/main/LCM_Training_Script/consistency_distillation/train_lcm_distill_lora_sdxl_wds.py#L1124-L1215) · [LCM-LoRA 추론 설정](https://huggingface.co/docs/diffusers/v0.26.1/using-diffusers/inference_with_lcm_lora)

### 손실 대조

**기준 일관성 MSE.** \(e=F_\theta(x_a,t_a)-\operatorname{sg}(F_\theta(x_b^T,t_b))\)의 편집 영역 평균 제곱 오차를 사용한다. 보호 latent가 점수를 낮추는 효과를 줄이기 위해 편집 셀과 채널 수로 정규화한다. 기본 학습은 AdamW, 학습률 \(10^{-4}\), 4개 구간 예제 누적, 500업데이트다. `400`업데이트에서 LoRA·옵티마이저·scaler를 저장한다.

**Pseudo-Huber 대조.** 같은 400회에서 MSE와 아래 거리 함수의 100회 학습을 비교한다. 데이터와 교사 노이즈, 타깃 평가, 격자, 샘플러는 두 분기에 공통으로 적용한다. 작은 오차에서는 MSE에 가까운 기울기를 유지하고 큰 잔차에서 기울기를 제한한다. \(\delta\)는 400회 시점의 사전에 고른 학습 쌍 16개에서 편집 잔차 절댓값의 75분위수와 \(10^{-3}\) 중 큰 값으로 한 번 정한다. FP32로 손실을 계산한다. 이 비교는 **후반 100회에서 바꾼 거리 함수의 효과**를 측정한다. [공개 SDXL LoRA의 MSE와 Pseudo-Huber 옵션](https://github.com/luosiallen/latent-consistency-model/blob/main/LCM_Training_Script/consistency_distillation/train_lcm_distill_lora_sdxl_wds.py#L1208-L1215)

$$
\rho_\delta(e)=2\delta^2\!\left(\sqrt{1+(e/\delta)^2}-1\right),\qquad
L_{\rm LCD}=\operatorname{mean}_{M}[\rho_\delta(e)].
$$

**동일 시드 최종 출력 지도 후보.** 개발에서 접합부와 지원율이 양호해도 19스텝과의 복귀 깊이·편집 RGB 오차가 남으면, 선정한 일관성 거리 함수에서 \(L_{\rm LCD}+\lambda_{\rm ref}L_{\rm ref}\)를 한 번 더 대조한다. 두 조건은 같은 체크포인트에서 100회씩 추가한다. \(L_{\rm ref}\)는 같은 가이드 시작 상태와 재노이즈 시드로 현재 학생의 처음 세 LCM 스텝을 순전파한 뒤, 그 상태를 떼어 내 마지막 스텝에서 계산한 편집 영역 MSE다. 최종 타깃은 같은 시드의 \(T_{19}\)다. 학습 쌍 4개에서 LoRA gradient norm을 한 번 재어 참조 항의 초기 크기를 LCD 항의 약 20%로 맞춘 뒤 고정한다. 이 항은 LCM에 대한 팀의 추가 대조이며 두 조건의 추론 호출수는 8회다.

기존 4차에서는 도착점 손실에 `0.25`로 가중한 중간 방향 항을 더했다. 학생 상태 질의가 평균 복귀 오차를 0.04%p 낮춘 실측은 이 가중치에서 나온 값이다. 방향 항을 재검토할 때는 도착점과 방향의 LoRA gradient norm 및 내적을 먼저 측정하고, 도착점 단독과 같은 출발점에서 상대 gradient 크기를 보정한 방향 항을 대조한다. LCM 두 분기의 공통 목적식은 LCD다. [기존 방향 대조](#4차-실측-결과) · [현재 손실 합산 코드](train_distillation.py#L106)

### 확인할 실험과 판정

| 순서 | 입력과 학습 | 추론과 대조 |
| --- | --- | --- |
| 1 | 기존 일관성 LoRA, 같은 시작 sigma·4스텝 격자·CFG 5.45 | Euler ↔ LCM 다단계 적용. 재노이즈와 보호 복원을 검증 |
| 2 | 팀 SDXL LoRA, DDIM 시간 쌍과 양성 분기 학습 | 팀 LCM-LoRA의 4스텝 추론 및 혼합 전후 파노라마 검증 |
| 3 | 같은 400회에서 MSE ↔ Pseudo-Huber, 각 100회 | 같은 LCM 시간표·재노이즈로 손실 차이 확인 |
| 조건부 | 선정한 LCD 손실 ↔ 동일 시드 최종 출력 지도 추가 | 개발에서 19스텝 참조 충실도가 부족할 때 검토 |

기존 학습 32개와 개발 8개에서 먼저 확인한 뒤 세 제출 장면으로 고정 비교한다. 19스텝 교사, 12스텝 무학습, 기존 4스텝 도착점 LoRA를 참조한다. 데이터 분할과 재노이즈 시드는 실험 전에 기록한다. **복귀 깊이 AbsRel 5% 성능 기준과 1% 미만 목표**는 각 장면의 세 시드 중 최악값에 적용하는 안이다. 편집 PSNR, 접합부 기울기, 좌·우·전진·복귀 렌더와 안정 깊이 지원율을 함께 확인한다. 같은 초기 노이즈를 쓰는 경우에도 LCM의 재노이즈가 참조와 다른 질감을 만들 수 있어, 참조 오차와 실제 화면을 함께 본다. 첫 실행에서 4회 출력과 3회 재노이즈, 보호 코어 RGB 동일성, timestep 0에서의 경계 함수 항등식을 확인한다. KCLOUD에서 첫 1·10회 업데이트의 VRAM과 시간을 재고, 전체 생성 시간에는 DA2·3DGS·투어 내보내기를 포함한다. [기존 지표와 계측](compare_distillation.py) · [현재 4스텝 참조값](results/distillation/stage-3/summary.json)

**규정과 교사의 출처.** 교사 가중치는 허용 체크포인트인 SDXL Base 원본이다. 팀이 작성한 프롬프트·시드와 공유 파노라마 경로를 19스텝으로 실행해 같은 모델의 latent를 얻고, 이 latent를 DDIM 교사 쌍의 시작 데이터로 사용한다. 학습하는 가중치는 팀 LoRA다. 데이터 조항의 “다른 모델이 생성한 데이터”를 허용 모델의 내부 지도 신호까지 넓게 적용했던 초기 우려를 재검토했다. 공개 FAQ의 자체 가속 및 팀 학습 조항에 부합하는 연구로 해석한다. [CreativeGen 모델 규정](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models) · [데이터·입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs) · [자체 가속 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq)

### KCLOUD 사전 검증

Indigo Lane의 기존 일관성 LoRA에서 Euler와 LCM의 가이드·보호 마스크·시작 노이즈·첫 두 U-Net 입력·실제 sigma와 timestep·가중치 해시·CFG가 일치했다. LCM은 파노라마 8회, 전체 U-Net 41회, 재노이즈 3회를 사용했다. 전체 실행은 39.94초였다. 이 검증으로 설정을 확인한 다음 실제 화면과 평가 결과를 집계한다. [동일 입력과 세 재노이즈 해시](results/lcm-revision/preflight/matched.json)

기존 시작점 \(823.3435\)을 사용한 최종 LCM의 시간표는 `[823.3435,619,419,219]`였다. 619·419·219의 VP 업데이트를 Diffusers v0.36.0과 대조한 최대 절대차는 \(9.54\times10^{-7}\)이었다. MSE는 첫 업데이트 10.40초, 첫 10회 평균 9.14초였고 Pseudo-Huber의 점검 업데이트는 8.36초였다. 두 조건의 장치 사용량 최대는 약 8.17 GiB였다. [스케줄러 대조](results/lcm-revision/preflight/scheduler-parity.json) · [MSE 로그](results/lcm-revision/preflight/mse.json) · [Pseudo-Huber 로그](results/lcm-revision/preflight/huber.json)

실험 코드는 [LCM 공유 파노라마 구현](lcm_sampling.py), [팀 LCM-LoRA 학습](train_lcm.py), [개발 비교](evaluate_lcm_dev.py), [최종 카메라 비교](compare_lcm.py)에 있다. [KCLOUD 실행 스크립트](run_lcm_study.sh)로 3·4차와 동일한 모델 경로와 이전 출력을 전달한다. 원본 실행 디렉터리는 `/root/creativegen-fast-gen.keAeG6/da2-lcm.peTZXy`다.

### 4차 보완 학습과 개발 비교

KCLOUD GRID A100D-20C 한 장에서 MSE 500회는 **1시간 12분 56초**, 같은 400회 체크포인트에서 Pseudo-Huber를 적용한 100회는 **14분 50초**였다. 학습 중 장치 전체 VRAM 최대는 두 분기 모두 **8.17 GiB**였다. Pseudo-Huber 전이점 \(\delta\)는 학습 잔차로 산출한 `0.01633585`로 고정했다. 앞선 400회의 모델과 옵티마이저 상태를 공유하므로 Pseudo-Huber의 14분 50초는 추가 학습 시간이다. [MSE 500회 로그](results/lcm-revision/mse-training.json) · [Pseudo-Huber 100회 로그](results/lcm-revision/huber-training.json)

Paris Boulevard와 Times Square 개발 입력은 각각 사진풍·회화풍 프롬프트와 두 입력 시드로 총 8개다. Euler는 입력당 한 번, LCM은 동일한 재노이즈 묶음 세 개로 비교했다. 개발 비교는 캐시의 앵커에서 시작하며 깊이와 카메라 평가까지 4분 55초의 GPU 단계 시간이 걸렸다. 이 단계의 최대 장치 VRAM은 14.57 GiB였다. [개발 80조건 집계](results/lcm-revision/dev/summary.json) · [입력 매니페스트와 어댑터 해시](results/lcm-revision/dev/sources.json)

| 4스텝 조건 | 복귀 깊이 AbsRel 평균 | 최악 | 편집 PSNR | 접합부 기울기 MAE | 전진 최저 커버리지 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기존 LoRA + Euler | 18.32% | 27.87% | 19.55 dB | 3.46 | 89.20% |
| 기존 LoRA + LCM | 8.57% | 26.65% | 21.17 dB | 2.74 | 97.52% |
| 팀 LCM LoRA + MSE | 11.85% | 33.32% | 19.44 dB | 2.64 | 97.19% |
| 팀 LCM LoRA + 후반 Pseudo-Huber | 9.27% | 18.75% | 19.34 dB | 2.77 | 97.08% |

같은 기존 LoRA에서는 LCM 업데이트가 평균 복귀 오차를 9.75%p 낮췄다. Paris Boulevard 회화의 Euler 예제에 나타나는 도로·벽의 날카로운 격자 무늬가 줄었고, 세 LCM 조건에서는 창틀과 벽 재질의 디테일이 흐려졌다. Times Square 사진 예제에서는 LCM의 재노이즈 뒤 오른쪽 보행자와 차량이 19스텝 참조와 달라졌다. 후반 Pseudo-Huber는 MSE 대비 복귀 오차의 평균과 최악값을 줄였고, 편집 PSNR과 접합부 기울기 오차에서는 MSE의 점수가 조금 앞섰다. [Paris Boulevard 화면](results/lcm-revision/dev/paris-boulevard-painted-0/panoramas.jpg) · [Times Square 화면](results/lcm-revision/dev/times-square-photo-0/panoramas.jpg)

### 4차 보완 최종 실측

Indigo Lane, Tea Terraces, Alpine Pasture에서 DA2를 고정하고 기존 LoRA Euler 3건과 LCM 27건을 생성했다. LCM은 장면마다 동일한 세 재노이즈 묶음으로 짝지었다. 19·12스텝과 4스텝 도착점 LoRA의 기존 실행을 참조했다. 이 세 조건과 기존 LoRA Euler는 결정적이므로 장면당 한 실행을 재노이즈 묶음의 대조로 사용했다. 장면별 앵커·가이드·보호 마스크·시작 노이즈와 97프레임 카메라 경로가 일치했고, 전 조건에서 보호 코어 RGB가 같았다. 두 LCM 학습 손실은 400회 체크포인트와 그 뒤의 시간 쌍·교사 호출 수가 일치했다. [고정 입력 목록](distillation_inputs.json) · [검증 코드](compare_lcm.py) · [전체 수치와 해시](results/lcm-revision/final/summary.json)

복귀 깊이 AbsRel은 마지막 정면 카메라에서 19스텝 참조와 공통으로 안정적인 픽셀의 평균 상대 깊이 오차다. 편집 PSNR은 편집 가능 파노라마 영역에서, 기울기 MAE는 기존 이미지와 새 영역이 만나는 파노라마 접합 띠에서 계산했다. 최악값은 LCM에 대해 세 장면 × 세 재노이즈 묶음, 결정적 조건에 대해 세 장면을 대상으로 한다. [평가 구현](compare_steps.py#L46) · [카메라별 결과](results/lcm-revision/final/anime-indigo-lane/measurements.json)

| 조건 | 복귀 깊이 평균 / 최악 ↓ | 편집 PSNR ↑ | 접합 기울기 MAE ↓ | 경로 최저 커버리지 ↑ | 파노라마 CUDA / 전체 시간 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19 Euler Karras 참조 | 0.00% / 0.00% | 참조 | 0.00 | 99.13% | 4.57초 / 43.47초 |
| **12 Euler Karras 무학습** | **3.54% / 3.87%** | **30.95 dB** | **2.05** | 99.37% | 3.18초 / 41.65초 |
| 4 기존 도착점 LoRA + Euler | 7.75% / 14.62% | 24.28 dB | 2.91 | 99.57% | 2.13초 / 39.49초 |
| 4 기존 일관성 LoRA + Euler | 7.90% / 10.76% | 22.34 dB | 3.26 | 98.98% | 1.97초 / 39.87초 |
| 4 기존 일관성 LoRA + LCM | 14.21% / 22.60% | 20.60 dB | 3.76 | 98.99% | 1.92초 / 40.58초 |
| 4 팀 LCM LoRA MSE | 16.90% / 26.84% | 18.88 dB | 3.09 | 99.18% | 1.89초 / 40.54초 |
| 4 팀 LCM LoRA Pseudo-Huber | 12.35% / 22.59% | 19.45 dB | 3.15 | 99.44% | 1.84초 / 39.41초 |

같은 기존 LoRA를 LCM으로 실행한 효과는 개발에서 평균 복귀 오차 **−9.75%p**, 최종에서 **+6.31%p**였다. 최종 9개 비교 모두에서 복귀 오차가 증가했다. 새 LCM LoRA에서는 후반 Pseudo-Huber가 MSE의 평균을 **4.55%p**, 최악값을 **4.24%p** 줄였다. 9개에서 오차가 줄었고 편집 PSNR도 평균 0.57 dB 올랐다. 접합 기울기 MAE는 3.09에서 3.15로 조금 늘었다. 이 결과는 400회부터 바꾼 거리 함수의 효과이며, 기존 LoRA에서 새 LoRA로 바꾼 비교에는 학습과 시간표, CFG 방식이 함께 바뀐다. [시드별 집계](results/lcm-revision/final/summary.json)

| 장면 | 12스텝 무학습 | 기존 LoRA Euler | 기존 LoRA LCM 최악 | MSE 최악 | Pseudo-Huber 최악 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Indigo Lane | 3.87% | 6.39% | 21.20% | 26.84% | 22.59% |
| Tea Terraces | 3.06% | 6.56% | 8.30% | 9.81% | 7.23% |
| Alpine Pasture | 3.70% | 10.76% | 22.60% | 21.73% | 12.65% |

**화면과 판단.** 아래 화면과 영상은 사전에 지정한 재노이즈 묶음 0의 결과다. Indigo Lane의 19·12스텝 오른쪽 회전에는 분홍 관목과 지붕·벽의 수직 경계가 이어진다. 팀 LCM 두 조건에서는 새 영역의 관목이 바닥 질감으로 바뀌고 벽 기둥이 희미해진다. Tea Terraces에서는 왼쪽 회전의 돌집 일부가 번진 면으로 바뀌며, Alpine Pasture에서는 오른쪽 오두막 옆 나무의 윤곽이 달라진다. 97프레임 경로의 최저 커버리지는 새 팀 LoRA에서도 99%를 넘었으므로, 이런 차이는 높은 커버리지에서도 발생했다. 12스텝 무학습만 가속 조건에서 5% 성능 기준을 충족했다. [전체 파노라마 비교](results/lcm-revision/final/panorama-overview.jpg)

| 장면 | 동일 3DGS 카메라 | 파노라마 접합부 | 97프레임 투어 | 측정 원본 |
| --- | --- | --- | --- | --- |
| Indigo Lane | [좌회전·전진·우회전·복귀](results/lcm-revision/final/anime-indigo-lane/matched-views.jpg) | [확대](results/lcm-revision/final/anime-indigo-lane/blend-details.jpg) | [MP4](results/lcm-revision/final/anime-indigo-lane/matched-tour.mp4) | [0](results/lcm-revision/final/anime-indigo-lane/measurements.json) · [1](results/lcm-revision/final/anime-indigo-lane/bank-1/measurements.json) · [2](results/lcm-revision/final/anime-indigo-lane/bank-2/measurements.json) |
| Tea Terraces | [좌회전·전진·우회전·복귀](results/lcm-revision/final/ghibli-tea-valley/matched-views.jpg) | [확대](results/lcm-revision/final/ghibli-tea-valley/blend-details.jpg) | [MP4](results/lcm-revision/final/ghibli-tea-valley/matched-tour.mp4) | [0](results/lcm-revision/final/ghibli-tea-valley/measurements.json) · [1](results/lcm-revision/final/ghibli-tea-valley/bank-1/measurements.json) · [2](results/lcm-revision/final/ghibli-tea-valley/bank-2/measurements.json) |
| Alpine Pasture | [좌회전·전진·우회전·복귀](results/lcm-revision/final/meadow/matched-views.jpg) | [확대](results/lcm-revision/final/meadow/blend-details.jpg) | [MP4](results/lcm-revision/final/meadow/matched-tour.mp4) | [0](results/lcm-revision/final/meadow/measurements.json) · [1](results/lcm-revision/final/meadow/bank-1/measurements.json) · [2](results/lcm-revision/final/meadow/bank-2/measurements.json) |

**전체 시간.** 4스텝은 정면 33회와 파노라마 8회로 총 41회, 12스텝은 57회, 19스텝은 71회였다. 4스텝 팀 LCM의 파노라마 호출은 양성 조건 표본 8개, 기존 CFG 호출은 양·음 조건 표본 16개를 평가했다. Pseudo-Huber는 19스텝 대비 파노라마 구간에서 평균 2.74초, 전체에서 4.06초 절약했고 12스텝 대비 전체는 2.25초 짧았다. 전체 시간에는 정면 앵커, DA2·3DGS, 97프레임 렌더와 내보내기가 포함된다. 19·12스텝 대조 시간은 앞선 실행의 장면별 한 번씩 측정한 값이다. 4스텝의 추론 중 장치 VRAM 최대는 16.23 GiB였다. 사전 검증 뒤 학습과 평가 전체의 경과는 **1시간 53분 46초**였고, 개발과 최종 평가 구간은 **25분 34초**였다. [타이밍과 최대 메모리](results/lcm-revision/timing.json)

### 4차 보완 KCLOUD 재현

`previous`는 [3·4차 KCLOUD 재현](#34차-kcloud-재현)의 `$batch` 디렉터리다. 그 실행의 `cache`, `teacher-replay`, `inference`, `train`을 재사용한다. 새 `lcm_batch`에는 검증, 훈련 체크포인트와 세 재노이즈 묶음의 각 장면 출력이 기록된다. 같은 모델과 CUDA 런타임을 로드한 뒤 아래 순서로 호출한다. 전체 실행 대신 `train`과 `evaluate`를 차례로 지정할 수 있다.

```bash
bash "$study/run_lcm_study.sh" "$submission" "$sdxl" "$depth" "$bootstrap" \
    "$lcm_batch" "$previous" "$python" all
```

## 4차 보완 개발 장면의 교사 latent 교체

**같은 4스텝 모델에서 어느 시점의 latent를 교사 상태로 교체하면, 접합부와 재방문 화면이 가장 먼저 19스텝에 가까워지는가?** KCLOUD GRID A100D-20C에서 기존 500회 도착점 LoRA와 Euler 격자 \([0,6,12,17,19]\)를 사용했다. Paris Boulevard와 Times Square 개발 입력 8개에 4개 조건을 적용했다. \(0,6,12,17\)은 캐시에서 쓰는 19스텝 격자의 0부터 세는 인덱스이고, \(19\)는 \(\sigma=0\)인 최종 latent다. 교체한 조건은 다음 Euler 평가 직전에 해당 \(T_i\)가 들어갔고 그 이전 상태는 정상 경로와 해시가 같았다. 같은 SDXL 앵커·노이즈·보호 마스크·CFG·DA2·카메라를 사용했고 파노라마 U-Net은 조건당 8회였다. [진단 코드](diagnose_latent_cut.py) · [입력 분할](distillation_inputs.json) · [집계와 출처 해시](results/teacher-latent-cut/summary.json)

| 조건 | 좌회전 깊이 AbsRel ↓ | 우회전 ↓ | 복귀 평균 / 최악 ↓ | 편집 PSNR ↑ | 접합 기울기 MAE ↓ | 세 시점 중 최저 커버리지 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 정상 4 Euler | 9.12% | 10.01% | 8.90% / 26.44% | 25.44 dB | 1.95 | 98.08% |
| \(T_6\) 교체 | 2.28% | 2.36% | 2.32% / 7.68% | 32.69 dB | 1.55 | 96.57% |
| \(T_{12}\) 교체 | 0.73% | 0.75% | 0.70% / 1.26% | 39.00 dB | 0.99 | 96.45% |
| \(T_{17}\) 교체 | 0.19% | 0.21% | 0.20% / 0.42% | 47.87 dB | 0.42 | 96.53% |

깊이 수치는 19스텝의 같은 카메라와 비교한 공통 안정 깊이 픽셀의 평균 상대 오차다. 복귀 평균의 개선은 한 장면 안에서 모든 조건에 공통인 안정 깊이 픽셀로 다시 계산해도 **8.85 → 2.31 → 0.69 → 0.19%**였다. 32개 파노라마 생성과 깊이·카메라 평가의 경과는 **2분 21초**, 장치 VRAM 최대는 **14.77 GiB**였다. 교사 상태를 사용하는 위 수치는 개발용 진단 결과이며, 가속 모델의 재현 성능은 팀 입력에서 시작하는 전체 경로로 평가한다. [공통 지원율과 단계별 시간](results/teacher-latent-cut/summary.json)

Times Square 사진 시드 0의 정상 4스텝에서는 오른쪽 차량과 상가 모서리가 달라지고, 파노라마 접합부의 창틀이 흐려졌다. \(T_{12}\)에서 이어서 생성하면 흰 차량과 수직 모서리가 참조에 가까워진다. 이 장면의 복귀 깊이 오차는 **26.44 → 7.68 → 1.17 → 0.42%**였다. 좌우 회전의 인물 뒤 빈 부분은 19스텝 참조에도 보인다. Paris Boulevard 사진 시드 1에서도 정상 4스텝의 발코니와 창틀 번짐이 \(T_{12}\) 교체 뒤 줄었다. [Times Square 카메라](results/teacher-latent-cut/times-square-photo-0/matched-views.jpg) · [Paris 접합부](results/teacher-latent-cut/paris-boulevard-photo-1/blend-details.jpg)

| 개발 입력 | 좌회전·우회전·복귀 | 파노라마 접합부 확대 | 장면별 수치와 검증 해시 |
| --- | --- | --- | --- |
| Paris Boulevard 사진 0 | [카메라](results/teacher-latent-cut/paris-boulevard-photo-0/matched-views.jpg) | [확대](results/teacher-latent-cut/paris-boulevard-photo-0/blend-details.jpg) | [JSON](results/teacher-latent-cut/paris-boulevard-photo-0/measurements.json) |
| Paris Boulevard 사진 1 | [카메라](results/teacher-latent-cut/paris-boulevard-photo-1/matched-views.jpg) | [확대](results/teacher-latent-cut/paris-boulevard-photo-1/blend-details.jpg) | [JSON](results/teacher-latent-cut/paris-boulevard-photo-1/measurements.json) |
| Paris Boulevard 회화 0 | [카메라](results/teacher-latent-cut/paris-boulevard-painted-0/matched-views.jpg) | [확대](results/teacher-latent-cut/paris-boulevard-painted-0/blend-details.jpg) | [JSON](results/teacher-latent-cut/paris-boulevard-painted-0/measurements.json) |
| Paris Boulevard 회화 1 | [카메라](results/teacher-latent-cut/paris-boulevard-painted-1/matched-views.jpg) | [확대](results/teacher-latent-cut/paris-boulevard-painted-1/blend-details.jpg) | [JSON](results/teacher-latent-cut/paris-boulevard-painted-1/measurements.json) |
| Times Square 사진 0 | [카메라](results/teacher-latent-cut/times-square-photo-0/matched-views.jpg) | [확대](results/teacher-latent-cut/times-square-photo-0/blend-details.jpg) | [JSON](results/teacher-latent-cut/times-square-photo-0/measurements.json) |
| Times Square 사진 1 | [카메라](results/teacher-latent-cut/times-square-photo-1/matched-views.jpg) | [확대](results/teacher-latent-cut/times-square-photo-1/blend-details.jpg) | [JSON](results/teacher-latent-cut/times-square-photo-1/measurements.json) |
| Times Square 회화 0 | [카메라](results/teacher-latent-cut/times-square-painted-0/matched-views.jpg) | [확대](results/teacher-latent-cut/times-square-painted-0/blend-details.jpg) | [JSON](results/teacher-latent-cut/times-square-painted-0/measurements.json) |
| Times Square 회화 1 | [카메라](results/teacher-latent-cut/times-square-painted-1/matched-views.jpg) | [확대](results/teacher-latent-cut/times-square-painted-1/blend-details.jpg) | [JSON](results/teacher-latent-cut/times-square-painted-1/measurements.json) |

### 다음 학습 구간과 피드포워드 비교안

편집 latent의 RMSE를 \(\sqrt{1+\sigma_i^2}\)로 나눠 비교하면 정상 경로 평균은 \(S_6\) **0.0557**, \(S_{12}\) **0.1566**, \(S_{17}\) **0.2087**, \(S_{19}\) **0.2267**이었다. \(6\to12\)의 출발 상태를 \(T_6\)로 교체했을 때는 \(S_{12}\) RMSE가 **0.0619**였다. 기존 4회 예산의 단일 구간 대조에서는 \(6\to12\)가 우선이다. \(T_{12}\)에 도달한 뒤 기존 두 스텝으로 이어 간 결과가 개발 8개 모두 복귀 오차 5% 이하였으므로, 피드포워드 가속의 첫 목표는 **앵커와 노이즈에서 \(T_{12}\)에 해당하는 구조를 직접 만드는 것**으로 제안한다. [개발 8개 집계](results/teacher-latent-cut/summary.json) · [타임스스퀘어 latent 경로 예시](results/teacher-latent-cut/times-square-photo-0/measurements.json)

**피드포워드 A/B 제안.** A는 기존 \(0\to6\to12\), B는 같은 앵커·마스크·프롬프트·시드에서 \(0\to12\)를 한 번에 예측하는 팀 LoRA다. B는 앞 구간에만 사용하고 \(12\to17\to19\)는 두 조건 모두 기존 어댑터를 사용한다. 학습 타깃은 같은 입력의 \(T_{12}\) 편집 영역이다. 파노라마 U-Net 호출은 A 8회와 B 6회이며 정면 앵커까지 포함하면 41회와 39회다. 비교는 실제 생성의 편집 PSNR·접합부·같은 3DGS 복귀와 전체 경과 시간으로 한다. 이 실험의 질문은 **현재 4스텝의 구조를 더 짧은 경로에서도 재현할 수 있는가?**다. 최종 \(T_{19}\)를 한 번에 예측하는 모델로 확장할 수 있고, 그 비용은 두 crop의 순전파와 정면 앵커·DA2·3DGS를 포함한다. [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [TurboFill의 few-step 인페인팅](https://arxiv.org/abs/2504.00996)

**초기 노이즈 학습과 Flow Matching.** 초기 노이즈 보정기는 기존 생성기를 고정하고 앵커·마스크에 조건화된 \(\epsilon'\)을 한 번 예측하는 대조로 설계할 수 있다. 보정기 호출도 총 시간에 계측한다. 표준 Flow Matching은 각 시점의 속도장을 학습하며 샘플링에서 적분한다. MeanFlow의 구간 평균 속도는 한 번의 큰 이동을 학습하는 쪽에 가깝다. 고정 구간에서 같은 타깃으로 변위를 회귀하는 경우 도착점 제곱 오차와 선형 환산으로 연결된다. 선행 연구는 방법 출처이며, 학습 입력은 기존 자체 매니페스트, 교사는 허용 SDXL Base, 최종 추론은 팀 입력을 사용한다. [Noise-Space Reward Alignment](https://arxiv.org/abs/2610.21125) · [Flow Matching](https://arxiv.org/abs/2210.02747) · [MeanFlow](https://arxiv.org/abs/2505.13447) · [CreativeGen 규정](https://generative-models.kaist.ac.kr/creativegen/#important-notes)

### 교체 진단 KCLOUD 재현

앞서 검증한 CUDA·SDXL·DA2 환경과 3·4차의 `previous` 캐시·도착점 LoRA를 사용한다. 원본 KCLOUD 실행은 `/root/creativegen-fast-gen.keAeG6/teacher-latent-cut.OyFgp2`에 있고 같은 8개 입력과 어댑터 해시를 검증한다.

```bash
export PYTHONPATH="$study:$submission:$submission/src:${PYTHONPATH:-}"
"$python" -u "$bootstrap" "$study/diagnose_latent_cut.py" --source "$submission" \
    --sdxl "$sdxl" --depth "$depth" --cache "$previous/cache" --manifest "$study/distillation_inputs.json" \
    --adapter "$previous/train/endpoint/adapter.safetensors" --output "$diagnosis"
```

### 피드포워드 A/B 학습 설계

**같은 앵커·노이즈와 후반 두 스텝에서 \(0\to12\)를 한 번에 예측하면, \(0\to6\to12\)보다 전체 생성 시간을 줄이면서 19스텝의 구조와 복귀 품질을 재현할 수 있는가?** 개발 진단에서 \(T_{12}\)를 넣고 기존 두 스텝을 이어가면 복귀 평균 오차는 0.70%, 최악은 1.26%였다. 이번 비교는 그 상태를 팀 입력에서 예측하는 과정을 검증한다. 실행 전에 아래 설계를 검토한다. [교사 상태 교체 집계](results/teacher-latent-cut/summary.json)

| 조건 | 12까지 | 12 이후 | 파노라마 / 전체 U-Net 호출 |
| --- | --- | --- | ---: |
| A | 기존 500회 도착점 LoRA로 \(0\to6\to12\) | 기존 LoRA로 \(12\to17\to19\) | 8 / 41 |
| B | 새 앞 구간 LoRA로 \(0\to12\) | A와 같은 기존 LoRA로 \(12\to17\to19\) | 6 / 39 |

같은 SDXL Base, 앵커 시드와 확장 시드, 가이드·보호 마스크, 양·음 프롬프트, CFG 5.45와 좌우 crop 융합을 사용한다. 두 조건의 후반 U-Net 가중치·입력 시각·sigma·보호 영역 복원은 같다. 후반에 들어가는 편집 latent는 각 조건이 팀 입력에서 예측한 \(S_{12}\)다. DA2·3DGS와 좌우·복귀 카메라, 출력 해상도와 내보내기 설정도 공통이다. [기존 Euler 융합과 복원](../../synchronized_scene.py#L86)

**마스크 도착점 손실.** 가이드의 인코딩을 \(g\), 고정 시작 노이즈를 \(\epsilon\), 편집 가능한 latent 셀을 \(M\)으로 쓴다. 캐시의 \(T_0=g+\sigma_0\epsilon\)를 U-Net에 네이티브 방식으로 정규화해 입력한다. 두 crop의 CFG clean 예측을 기존 가중치로 합친 \(\hat z_{0,\theta}\)로 Euler를 한 번 적용한다. \(\sigma_0=5.695817\), \(\sigma_{12}=0.321246\), \(r=\sigma_{12}/\sigma_0=0.05640\)이며 실제 계산에는 캐시에 저장된 전체 정밀도의 sigma와 fractional timestep을 쓴다.

$$
\begin{aligned}
\hat T_{12} &=
  M\odot\big[rT_0+(1-r)\hat z_{0,\theta}\big]
  +(1-M)\odot(g+\sigma_{12}\epsilon),\\
L_{0\rightarrow12} &=
  \frac{\sum_{u,c}M_u\,(\hat T_{12,u,c}-T_{12,u,c})^2}{4\sum_u M_u}.
\end{aligned}
$$

\(T_{12}\)는 같은 입력·시드에서 허용 SDXL Base로 만든 19스텝 궤적의 고정 중간 타깃이다. Loss는 좌우가 합쳐지고 보호 영역을 복원한 \(\hat T_{12}\)에 한 번 계산한다. 기존 학습의 \(z+(\sigma_b-\sigma_a)(z-\hat z_0)/\sigma_a\) 계산 순서를 재사용한다. 최종 RGB와 카메라 지표는 평가에 쓴다. [도착점 loss와 보호 복원](train_distillation.py#L47) · [교사 캐시](cache_teacher.py#L61) · [Progressive Distillation](https://arxiv.org/abs/2202.00512)

**학습 설정.** 앞 구간 LoRA를 기존 500회 도착점 LoRA에서 복제하고, 새 AdamW 옵티마이저로 그 복제본의 attention rank-4 파라미터만 최적화한다. SDXL Base와 A 및 두 조건이 공유하는 후반 어댑터는 고정한다. 학습 입력은 기존 네 계열 32개의 \(T_0,T_{12}\) 쌍과 캐시된 가이드·마스크·프롬프트 임베딩이다. 학습 시드 378130으로 전체 훈련 예제를 섞어 반복하고 microbatch 1, 누적 4회, lr \(10^{-4}\), weight decay 0.01, gradient clipping 1, 옵티마이저 100회로 시작한다. loss와 latent 업데이트는 FP32로 계산한다. 개발 8개는 100회 가중치 평가에 쓴다. 팀이 만든 LoRA와 입력 출처를 기록한다. [팀 입력 분할](distillation_inputs.json) · [기존 학습 설정](results/distillation/endpoint-training.json) · [CreativeGen 자체 가속 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq)

**KCLOUD 점검.** 첫 1·10회 업데이트에서 유한 loss·gradient, 경과와 피크 VRAM을 재고 그 업데이트를 100회에 포함한다. A/B의 같은 앵커·가이드·보호 마스크·시작 노이즈·첫 crop 입력을 해시로 확인한다. 같은 LoRA로 \(0\to12\) 학습 순전파와 추론에서 예측한 \(S_{12}\)를 대조한다. 개발 입력 한 개의 \(T_{12}\)를 두 후반 경로에 똑같이 넣는 별도 점검에서 후반 latent와 보호 코어 RGB가 일치하는지 확인한다. 실제 A/B에서는 두 조건 각각의 예측 \(S_{12}\)로 실행한다. 기존 훈련의 마지막 100회는 약 12분이었다. [학습 로그](results/distillation/endpoint-training.json)

**개발 8개 평가.** 각 입력에서 \(S_{12}\)의 편집 영역 정규화 latent RMSE, 최종 파노라마 편집 PSNR과 접합 띠의 RGB 기울기 오차를 19스텝과 비교한다. 같은 3DGS 좌회전·우회전·복귀 프레임에서 RGB PSNR, 공통 안정 깊이 AbsRel과 커버리지를 기록한다. 교사·A·B의 동일한 안정 픽셀 교집합에서도 AbsRel을 집계한다. 정상 A/B와 19스텝 참조의 접합부 확대, 좌우·복귀 비교 화면을 개발 8개 모두 저장한다. 복귀 평균·최악과 장면별 5% 성능 기준 통과 여부를 함께 본다. [평가 지표 구현](compare_steps.py#L46)

**전체 생성 시간.** 개발 매니페스트에서 입력별 두 시드를 명시한 실행용 설정을 만들어 정상 파이프라인을 처음부터 호출한다. KCLOUD 한 장에서 장면마다 A→B와 B→A 순으로 한 쌍씩, 총 32회 진행한다. 정면 생성과 모델 로딩, 파노라마, 어댑터 전환, DA2·3DGS, 97프레임 렌더와 내보내기를 포함한 벽시계 시간을 잰다. 파노라마 CUDA 시간·리프팅·렌더 시간 및 A/B 차이의 분포도 같이 남긴다. 기존 4스텝 한 번의 전체 시간 약 40초를 기준으로 생성 32회는 약 21분이다. [기존 전체 시간 계측](run.py#L27) · [KCLOUD 실측 타이밍](results/lcm-revision/timing.json)

### 피드포워드 KCLOUD 실측

Paris Boulevard 사진 시드 0에서 초기 어댑터와 100회 학습 어댑터 각각의 \(0\to12\) 학습 순전파와 추론 latent 최대 절대차는 \(1.91\times10^{-6}\)였다. 동일한 \(T_{12}\)를 두 후반 경로에 넣었을 때 \(12,17,19\) latent 해시와 최종 파노라마 해시가 일치했다. 100회 학습은 **11분 30초**, 옵티마이저 구간은 **11분 24초**, 장치 VRAM 최대는 **9.14 GiB**였다. 첫 업데이트는 7.88초, 첫 10회의 평균은 6.56초였다. [초기 검증](results/prefix-ab/preflight/initial.json) · [학습 후 검증](results/prefix-ab/preflight/trained.json) · [100회 학습 로그](results/prefix-ab/training.json)

개발 8개에서 A와 B를 각각 2회 생성했다. 같은 장면의 앵커·가이드·보호 마스크·시작 노이즈·첫 U-Net 입력이 일치했다. 보호 코어 RGB를 검증했고, 두 반복의 \(S_{12}\)·파노라마·3DGS 해시도 조건별로 일치했다. 학습된 B의 앞 구간 LoRA는 두 crop 호출에만 적용됐다. 두 조건 모두 자체적으로 예측한 \(S_{12}\)를 동일한 후반 가중치에 넘겼다. [집계와 가중치 해시](results/prefix-ab/dev/summary.json) · [실행별 시간과 설정](results/prefix-ab/dev/paris-boulevard-photo-0/measurements.json)

| 지표 | A 기존 4스텝 | B 0→12 피드포워드 3스텝 |
| --- | ---: | ---: |
| 12 지점 편집 latent RMSE ↓ | 0.1566 | 0.1928 |
| 편집 파노라마 PSNR ↑ | 25.44 dB | 23.84 dB |
| 파노라마 접합부 기울기 MAE ↓ | 1.95 | 2.30 |
| 좌회전 깊이 AbsRel 평균 ↓ | 9.12% | 13.85% |
| 우회전 깊이 AbsRel 평균 ↓ | 10.01% | 15.54% |
| 복귀 깊이 AbsRel 평균 / 최악 ↓ | 8.90% / 26.44% | 13.38% / 33.07% |
| 개발 복귀 5% 성능 기준 통과 | 2/8 | 1/8 |
| 97프레임 경로 최저 커버리지 ↑ | 97.14% | 95.65% |
| 파노라마 / 전체 U-Net 호출 ↓ | 8 / 41 | 6 / 39 |
| 파노라마 CUDA 시간 평균 ↓ | 1.88초 | 1.61초 |
| 전체 생성 시간 평균 ↓ | 39.01초 | 39.68초 |

**재현 품질.** 개발 8개 모두 B의 \(S_{12}\)와 복귀 오차가 컸다. 동일한 안정 깊이 픽셀만 사용해도 복귀 평균은 A 8.88%, B 13.33%였다. 같은 \(T_{12}\)를 주면 후반이 일치한다는 검증과 함께 보면, 이번 B의 품질 저하는 앞 구간이 만든 \(S_{12}\)에서 이미 관찰된다. Paris Boulevard 사진 0에서는 B의 우회전에서 도로 경계와 원경 건물이 더 흐트러졌고, 깊이 AbsRel이 8.63%에서 27.90%로 높아졌다. Times Square 사진 0의 B는 왼쪽 건물 접합부에 색 번짐이 늘고 오른쪽의 차량 윤곽이 더 흐려졌다. 복귀 오차는 26.44%에서 33.07%로 올랐다. [Paris 카메라](results/prefix-ab/dev/paris-boulevard-photo-0/matched-views.jpg) · [Times Square 접합부](results/prefix-ab/dev/times-square-photo-0/blend-details.jpg)

| 개발 입력 | 복귀 AbsRel A → B | 좌회전·우회전·복귀 | 파노라마 접합부 | 원본 |
| --- | ---: | --- | --- | --- |
| Paris Boulevard 사진 0 | 4.34% → 14.36% | [같은 카메라](results/prefix-ab/dev/paris-boulevard-photo-0/matched-views.jpg) | [확대](results/prefix-ab/dev/paris-boulevard-photo-0/blend-details.jpg) | [JSON](results/prefix-ab/dev/paris-boulevard-photo-0/measurements.json) |
| Paris Boulevard 사진 1 | 9.74% → 14.14% | [같은 카메라](results/prefix-ab/dev/paris-boulevard-photo-1/matched-views.jpg) | [확대](results/prefix-ab/dev/paris-boulevard-photo-1/blend-details.jpg) | [JSON](results/prefix-ab/dev/paris-boulevard-photo-1/measurements.json) |
| Paris Boulevard 회화 0 | 8.39% → 9.25% | [같은 카메라](results/prefix-ab/dev/paris-boulevard-painted-0/matched-views.jpg) | [확대](results/prefix-ab/dev/paris-boulevard-painted-0/blend-details.jpg) | [JSON](results/prefix-ab/dev/paris-boulevard-painted-0/measurements.json) |
| Paris Boulevard 회화 1 | 5.13% → 5.66% | [같은 카메라](results/prefix-ab/dev/paris-boulevard-painted-1/matched-views.jpg) | [확대](results/prefix-ab/dev/paris-boulevard-painted-1/blend-details.jpg) | [JSON](results/prefix-ab/dev/paris-boulevard-painted-1/measurements.json) |
| Times Square 사진 0 | 26.44% → 33.07% | [같은 카메라](results/prefix-ab/dev/times-square-photo-0/matched-views.jpg) | [확대](results/prefix-ab/dev/times-square-photo-0/blend-details.jpg) | [JSON](results/prefix-ab/dev/times-square-photo-0/measurements.json) |
| Times Square 사진 1 | 2.12% → 3.73% | [같은 카메라](results/prefix-ab/dev/times-square-photo-1/matched-views.jpg) | [확대](results/prefix-ab/dev/times-square-photo-1/blend-details.jpg) | [JSON](results/prefix-ab/dev/times-square-photo-1/measurements.json) |
| Times Square 회화 0 | 5.10% → 9.66% | [같은 카메라](results/prefix-ab/dev/times-square-painted-0/matched-views.jpg) | [확대](results/prefix-ab/dev/times-square-painted-0/blend-details.jpg) | [JSON](results/prefix-ab/dev/times-square-painted-0/measurements.json) |
| Times Square 회화 1 | 9.96% → 17.16% | [같은 카메라](results/prefix-ab/dev/times-square-painted-1/matched-views.jpg) | [확대](results/prefix-ab/dev/times-square-painted-1/blend-details.jpg) | [JSON](results/prefix-ab/dev/times-square-painted-1/measurements.json) |

**시간과 판정.** B의 파노라마 구간은 평균 0.26초 빨랐다. 앵커부터 내보내기까지는 B가 평균 0.67초, 짝별 중앙값으로 1.03초 더 걸렸다. B가 빨랐던 경우는 16쌍 중 5쌍이었다. 추론 피크 VRAM은 A 16.23 GiB, B 16.25 GiB였다. 첫 실행에서 개발 입력의 뷰어 제목이 빠져 내보내기가 실패했으며, 표시용 제목을 보완해 다시 실행했다. 정상 완료 32회의 생성 구간은 21분 6초, 점검·훈련·재시도·집계를 포함한 전체 경과는 36분 39초였다. 이번 설정에서는 기존 4스텝이 재현 품질과 평균 전체 시간에서 앞섰다. [구간별 시간과 재실행 기록](results/prefix-ab/timing.json)

### 0→12 KCLOUD 재현

[3·4차 KCLOUD 재현](#34차-kcloud-재현)의 CUDA 환경과 캐시·도착점 LoRA를 사용한다. 아래의 **previous**는 기존 실행 디렉터리, **batch**는 이번 출력 디렉터리다. 두 모델은 허용 SDXL Base와 DA2 Metric Outdoor Small이다.

```bash
export PYTHONPATH="$study:$submission:$submission/src:${PYTHONPATH:-}"
endpoint="$previous/train/endpoint/adapter.safetensors"
prefix="$batch/train/prefix/adapter.safetensors"
verify=(--source "$submission" --sdxl "$sdxl" --cache "$previous/cache"
        --manifest "$study/distillation_inputs.json" --endpoint "$endpoint")
"$python" -u "$bootstrap" "$study/verify_prefix.py" "${verify[@]}" \
    --prefix "$endpoint" --output "$batch/preflight/initial"
"$python" -u "$bootstrap" "$study/train_distillation.py" --cache "$previous/cache" --sdxl "$sdxl" \
    --output "$batch/train/prefix" --objective prefix --updates 100 --memory joint --initialize-adapter "$endpoint"
"$python" -u "$bootstrap" "$study/verify_prefix.py" "${verify[@]}" \
    --prefix "$prefix" --output "$batch/preflight/trained"
"$python" -u "$study/run_prefix_study.py" --source "$submission" --sdxl "$sdxl" --depth "$depth" \
    --cuda-bootstrap "$bootstrap" --cache "$previous/cache" --manifest "$study/distillation_inputs.json" \
    --endpoint "$endpoint" --prefix "$prefix" --batch "$batch"
"$python" -u "$bootstrap" "$study/compare_prefix.py" --source "$submission" --depth "$depth" \
    --cache "$previous/cache" --batch "$batch" --output "$batch/evidence"
```

원본 실행 및 가중치·파노라마·3DGS·투어는 KCLOUD의 **/root/creativegen-fast-gen.keAeG6/da2-prefix-ab.c7p7EZ**에 보존한다. [사전 검증](verify_prefix.py) · [학습](train_distillation.py) · [전체 경로 실행](run_prefix_study.py) · [평가와 화면](compare_prefix.py)

## 0→12 앞 구간의 오차 전달 손실 검토안

2026-12-03 설계 검토. **같은 3스텝 예산에서, 학생의 중간 상태 오차 중 후반 두 스텝을 거쳐 남는 부분을 직접 감독하면 19스텝 장면의 접합부와 복귀를 더 잘 재현할 수 있는가?** 부가 질문은 동일 후반기 안에서 오차 전달을 억제할 때와 19스텝의 실제 종점으로 보정할 때 결과가 어떻게 다른가다.

기존 B는 편집 latent의 \(S_{12}\)와 \(T_{12}\)를 비교하는 MSE만 사용했다. 개발 8개에서 A보다 \(T_{12}\) 정규화 RMSE(0.1566 → 0.1928)와 복귀 깊이 AbsRel(8.90% → 13.38%)이 높았다. 같은 교사 \(T_{12}\)를 넣은 진단에서는 후반 출력이 A/B에서 일치했고, 교체 진단의 복귀 평균 오차는 0.70%였다. 두 실측은 앞 구간에 감독을 추가할 근거다. 이 비교만으로 MSE가 원인인지, 긴 구간 압축·학습량·장면 일반화가 각각 얼마나 작용했는지는 알 수 없다. [A/B 수치와 화면](#피드포워드-kcloud-실측) · [교사 latent 교체 진단](#4차-보완-개발-장면의-교사-latent-교체) · [현재 도착점 손실](train_distillation.py#L106)

### 보조 손실과 대조군

\(T_i\)는 팀 입력으로 허용 SDXL Base를 실행한 19스텝 참조의 상태다. \(S=S_{12}(\theta)\)는 학생의 \(0\to12\) 출력이다. 고정 후반기 \(F=E_{17\to19}\circ E_{12\to17}\)에는 실제 추론과 같은 Euler 업데이트, 후반 LoRA, crop 융합과 매 스텝 보호 영역 복원을 포함한다. \(\operatorname{sg}\)는 타깃의 미분을 끊고, \(\ell_M(a,b)=\|M\odot(a-b)\|_2^2/(4\sum M)\)는 실제 편집 영역 \(M\)에 대한 평균 제곱 오차다. 학습용 \(Q=F(T_{12})\)는 같은 캐시 입력과 고정 후반 가중치로 한 번 계산한다.

| 조건 | 학습 손실 | 검증하려는 효과 |
| --- | --- | --- |
| C0 도착점 | \(L_{12}=\ell_M(S,T_{12})\) | B를 같은 횟수만큼 더 학습한 효과 |
| C1 오차 전달 | \(L_{12}+\lambda_p\,\ell_M(F(S),\operatorname{sg}[Q])\) | 같은 후반을 거친 출력 차이를 줄이는 효과 |
| C2 최종 보정 | \(L_{12}+\lambda_f\,\ell_M(F(S),\operatorname{sg}[T_{19}])\) | 19스텝 실제 종점에서 오차를 줄이는 효과 |

**C1에서는 후반기가 민감한 오차 방향이 더 강한 감독을 받는다.** \(e=S-T_{12}\)가 작을 때 \(F(T_{12}+e)-F(T_{12})\approx J_F(T_{12})e\)이므로 \(T_{12}\)에서 크기가 같은 오차라도 후반 출력에 더 크게 남으면 더 크게 벌점을 받는다. 두 경로에 같은 \(F\)를 적용하기 때문에 \(S=T_{12}\)에서 두 항이 함께 0이 된다. **C2에는 후반 두 스텝 자체의 근사 오차 \(F(T_{12})-T_{19}\)도 들어간다.** 그 오차까지 앞 구간에서 일부 상쇄할 수 있으며, 이 경우 \(T_{12}\)를 맞추는 방향과 충돌할 수 있다. 두 보조 항을 각각 비교하고, 학습 전 \(Q\)와 \(T_{19}\)의 차이 및 두 손실의 그래디언트 방향을 기록한다. [학생 궤적을 감독하는 PDD](https://arxiv.org/html/2607.26004#S3) · [디노이징을 미분하는 DRaFT](https://arxiv.org/html/2309.17400)

### 가중치와 KCLOUD 점검 설계

- 세 조건은 B 100업데이트 모델에서 출발하고 AdamW 상태, 학습 예제 순서, microbatch 1, 누적 4, 학습률 \(10^{-4}\), 추가 50업데이트를 공유한다. 기존 B 체크포인트의 옵티마이저 상태 복원을 확인하고, 어댑터만 남은 경우 세 조건 모두 같은 새 상태로 시작한다. A 4스텝, \(0\to12\) 전용 업데이트 전의 B, 기존 B 100업데이트 모델도 학습량과 압축 효과를 해석할 참조로 기록한다. 후보 세 조건의 추론은 공통 3스텝으로 파노라마/전체 U-Net 호출이 6/39회다. [체크포인트 저장](train_distillation.py#L184) · [기존 실행과 가중치 이력](results/prefix-ab/training.json)
- 잠근 학습 샘플 8개(네 학습 계열에서 사전 지정한 두 개씩)에서 초기 앞 구간 파라미터의 그래디언트 노름 중앙값을 잰다. 후보 보조 항마다 \(\lambda_i=0.25\,\mathrm{med}\|\nabla_\theta L_{12}\|_2/(\mathrm{med}\|\nabla_\theta L_i\|_2+\epsilon)\)로 시작하고 이후 고정한다. 25%는 검토용 초기 비율이다. 원시 loss, 가중 전후 노름, 그래디언트 코사인과 클리핑 비율을 함께 기록해 보조 항이 사실상 0인지 또는 \(L_{12}\)와 지속적으로 충돌하는지 확인한다. 비유한값과 0에 가까운 보조 기울기는 가중치로 증폭하기 전에 확인한다. [그래디언트 크기를 이용한 GradNorm](https://proceedings.mlr.press/v80/chen18a.html) · [그래디언트 충돌을 다룬 PCGrad](https://arxiv.org/abs/2001.06782)
- \(F\)의 가중치를 고정하고 두 업데이트를 지나 \(S_{12}\)까지 역전파한다. 배포 순전파와의 일치는 미분 가능한 공유 crop 코드에서 확인한다. 기존 VRAM 예산 20 GB 안에서 실행하도록, 필요하면 \(S_{12}\)를 입력 leaf로 두고 \(g=\partial L_i/\partial S_{12}\)를 고정 후반에서 먼저 계산한다. 이어 학생 앞 구간을 같은 상태로 재계산해 \(L_{12}+\lambda_i\langle S_{12},\operatorname{sg}(g)\rangle\)로 역전파한다. 후반과 앞 구간의 어댑터를 각각의 forward·backward 동안 고정해 체크포인팅 재계산에도 같은 가중치가 쓰이게 한다. 이는 체인룰의 입력 그래디언트를 분리 계산하는 방식이다. 첫 1·10업데이트에서 고정 가중치·보호 픽셀·순전파 일치, 유한 그래디언트, VRAM, 경과 시간과 호출을 확인한다. 세 조건의 학습 비용도 집계한다. [공유 예측과 보호 복원](train_distillation.py#L35) · [훈련 중 역전파와 체크포인팅](https://arxiv.org/html/2310.03739v2)

### 데이터 분할과 판정

| 구분 | 사용 범위 |
| --- | --- |
| **학습 32개** | 놀이공원·아를 광장·옥스퍼드 중정·프로방스 들판의 네 계열. 손실, 가중치 산정, 업데이트에 사용한다. \(Q\) 학습 캐시는 이 분할에서만 만든다. |
| **개발 8개** | Paris Boulevard와 Times Square의 두 계열. 0·25·50업데이트에서 고정 지표를 비교하고 체크포인트와 조건을 선택한다. 이미 12 지점과 \(0\to12\) 설계의 판단에 사용한 입력이다. |
| **최종 평가 후보** | 기존 장면의 재현 비교는 유지하고, 일반화 판정용으로는 팀이 만든 새 장면 계열·프롬프트·시드·카메라를 학습 전에 별도 매니페스트로 잠근다. 후보와 판정 규칙을 확정한 뒤 이 분할을 한 번 평가한다. |

현재 학습/개발 매니페스트를 대조했을 때 계열 ID, 예제 ID, 앵커 시드, 확장 시드, 정규화한 프롬프트 쌍의 정확 일치 항목은 없었다. Indigo Lane과 Tea Terraces는 2차 sigma 격자 선택에 쓰였고, Meadow까지 포함한 세 장면은 이후 최종 비교에 이미 사용했다. 새 분할은 장면 원본·프롬프트 계보 단위로 먼저 나눈다. 같은 장면에서 만든 crop, 카메라 시점, 시드·스타일 변형을 한 분할에 묶고, 원본·파생 ID와 캐시 해시를 남긴다. 교사 상태는 학습 타깃 또는 평가 참조로 관리한다. 후보를 추론하는 입력은 팀 프롬프트·시드와 그 실행에서 만든 앵커·가이드·마스크·노이즈다. [팀 입력 매니페스트](distillation_inputs.json) · [2차 선택 기록](results/schedule-ablation/probe/selection.json) · [후속 장면별 비교](results/lcm-revision/final/summary.json) · [비독립 샘플 분할과 누수](https://arxiv.org/html/2207.07048) · [모델 선택과 개발 세트 과적합](https://www.jmlr.org/papers/v11/cawley10a.html) · [CreativeGen 입력과 자체 가속 규정](https://generative-models.kaist.ac.kr/creativegen/#faq)

**과적합 판정.** 0·25·50업데이트에서 전체 학습과 개발을 동일한 \(T_{12}\)·\(T_{19}\) 지표로 평가한다. 기존 B100의 개발 loss는 한 시점만 있다. 32개에서 100업데이트 × 4개로 400번 예제가 제시됐지만, 그 횟수와 학습 미니배치 loss만으로 개발 과적합을 확인할 수는 없다. 동일 지표에서 학습과 개발의 변화가 갈리는지, 두 개발 계열에 개선이 모두 나타나는지 본다. [B100 학습 및 개발 기록](results/prefix-ab/training.json)

**품질과 가속 판정.** 개발에서 가장 큰 복귀 깊이 AbsRel이 낮은 후보를 우선하고, 동률이면 평균 복귀 오차와 접합 띠 RGB 기울기 MAE 순서로 결정한다. 편집 영역 PSNR도 함께 보고한다. 19스텝 참조와 같은 좌회전·우회전·복귀 카메라에서 후보 간 공통 안정 깊이 픽셀의 오차와 그 유효 면적을 비교한다. 97프레임의 최소 커버리지와 공통 영역 면적을 비교해, 더 적은 면적에서만 측정한 오차 감소는 구분한다. C0 대비 개선과 장면별 **복귀 깊이 5% 성능 기준** 통과를 별도로 판정한다. 접합부 확대와 같은 카메라 비교 화면을 예제별로 저장하고, 시드와 계열을 분석 단위로 삼는다. 품질을 확인한 후보는 A와 12스텝 무학습 대조에 같은 입력의 교차 순서로 실행해 전체 벽시계 시간과 파노라마 CUDA 시간을 잰다. 이전 B에서 파노라마는 0.26초 빨라졌고 전체 생성은 0.67초 길었다. [동일 카메라·커버리지 평가](compare_prefix.py#L89) · [기존 전체 시간 기록](results/prefix-ab/timing.json)

**다음 손실의 조건.** 후반 오차가 내려가고 합성 경계에 어긋남이 남으면 먼저 선택된 손실에 RGB 경계 항 하나를 추가한다. 기존 23px 혼합 띠를 실제대로 적용한 학생·교사의 합성 RGB에서, 띠에 닿는 가로·세로 픽셀 쌍의 **부호 있는 RGB 차분**을 맞춘다. 건물 모서리와 명암 변화가 교사와 같은 방향으로 이어지는지 감독한다. [기존 5차 경계 항 설계](#5차-4스텝-접합부-감독) · [TurboFill의 보존 영역 감독](https://arxiv.org/html/2504.00996#S4.SS2) · [Gradient Difference Loss](https://arxiv.org/abs/1511.05440)

이 첫 비교에서는 같은 오차 함수를 써서 감독 위치의 효과를 분리한다. Pseudo-Huber는 기존 LCM 비교에서 관측한 개선을 이번 Euler 앞 구간에도 재현하는지 확인할 후속 단일 변수다. [LCM의 실제 손실 비교](#4차-보완-최종-실측) · [이미지 복원에서 손실 함수 비교](https://arxiv.org/abs/1511.08861)

### 설계에 참고한 선행 연구

| 연구 계열 | 가져온 근거와 적용 범위 |
| --- | --- |
| 스텝 압축과 같은 시드의 교사 재현 | Progressive Distillation은 결정론적 교사의 복수 업데이트를 한 번에 학습한다. DMD는 분포 정합에 같은 노이즈로 짝지은 출력의 LPIPS 회귀를 사용했다. DMD2는 자체 분포 정합에서 그 회귀를 제거하고 다단계 학습에서 학생 상태를 재현했다. 이번 실험의 같은 입력 단위 비교와 실제 추론 상태 사용에 각각 근거를 준다. [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [DMD](https://arxiv.org/html/2311.18828) · [DMD2](https://arxiv.org/html/2405.14867) |
| 학생이 실제로 방문하는 상태 | PDD와 PTD는 학생의 구간 내부 상태에서 교사 방향을 질의한다. SMD도 학생 상태에서 교사 방향을 평가한다. FlowMap-OPD는 학생 상태에서 국소 속도와 장거리 상태 정합을 분리해 비교했다. 이 비교의 보조 타깃은 고정된 후반을 통과한 뒤의 상태이며, 입력은 학생 \(S_{12}\)다. [PDD](https://arxiv.org/html/2607.26004#S3) · [PTD](https://arxiv.org/html/2610.11498v1#S3.SS3) · [SMD](https://arxiv.org/abs/2610.18472) · [FlowMap-OPD](https://arxiv.org/html/2609.37851) |
| 디노이징 이후 손실의 역전파 | DRaFT와 AlignProp은 생성 결과의 신호를 디노이징을 거쳐 역전파하고 메모리 제약을 다룬다. 여기에는 고정된 두 Euler 업데이트를 통한 입력 그래디언트를 적용한다. [DRaFT](https://arxiv.org/html/2309.17400) · [AlignProp](https://arxiv.org/html/2310.03739v2) |
| 편집과 파노라마의 지역 감독 | TurboFill은 배경 보존을 위한 영역 감독을 사용한다. SyncDiffusion은 겹치는 파노라마 패치의 디노이즈 예측에 지각 일관성 신호를 적용한다. 여기서는 두 crop이 이미 합쳐진 파노라마에서 앵커 혼합부의 차분을 비교한다. [TurboFill](https://arxiv.org/html/2504.00996#S4.SS2) · [SyncDiffusion](https://arxiv.org/abs/2306.05178) |

### 오차 전달 손실 KCLOUD 실측

#### 평가 잠금과 수치 검증

학습 시작 전에 `rollout_holdout.json`을 커밋 **75139b8**에서 고정했다. 새 평가 입력은 보트 수리장, 사암 협곡, 목조 열차 차고, 유리 온실의 네 계열에서 사진풍과 회화풍 각각 하나씩 총 8개다. 팀용 텍스트·시드와 같은 제출 카메라 경로를 기록했다. 이 장면들은 잠금 상태이며 아래 평가는 기존 Paris·Times Square 개발 8개에 한정한다. B 100회의 rank-4 앞 구간 어댑터 및 AdamW·스케일러를 복원했고, C0·C1·C2의 후반 가중치는 기존 500회 도착점 LoRA로 공통이다. [잠근 평가 입력](rollout_holdout.json) · [초기 분할별 오차](results/prefix-rollout/initial-evaluation.json)

앞·후반을 별도로 대조했을 때 같은 입력·가중치의 U-Net 출력은 일치했다. 마스크와 \(\sigma\)가 같아도 Euler의 CPU 스칼라 나눗셈을 CUDA 스칼라로 계산한 시도에서는 \(S_{12}\)의 최대 \(1.91\times10^{-6}\) 차이가 다음 반정밀도 입력을 바꿔 \(S_{19}\)에서 0.01844까지 커졌다. 기존 Euler의 스칼라 위치와 연산 순서를 맞춘 뒤 세 지점 \(12,17,19\) 모두 최대 절대차가 0이고 보호 RGB 코어도 일치했다. 확인에 쓴 입력은 학습 분할의 amusement-park-photo-0이다. 실행 코드 커밋은 **178f934**다. [수정 전 수치 대조](results/prefix-rollout/parity-before-cpu-sigma.json) · [수정 후 수치 대조와 코드 출처](results/prefix-rollout/calibration.json) · [미분 가능한 Euler 업데이트](train_rollout.py#L33)

#### 첫 1·10회 업데이트

네 학습 계열의 사진풍과 회화풍 첫 입력 8개로 가중치를 고정했다. C1은 \(\lambda_p=0.07213\), C2는 \(\lambda_f=0.07519\)를 사용했다. \(F(T_{12})\)와 \(T_{19}\)의 학습 32개 평균 편집 latent MSE는 0.00218이어서 두 보조 타깃이 실제로 달랐다. 아래 그래디언트는 각 업데이트에서 학습 예제 네 개를 누적하고 스케일러 배수를 제거한 값이다. 보조 노름은 원래 값과 가중치를 곱한 값을 함께 표시했다. VRAM은 장치 사용량의 샘플링 피크다. [캘리브레이션 원본](results/prefix-rollout/calibration.json) · [파일럿 원본](results/prefix-rollout/pilot-summary.json)

| 조건·추가 회차 | \(L_{12}\) | 보조 MSE | \(\|\nabla L_{12}\|\) | 보조 노름 원시 → 가중 | 코사인 | 피크 GiB | 초 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · 1 | 0.01386 | — | 0.07333 | — | — | 9.15 | 7.56 |
| C0 · 10 | 0.01250 | — | 0.03151 | — | — | 9.15 | 6.81 |
| C1 · 1 | 0.01386 | 0.02831 | 0.07331 | 0.23480 → 0.01694 | +0.619 | 11.12 | 24.87 |
| C1 · 10 | 0.01252 | 0.02580 | 0.03799 | 0.17970 → 0.01296 | +0.208 | 11.12 | 24.88 |
| C2 · 1 | 0.01386 | 0.03059 | 0.07332 | 0.22511 → 0.01693 | +0.612 | 11.12 | 22.87 |
| C2 · 10 | 0.01253 | 0.02837 | 0.03868 | 0.17499 → 0.01316 | +0.233 | 11.12 | 24.26 |

세 조건 모두 같은 예제를 같은 순서로 사용했다. 10회까지 손실과 그래디언트가 유한했고, C1·C2의 재계산된 앞 구간 출력은 순전파와 일치했다. C1·C2에서 가중 보조 항의 그래디언트는 1회차 도착점 항의 약 23%, 10회차 약 34%였으며 해당 두 시점의 코사인은 양수였다. 파일럿 최적화 시간은 C0 71.7초, C1 201.3초, C2 202.1초였다.

#### 50회 학습과 개발 latent

파일럿 체크포인트에서 이어 세 조건 모두 50회 업데이트를 완료했다. 배치 순서 50개가 조건 간 일치했고 그래디언트 클리핑은 발생하지 않았다. 아래는 전 학습 32개와 개발 8개에서 같은 편집 마스크를 적용한 MSE다.

| 조건 | 추가 업데이트 | 학습 \(T_{12}\) | 개발 \(T_{12}\) | 학습 \(T_{19}\) | 개발 \(T_{19}\) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공통 B100 시작 | 0 | 0.013262 | 0.042137 | 0.029213 | 0.070136 |
| C0 | 25 | 0.012312 | 0.042820 | 0.027546 | 0.070637 |
| C0 | 50 | 0.011520 | 0.043201 | 0.026125 | 0.070993 |
| C1 | 25 | 0.012291 | 0.042843 | 0.027254 | 0.070604 |
| C1 | 50 | 0.011915 | 0.041647 | 0.026093 | 0.068978 |
| C2 | 25 | 0.012319 | 0.042877 | 0.027286 | 0.070641 |
| C2 | 50 | 0.012000 | 0.041665 | 0.026121 | 0.069006 |

C0는 학습 오차가 내려가는 동안 개발 오차가 올라갔다. 50회에서 C1과 C2의 개발 종점 MSE는 C0보다 각각 2.8%, 2.8% 작았다. C1과 C2의 차이는 0.000028였다. 모델 초기화·평가를 제외하고 50회 최적화에 C0 5분 56초, C1 15분 57초, C2 15분 51초가 걸렸다. [C0 업데이트 원본](results/prefix-rollout/c0-training.json) · [C1 업데이트 원본](results/prefix-rollout/c1-training.json) · [C2 업데이트 원본](results/prefix-rollout/c2-training.json)

#### 개발 8개 전체 경로 비교

각 입력에서 세 조건의 실행 순서를 교대해 두 번씩, 총 48회 생성했다. 앵커·가이드·보호 마스크·시작 노이즈·첫 crop 입력과 \([0,12,17,19]\) 격자를 대조했다. 같은 조건의 두 반복에서 파노라마·3DGS·\(S_{12}\) 해시가 일치했다. 전체 시간은 앵커부터 깊이 추정과 3DGS 반영, 97프레임 경로 렌더와 투어·뷰어 내보내기 완료까지다. 아래 복귀 오차는 19스텝 3DGS 렌더 대비다. [개발 집계](results/prefix-rollout/summary.json) · [실행 순서와 어댑터 해시](results/prefix-rollout/inference-index.json)

| 지표 | C0 도착점 | C1 오차 전달 | C2 최종 보정 |
| --- | ---: | ---: | ---: |
| 편집 latent 12 정규화 RMSE ↓ | 0.1947 | 0.1915 | 0.1916 |
| 편집 영역 PSNR ↑ | 23.78 | 23.95 | 23.96 |
| 파노라마 접합부 기울기 MAE ↓ | 2.26 | 2.25 | 2.24 |
| 좌회전 평균 깊이 AbsRel ↓ | 14.10% | 15.02% | 15.24% |
| 우회전 평균 깊이 AbsRel ↓ | 15.04% | 15.16% | 15.08% |
| 복귀 평균 깊이 AbsRel ↓ | 13.27% | 13.48% | 13.47% |
| 복귀 최악 깊이 AbsRel ↓ | 34.77% | 37.64% | 38.33% |
| 동일 안정 픽셀에서의 복귀 평균 AbsRel ↓ | 13.23% | 13.46% | 13.45% |
| 복귀 5% 성능 기준 통과 ↑ | 1/8 | 2/8 | 2/8 |
| 97프레임 최소 커버리지 ↑ | 95.72% | 97.25% | 97.30% |
| 파노라마 / 전체 U-Net 호출 | 6 / 39 | 6 / 39 | 6 / 39 |
| 파노라마 CUDA 평균 시간 | 1.60초 | 1.61초 | 1.61초 |
| 전체 생성 평균 시간 | 39.61초 | 39.86초 | 39.81초 |
| 전체 생성 중앙값 | 39.68초 | 39.91초 | 39.45초 |

| 개발 입력 | 복귀 AbsRel C0 / C1 / C2 | 접합 기울기 MAE C0 / C1 / C2 | 같은 카메라 | 접합 확대 | 원본 |
| --- | ---: | ---: | --- | --- | --- |
| paris-boulevard-photo-0 | 14.25% / 12.57% / 12.58% | 3.56 / 3.56 / 3.55 | [좌·우·복귀](results/prefix-rollout/paris-boulevard-photo-0/matched-views.jpg) | [접합부](results/prefix-rollout/paris-boulevard-photo-0/blend-details.jpg) | [JSON](results/prefix-rollout/paris-boulevard-photo-0/measurements.json) |
| paris-boulevard-photo-1 | 15.35% / 14.95% / 14.52% | 3.26 / 3.26 / 3.22 | [좌·우·복귀](results/prefix-rollout/paris-boulevard-photo-1/matched-views.jpg) | [접합부](results/prefix-rollout/paris-boulevard-photo-1/blend-details.jpg) | [JSON](results/prefix-rollout/paris-boulevard-photo-1/measurements.json) |
| paris-boulevard-painted-0 | 8.39% / 9.16% / 9.01% | 1.90 / 1.89 / 1.89 | [좌·우·복귀](results/prefix-rollout/paris-boulevard-painted-0/matched-views.jpg) | [접합부](results/prefix-rollout/paris-boulevard-painted-0/blend-details.jpg) | [JSON](results/prefix-rollout/paris-boulevard-painted-0/measurements.json) |
| paris-boulevard-painted-1 | 5.03% / 4.58% / 4.54% | 1.84 / 1.83 / 1.81 | [좌·우·복귀](results/prefix-rollout/paris-boulevard-painted-1/matched-views.jpg) | [접합부](results/prefix-rollout/paris-boulevard-painted-1/blend-details.jpg) | [JSON](results/prefix-rollout/paris-boulevard-painted-1/measurements.json) |
| times-square-photo-0 | 34.77% / 37.64% / 38.33% | 1.63 / 1.61 / 1.60 | [좌·우·복귀](results/prefix-rollout/times-square-photo-0/matched-views.jpg) | [접합부](results/prefix-rollout/times-square-photo-0/blend-details.jpg) | [JSON](results/prefix-rollout/times-square-photo-0/measurements.json) |
| times-square-photo-1 | 3.91% / 4.02% / 4.16% | 1.83 / 1.81 / 1.80 | [좌·우·복귀](results/prefix-rollout/times-square-photo-1/matched-views.jpg) | [접합부](results/prefix-rollout/times-square-photo-1/blend-details.jpg) | [JSON](results/prefix-rollout/times-square-photo-1/measurements.json) |
| times-square-painted-0 | 9.54% / 11.10% / 11.11% | 1.77 / 1.75 / 1.76 | [좌·우·복귀](results/prefix-rollout/times-square-painted-0/matched-views.jpg) | [접합부](results/prefix-rollout/times-square-painted-0/blend-details.jpg) | [JSON](results/prefix-rollout/times-square-painted-0/measurements.json) |
| times-square-painted-1 | 14.90% / 13.84% / 13.53% | 2.32 / 2.32 / 2.31 | [좌·우·복귀](results/prefix-rollout/times-square-painted-1/matched-views.jpg) | [접합부](results/prefix-rollout/times-square-painted-1/blend-details.jpg) | [JSON](results/prefix-rollout/times-square-painted-1/measurements.json) |

**공통 영역과 접합부.** 평균 복귀 깊이 AbsRel은 C0 13.27%, C1 13.48%, C2 13.47%였다. 세 조건과 교사가 함께 지지하는 픽셀(복귀 평균 면적 94.81%)에 한정해도 13.23%, 13.46%, 13.45%로 순서가 같았다. C1·C2는 편집 PSNR과 접합 기울기 MAE가 소폭 좋아졌고, 경로의 최저 커버리지는 각각 1.54%p와 1.58%p 높았다. 복귀 오차는 두 조건 모두 C0 대비 8개 중 4개에서 개선됐다. 장면별 5% 성능 기준 통과는 C0 1/8, C1·C2 2/8이었다. 최악 복귀를 우선하는 개발 규칙에서는 **C0가 앞섰다**. [공통 지원 영역과 커버리지 원본](results/prefix-rollout/summary.json)

**화면에서 본 차이.** Paris Boulevard 사진 0에서는 C1·C2의 복귀 오차가 14.25%에서 약 12.6%로 줄고 경로 커버리지가 늘었다. 우회전 화면 오른쪽의 원경과 도로 경계에는 세 조건 모두 뭉개짐이 남았다. Times Square 사진 0에서는 합성 파노라마 오른쪽 차량·건물 경계의 번짐이 세 조건에 남았다. 이 입력의 접합 기울기 MAE는 1.63 → 1.61 / 1.60으로 조금 내려갔고, 복귀 오차는 34.77% → 37.64% / 38.33%로 올라갔다. Times Square 회화 0의 우회전에서도 세 조건의 오른쪽 차량 윤곽이 19스텝보다 흐릿했다. [Paris 좌우·복귀](results/prefix-rollout/paris-boulevard-photo-0/matched-views.jpg) · [Times Square 사진 접합부](results/prefix-rollout/times-square-photo-0/blend-details.jpg) · [Times Square 사진 좌우·복귀](results/prefix-rollout/times-square-photo-0/matched-views.jpg) · [Times Square 회화 좌우·복귀](results/prefix-rollout/times-square-painted-0/matched-views.jpg)

**속도.** 순서를 바꾼 같은 입력 16쌍에서 C1·C2의 전체 시간은 C0보다 평균 0.26초·0.20초 길었고, 각각 8쌍에서 C0보다 빨랐다. 파노라마 U-Net 횟수와 전체 U-Net 횟수는 세 조건 모두 6회와 39회다. 추가 최적화 시간은 보조 손실 조건이 C0의 약 2.7배였다. 48회 전체 생성은 31분 56초, 최종 비교 및 화면 출력은 39초였다. [짝별 차이](results/prefix-rollout/summary.json) · [실행 시각](results/prefix-rollout/timing.json)

**연구 질문의 판정.** 이 개발 분할에서는 후반 보조 손실의 이득이 종점 latent 오차와 파노라마 경계 지표에 나타났고, 복귀 깊이의 평균·최악 개선으로는 이어지지 않았다. C1·C2의 종점 손실과 출력 지표 차이는 작았다. 다음 평가를 위한 새 장면 8개는 잠금 상태다. [분할 및 선택 이력](rollout_holdout.json)

#### 오차 전달 손실 KCLOUD 재현

서버 원본은 **/root/creativegen-fast-gen.keAeG6/da2-rollout.Mbllvf**에 있다. 기존 실행 루트의 `runtime.sh` 아래 새 실험 디렉터리에 코드 커밋 **178f934**의 이 폴더에서 `run_rollout_kcloud.sh`, `train_rollout.py`, `run_prefix_study.py`, `run_rollout_development.py`, `compare_prefix.py`, `compare_rollout.py`, `rollout_holdout.json`을 복사한다. [기존 KCLOUD 재현](#34차-kcloud-재현)의 교사 캐시·500회 도착점 LoRA와 [B100 체크포인트](#012-kcloud-재현)를 재사용한다. 새 디렉터리에서 세 단계 순서대로 호출하며, 파일럿 수치 확인 뒤 두 번째 단계로 넘어간다.

```bash
bash run_rollout_kcloud.sh pilot
bash run_rollout_kcloud.sh train
bash run_rollout_kcloud.sh evaluate
```

어댑터·옵티마이저 상태와 각 생성의 world.npz, 투어와 로그는 원본 서버 디렉터리에 보존한다. 브랜치에는 학습·실행 코드, 잠근 매니페스트, 장면별 화면과 JSON을 넣었다.

## 0→12 중간 상태의 접합부와 확장부 교체 진단안

2026-12-03 설계 검토. **3스텝 앞 구간에서 놓친 구조는 접합부를 제한적으로 복원해도 돌아오는가?** 기존 4스텝 개발 진단에서 \(T_{12}\)를 넣고 같은 후반을 이어갔을 때 복귀 깊이 오차가 8.90%에서 0.70%로 줄었고, Times Square의 오른쪽 차량과 건물 모서리가 19스텝에 가까워졌다. 저장된 A 4스텝과 C0·C1·C2 3스텝에서 장면마다 복귀 오차가 가장 낮은 값을 골라도 5% 성능 기준을 통과한 입력은 8개 중 3개였다. 그래서 우선 품질 회복에 필요한 영역을 진단한다. 과제 시연 후보는 기존 세 제출 장면에서 5% 성능 기준을 통과한 12스텝이다. [교사 교체 진단](#4차-보완-개발-장면의-교사-latent-교체) · [4스텝 A 대응 결과](#피드포워드-kcloud-실측) · [3스텝 대조 결과](#개발-8개-전체-경로-비교) · [12스텝 고정 결과](#전체-파이프라인-결과)

**실험 입력.** Paris Boulevard 사진 0과 Times Square 사진 0을 고정한다. C0 50회의 저장된 \(S_{12}\), 같은 시드의 19스텝 캐시 \(T_{12}\), 같은 후반 \(12\to17\to19\), DA2와 3DGS 카메라 경로를 사용한다. 폭 23px의 실제 RGB 혼합 띠 중 앵커 좌우 변에 속하는 픽셀을 기존 VAE 격자로 내리고 편집 latent 마스크 \(M\)과 교차해 접합부 후보를 만든다. 같은 행의 셀을 좌우 각각 앵커에서 바깥으로 128px(16 latent 셀) 옮겨 확장부 후보를 얻는다. 옮기기 전후 모두 편집 가능한 쌍을 사용해 좌우 각각에서 셀 수와 모양을 맞춘다. 실제 교체 영역과 각 영역의 교체 전 latent 오차도 남긴다. [제출 RGB 혼합](../../synchronized_scene.py#L180) · [기존 교사 상태 교체 코드](diagnose_latent_cut.py#L36)

| 조건 | \(S_{12}\)에서 \(T_{12}\)로 바꾸는 위치 |
| --- | --- |
| C0 대조 | 원래의 C0 예측을 그대로 사용 |
| 접합부 | 좌우 앵커 혼합 띠와 겹치는 편집 셀 |
| 같은 면적의 확장부 | 위와 같은 모양과 면적의 바깥 편집 셀 |
| 전체 교체 참조 | 편집 마스크의 모든 셀 |

**결과와 판정.** 두 입력의 네 조건에서 같은 후반을 실행하고, 접합부 확대와 동일 좌회전·우회전·복귀 화면을 저장한다. 복귀 깊이 오차는 교사 및 모든 조건의 공통 안정 픽셀에서 비교하고, 공통 영역 면적·조건별 커버리지와 접합부 RGB 기울기 오차를 함께 표시한다. 전체 교체로 개선된 복귀 오차 폭을 기준으로 부분 교체가 그중 얼마나 회복했는지 보고한다. 접합부 교체가 두 장면에서 같은 면적의 바깥 교체보다 낫고 전체 교체 이득의 절반 이상을 회복하면 접합부에 연산을 집중하는 후보를 우선한다. 두 부분 교체의 회복이 작고 전체 교체 이득이 크면 \(0\to12\) 구간을 한 번에 건너뛰는 설정을 다시 검토한다. 이 판단 기준은 개발용 두 장면에서 다음 후보를 좁히기 위한 것이다. 교사 latent는 진단에 쓰고, 새 평가 8개는 잠금 상태로 둔다. [개발 입력과 잠근 평가](distillation_inputs.json) · [잠금 매니페스트](rollout_holdout.json) · [영역별 디노이징의 선행 연구](https://arxiv.org/abs/2604.19141)

### KCLOUD 접합부 교체 실측

저장된 C0 \(S_{12}\)에서 두 장면의 네 조건을 실행했다. 부분 교체는 좌우 각각 156셀, 합계 312셀로 편집 가능 영역 16,512셀의 **1.89%**였다. 바깥 조건은 각 셀을 좌우 바깥으로 128px 옮겼다. 네 조건의 후반은 모두 4 U-Net 호출이다. 재실행한 C0 파노라마는 기존 C0, 전체 교체의 파노라마는 앞선 \(T_{12}\) 교체 결과와 각각 픽셀 단위로 일치했다. 보호 RGB 코어도 네 조건에서 일치했다. KCLOUD에서 샘플링·깊이·비교 화면까지 **33.79초** 걸렸고 피크 VRAM은 **14.58 GiB**였다. [마스크와 실행 원본](results/spatial-latent-cut/summary.json) · [실행 로그](results/spatial-latent-cut/run-log.txt)

| 장면 | C0 | 접합부 | 같은 면적의 바깥 | 전체 | 전체 개선 폭 중 접합부 / 바깥 회복 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paris Boulevard 사진 0 | 13.70% | 13.62% | 13.73% | 0.22% | 0.6% / −0.2% |
| Times Square 사진 0 | 34.83% | 30.81% | 36.56% | 1.16% | 11.9% / −5.1% |

복귀 AbsRel은 장면별로 네 조건과 19스텝 참조에 공통인 안정 깊이 픽셀에서 계산했다. 그 공통 면적은 Paris 93.87%, Times Square 88.73%였다. 모든 조건의 복귀 렌더 커버리지는 100%였다. 부분 교체로 제거한 초기 latent 제곱 오차의 비중은 접합부 약 3.4%, 바깥 2.7~2.9%였다. 면적을 맞춘 비교에서 위치에 따라 초기 오차량은 달랐다. [Paris 수치](results/spatial-latent-cut/paris-boulevard-photo-0/measurements.json) · [Times Square 수치](results/spatial-latent-cut/times-square-photo-0/measurements.json)

**화면에서 확인한 차이.** 접합부 교체로 경계 기울기 오차는 Paris 3.56 → 3.18, Times Square 1.63 → 1.36으로 줄었다. 두 부분 교체 후에도 Paris 우회전의 오른쪽 도로와 원경, Times Square 우회전의 흰 차량과 건물 아래쪽이 뭉개져 있다. 전체 교체에서 이 구조가 19스텝 참조에 가깝게 돌아왔다. [Paris 카메라](results/spatial-latent-cut/paris-boulevard-photo-0/matched-views.jpg) · [Paris 접합부](results/spatial-latent-cut/paris-boulevard-photo-0/blend-details.jpg) · [Times Square 카메라](results/spatial-latent-cut/times-square-photo-0/matched-views.jpg) · [Times Square 접합부](results/spatial-latent-cut/times-square-photo-0/blend-details.jpg) · [실제 교체 위치](results/spatial-latent-cut/times-square-photo-0/replacement-masks.jpg)

**판정.** 접합부 쪽 효과가 같은 면적의 바깥보다 컸고, 전체 교체 회복 폭의 절반을 넘은 장면은 0/2였다. 이 결과에 따라 다음 검토는 \(0\to12\)의 한 번 업데이트를 완화하는 방향을 우선한다. 관측 범위는 두 개발 장면과 좌우 312셀 조건이다. 과제 시연 후보는 12스텝으로 두고, 새 평가 8개는 잠금 상태로 유지한다.

**재현.** KCLOUD의 원본은 **/root/creativegen-fast-gen.keAeG6/da2-spatial-cut.JhTrtR**다. 기존 런타임에서 `diagnose_spatial_cut.py`를 CUDA 부트스트랩으로 호출한다. `previous`는 `da2-distillation.yjlKf0`, `rollout`은 `da2-rollout.Mbllvf`, `full_reset`은 `teacher-latent-cut.OyFgp2/evidence`다. `PYTHONPATH`에 실험 폴더, 제출 코드 및 `src`를 둔다.

```bash
"$python" -u "$bootstrap" "$study/diagnose_spatial_cut.py" \
  --source "$source" --sdxl "$sdxl" --depth "$depth" --cache "$previous/cache" \
  --adapter "$previous/train/endpoint/adapter.safetensors" \
  --rollout "$rollout" --full-reset "$full_reset" --output "$batch/evidence"
```

코드는 같은 후반 Euler 업데이트와 기존 카메라 평가를 재사용한다. 원본 조건별 파노라마는 서버에 보관했다. [실험 코드](diagnose_spatial_cut.py) · [동일 카메라 평가](diagnose_latent_cut.py#L107)

## 19스텝 종점 중심의 전체 경로 증류 검토안

2026-12-03 설계 검토. **앵커·마스크·노이즈가 같은 상황에서, 학생의 최종 \(S_{19}\)를 직접 학습하면 적은 호출로 19스텝 교사의 파노라마와 3DGS 복귀 품질을 재현할 수 있는가?** 교사 경로 \(0\to1\to\cdots\to19\)의 인덱스 19는 마지막 디노이징 후 \(\sigma=0\) 상태다. 학생 \(0\to12\to17\to19\)도 같은 종점에서 RGB를 디코딩한다. 기존 앞 구간 학습은 교사 \(T_{12}\)를 주 타깃으로 썼다. C2는 여기에 \(T_{19}\) 보조 항을 추가하고 고정된 후반을 통해 앞 구간 어댑터를 학습했다. 공간 교체 진단은 \(T_{12}\)의 역할을 확인하는 개발 실험이었다. [앞 구간 손실과 C2](#보조-손실과-대조군) · [공간 교체 실측](#kcloud-접합부-교체-실측)

**첫 대조.** 현재 3스텝 \(0\to12\to17\to19\)를 고정한다. C0 50회의 앞 구간과 기존 4스텝 도착점 LoRA의 후반으로 두 조건을 동일하게 초기화한다. 첫 스텝에서 학생이 만든 \(S_{12}\), 이어 학생이 만든 \(S_{17}\)을 다음 스텝에 그대로 넣는다. \(L_{19}=\ell_M(S_{19},T_{19})\)의 그래디언트가 세 스텝을 모두 지나며 앞·후반 어댑터를 함께 업데이트한다. \(\ell_M\)은 기존 편집 마스크 MSE다. 색·경계·깊이 지표는 동일 입력에서 생성한 19스텝 결과 대비로 평가한다. [배포와 동치인 Euler 연산](train_rollout.py#L33) · [디노이징 경로를 통한 역전파](https://arxiv.org/html/2309.17400#S4)

| 조건 | 손실 |
| --- | --- |
| 종점 지도 | \(L_{19}\) |
| 중간 지도 대조 | \(L_{19}+\lambda\ell_M(S_{12},T_{12})\) |

두 조건의 시작 가중치, 어댑터 구성, 업데이트 수, 데이터 순서와 추론 호출을 맞춘다. 중간 항의 초기 가중치는 학습 분할의 그래디언트로 정하고 고정한다. 검증에서는 \(L_{19}\)뿐 아니라 접합부 확대, 편집 PSNR·기울기 오차, 동일 카메라의 복귀 깊이 5% 성능 기준, 공통 영역과 97프레임 커버리지 및 전체 생성 시간을 사용한다. 학습은 팀 입력의 캐시, 후보 선택은 기존 개발 8개에서 한다. 새 평가 8개는 후보가 정해진 뒤 쓰도록 잠가둔다. [기존 품질과 시간 계측](#개발-8개-전체-경로-비교) · [평가 잠금](rollout_holdout.json)

**다음 호출 수.** 이 대조의 결과를 보고 동일 \(T_{19}\) 타깃으로 \(0\to j\to19\) 2스텝을 검토한다. 두 번째 스텝은 학생의 \(S_j\)로 시작하고, 최종 손실이 첫 스텝까지 전달되는 것이 이 검토의 초점이다. 아래 6차의 6B·6C 비교는 중간 지도와 두 번째 입력의 차이를 검증하기 위해 입력에서 그래디언트를 끊는 별도 대조다. 각 공유 업데이트는 두 crop을 처리하므로 19·3·2스텝의 파노라마 호출은 38·6·4회다. 12스텝 무학습을 현재 품질 기준으로 유지한다. 소수 스텝 증류는 이미 선행 연구가 있으므로, 같은 복귀와 커버리지에서 전체 생성 시간이 실제로 줄어드는지로 이 파이프라인에서의 효과를 판단한다. [기존 2스텝 검토안](#6차-2스텝-도착점-증류) · [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [Consistency Models](https://arxiv.org/abs/2303.01469)

### 19스텝 종점 학습 KCLOUD 파일럿

초기 앞 가중치는 기존 C0 50회, 후반 가중치는 기존 500회 도착점 LoRA를 썼다. 두 rank-4 어댑터를 새 AdamW, learning rate \(10^{-4}\), 누적 4, 같은 예제 순서로 추가 50회 업데이트하도록 설정했다. 종점 손실을 후반의 학습 파라미터와 후반 입력 \(S_{12}\)로 미분한 뒤, \(S_{12}\)의 입력 그래디언트를 앞 구간 그래프에 다시 전달했다. 후반 역전파는 후반 LoRA로, 앞 구간 역전파는 앞 LoRA로 실행하도록 분리했다. 체크포인팅된 앞 구간 그래프를 보관하는 방식으로 초기 \(12,17,19\) 상태가 배포 순전파와 정확히 일치했다. [실행 코드](train_terminal.py) · [캘리브레이션과 정확도 검증](results/terminal-rollout/calibration.json)

고정 학습 8개에서 중간 손실의 초기 앞 구간 그래디언트를 종점 항의 25% 수준으로 맞추는 가중치 \(\lambda=0.80423725\)를 고정했다. 아래 노름은 배치 누적 후 스케일러 배수를 제거한 값이다. 두 조건 모두 10회까지 유한했고, 첫 업데이트에서 앞·후반 LoRA가 모두 변했다. [1·10회차 원본](results/terminal-rollout/pilot-summary.json) · [학습·개발의 출발값](results/terminal-rollout/initial-evaluation.json)

| 조건·회차 | 종점 MSE | 종점 앞 / 후반 그래디언트 | 가중 중간 그래디언트 | 피크 GiB | 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 종점만 · 1 | 0.02765 | 0.16818 / 0.05634 | 0.00000 | 12.68 | 25.71 |
| 종점만 · 10 | 0.02151 | 0.11876 / 0.02233 | 0.00000 | 12.68 | 23.17 |
| 종점+중간 · 1 | 0.02765 | 0.16845 / 0.05635 | 0.03563 | 12.70 | 26.01 |
| 종점+중간 · 10 | 0.02118 | 0.12112 / 0.02115 | 0.05746 | 12.70 | 25.00 |

### 19스텝 종점 학습 KCLOUD 실측

#### 종점과 중간 latent 실측

두 조건 모두 파일럿을 포함해 50업데이트를 완료했다. 학습 예제 순서가 50회 모두 일치했고, 각 가중치의 배포 순전파를 동일 입력에서 검증했다. 아래 수치는 전체 학습 32개와 개발 8개의 같은 편집 마스크 MSE다.

| 조건 | 추가 업데이트 | 학습 \(S_{12}\) | 개발 \(S_{12}\) | 학습 \(S_{19}\) | 개발 \(S_{19}\) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공통 C0 초기값 | 0 | 0.011520 | 0.043201 | 0.026125 | 0.070993 |
| 종점만 | 25 | 0.012061 | 0.041577 | 0.021066 | 0.065455 |
| 종점만 | 50 | 0.011598 | 0.042973 | 0.017590 | 0.066872 |
| 종점+중간 | 25 | 0.011764 | 0.041381 | 0.021070 | 0.065713 |
| 종점+중간 | 50 | 0.010966 | 0.042863 | 0.017714 | 0.067177 |

50회 최적화 시간은 종점만 16분 40초, 종점+중간 16분 23초였다. [종점만 학습 원본](results/terminal-rollout/terminal-training.json) · [종점+중간 학습 원본](results/terminal-rollout/terminal-mid-training.json)

#### 개발 8개 동일 카메라와 전체 생성 시간

각 입력에서 두 조건을 교차 순서로 두 번씩 실행해 총 32회를 계측했다. 각 실행의 앵커·마스크·초기 노이즈와 두 LoRA 해시, 파노라마와 3DGS 반복 일치를 대조했다. 깊이 오차의 참조는 동일 카메라의 19스텝 결과다. [KCLOUD 집계](results/terminal-rollout/summary.json) · [실행 순서와 해시](results/terminal-rollout/inference-index.json)

| 지표 | 종점만 | 종점+중간 |
| --- | ---: | ---: |
| 편집 latent 12 정규화 RMSE ↓ | 0.1944 | 0.1941 |
| 편집 영역 PSNR ↑ | 24.04 dB | 24.00 dB |
| 파노라마 접합부 기울기 MAE ↓ | 2.202 | 2.192 |
| 좌회전 평균 깊이 AbsRel ↓ | 9.50% | 9.66% |
| 우회전 평균 깊이 AbsRel ↓ | 10.88% | 10.85% |
| 복귀 평균 깊이 AbsRel ↓ | 9.52% | 9.45% |
| 복귀 최악 깊이 AbsRel ↓ | 24.79% | 24.33% |
| 공통 안정 픽셀 복귀 평균 AbsRel ↓ | 9.50% | 9.44% |
| 복귀 5% 성능 기준 통과 ↑ | 2/8 | 2/8 |
| 97프레임 최소 커버리지 ↑ | 96.91% | 97.22% |
| 파노라마 / 전체 U-Net 호출 | 6 / 39 | 6 / 39 |
| 파노라마 CUDA 평균 시간 | 1.59초 | 1.63초 |
| 전체 생성 평균 / 중앙값 | 39.68 / 39.44초 | 39.95 / 39.88초 |

| 개발 입력 | 복귀 AbsRel 종점만 / 종점+중간 | 접합 기울기 MAE 종점만 / 종점+중간 | 같은 카메라 | 접합 확대 | 원본 |
| --- | ---: | ---: | --- | --- | --- |
| paris-boulevard-photo-0 | 10.81% / 10.37% | 3.55 / 3.53 | [좌·우·복귀](results/terminal-rollout/paris-boulevard-photo-0/matched-views.jpg) | [접합부](results/terminal-rollout/paris-boulevard-photo-0/blend-details.jpg) | [JSON](results/terminal-rollout/paris-boulevard-photo-0/measurements.json) |
| paris-boulevard-photo-1 | 10.87% / 10.58% | 3.27 / 3.25 | [좌·우·복귀](results/terminal-rollout/paris-boulevard-photo-1/matched-views.jpg) | [접합부](results/terminal-rollout/paris-boulevard-photo-1/blend-details.jpg) | [JSON](results/terminal-rollout/paris-boulevard-photo-1/measurements.json) |
| paris-boulevard-painted-0 | 8.78% / 8.27% | 1.83 / 1.81 | [좌·우·복귀](results/terminal-rollout/paris-boulevard-painted-0/matched-views.jpg) | [접합부](results/terminal-rollout/paris-boulevard-painted-0/blend-details.jpg) | [JSON](results/terminal-rollout/paris-boulevard-painted-0/measurements.json) |
| paris-boulevard-painted-1 | 3.45% / 3.49% | 1.68 / 1.67 | [좌·우·복귀](results/terminal-rollout/paris-boulevard-painted-1/matched-views.jpg) | [접합부](results/terminal-rollout/paris-boulevard-painted-1/blend-details.jpg) | [JSON](results/terminal-rollout/paris-boulevard-painted-1/measurements.json) |
| times-square-photo-0 | 24.79% / 24.33% | 1.58 / 1.56 | [좌·우·복귀](results/terminal-rollout/times-square-photo-0/matched-views.jpg) | [접합부](results/terminal-rollout/times-square-photo-0/blend-details.jpg) | [JSON](results/terminal-rollout/times-square-photo-0/measurements.json) |
| times-square-photo-1 | 3.78% / 3.71% | 1.68 / 1.65 | [좌·우·복귀](results/terminal-rollout/times-square-photo-1/matched-views.jpg) | [접합부](results/terminal-rollout/times-square-photo-1/blend-details.jpg) | [JSON](results/terminal-rollout/times-square-photo-1/measurements.json) |
| times-square-painted-0 | 5.78% / 6.93% | 1.69 / 1.70 | [좌·우·복귀](results/terminal-rollout/times-square-painted-0/matched-views.jpg) | [접합부](results/terminal-rollout/times-square-painted-0/blend-details.jpg) | [JSON](results/terminal-rollout/times-square-painted-0/measurements.json) |
| times-square-painted-1 | 7.92% / 7.92% | 2.35 / 2.36 | [좌·우·복귀](results/terminal-rollout/times-square-painted-1/matched-views.jpg) | [접합부](results/terminal-rollout/times-square-painted-1/blend-details.jpg) | [JSON](results/terminal-rollout/times-square-painted-1/measurements.json) |

**판정.** 기존 C0 기록에서 같은 개발 입력의 평균·최악 복귀 AbsRel은 13.27%·34.77%였다. 앞·후반을 함께 학습한 두 조건은 각각 약 9.5%·24%대였다. 중간 지도를 추가하면 평균 복귀 오차가 0.07%p, 최악 오차가 0.46%p 더 내려갔고 8개 중 6개에서 복귀 오차가 낮았다. 공통 안정 영역(복귀 평균 95.13%)에서도 같은 순서였다. 개발의 종점 MSE는 종점만 0.06687, 중간 추가 0.06718이었으며 가장 낮은 값은 두 조건 모두 25회에 관찰됐다. 중간 지도 효과의 크기는 작고, 두 조건 모두 복귀 5% 성능 기준을 통과한 입력은 2/8이었다. 정해둔 최악 복귀 기준에서는 **종점+중간이 3스텝 후보**다. 새 평가 장면 8개는 잠금 상태다. [기존 C0 원본](results/prefix-rollout/summary.json) · [새 개발 집계](results/terminal-rollout/summary.json)

**화면.** Times Square 회화 1의 복귀 오차는 기존 C0 14.90%에서 새 두 조건 모두 약 7.92%로 줄었다. Times Square 사진 0도 기존 C0 34.77%에서 24.79%·24.33%로 내려갔다. 우회전 화면 오른쪽의 차량과 상가 하단은 두 조건에서 여전히 흐릿하다. 접합부 확대에서도 19스텝의 흰 차량과 모서리 윤곽이 흐려진 차이가 보인다. [기존 회화 1](results/prefix-rollout/times-square-painted-1/matched-views.jpg) · [새 회화 1](results/terminal-rollout/times-square-painted-1/matched-views.jpg) · [사진 0 좌·우·복귀](results/terminal-rollout/times-square-photo-0/matched-views.jpg) · [사진 0 접합부](results/terminal-rollout/times-square-photo-0/blend-details.jpg)

**시간.** 실행 순서를 교대한 16쌍에서 중간 지도 조건은 종점 단독보다 평균 0.27초, 짝별 중앙값 0.40초 더 걸렸다. 중간 지도 조건이 빨랐던 쌍은 6/16이다. 두 조건의 전체 U-Net 호출은 39회로 같다. 이 대조의 개선은 같은 3스텝 예산에서의 재현 품질에 해당한다. [짝별 차이](results/terminal-rollout/summary.json) · [KCLOUD 구간 시간](results/terminal-rollout/timing.json)

**재현.** 서버 원본은 **/root/creativegen-fast-gen.keAeG6/da2-terminal.zxj2u4**다. 이전 KCLOUD 실험과 같은 실행 루트의 새 배치 폴더에 구현 커밋 **d1efc7d**의 `train_terminal.py`, `run_terminal_kcloud.sh`, `run_rollout_development.py`, `compare_prefix.py`, `compare_rollout.py`, `rollout_holdout.json`을 복사한다. 같은 초기 C0·후반 어댑터, 팀 입력 캐시와 DA2 경로를 재사용한다.

```bash
bash run_terminal_kcloud.sh pilot
bash run_terminal_kcloud.sh train
bash run_terminal_kcloud.sh evaluate
```

각 조건의 앞·후반 어댑터, 체크포인트와 원본 생성은 서버 배치에 보관했다. [실험 실행](run_terminal_kcloud.sh) · [학습 코드](train_terminal.py) · [비교 코드](compare_rollout.py)

## 5차 접합부 손실과 6차 2스텝 증류 검토안

2026-12-03 설계 검토. 여기의 4스텝 도착점 체크포인트는 [4차 LCM 보완](#4차-보완-lcm-lora-학습과-다단계-추론)을 비교하기 전의 시작 조건이다. **5차 연구 질문**은 “4스텝에서 실제 RGB 혼합 경계를 직접 감독하면 앵커 바깥의 디테일을 유지하면서 최종 회전 경계가 19스텝에 가까워지는가?”다. **6차 연구 질문**은 “2스텝의 두 번째 업데이트를 학생이 만든 상태에서 학습하면, 같은 교사 도착점과 호출 예산에서 긴 구간의 오차 전달을 줄일 수 있는가?”다. 4차 학생 상태 질의는 도착점 단독 대비 복귀 평균 오차를 0.04%p 낮췄고, Indigo Lane의 접합부 번짐이 남았다. 2차의 무학습 2스텝 선택 Euler는 복귀 평균 오차 25.02%였고 Alpine Pasture의 전진 프레임 커버리지는 82.65%까지 내려갔다. [4차 확대와 실측](#4차-실측-결과) · [2차 시간표와 전체 경로 결과](#2차-동일-호출-수-노이즈-배치와-solver-비교)

### 공통 생성 경로와 실험 입력

```mermaid
flowchart LR
    A["팀 프롬프트와 시드"] --> B["SDXL Base 정면 앵커"]
    B --> C["가이드 · 보호 마스크 · 고정 노이즈"]
    C --> D["공유 Euler 4회 또는 2회 · 좌우 crop 예측 융합"]
    D --> E["기존 tiled VAE와 앵커 혼합"]
    E --> F["DA2 · 3DGS · 같은 97프레임"]
    T["19스텝 교사의 latent와 RGB"] -.-> L["학습 시 도착점과 5차 RGB 접합 손실"]
    D -.-> L
    E -.-> L
    L -.-> D
```

3차에서 검증한 SDXL Base, attention rank-4 LoRA, CFG 5.45, 1,792×768 파노라마, 좌우 1,152px crop과 512px overlap을 사용한다. 공유 스텝마다 두 crop의 clean 예측을 합치고 보호 latent를 가이드와 같은 노이즈로 복원한다. 출력은 기존 DA2와 Gaussian 리프팅으로 평가한다. 학습 32개, 개발 8개는 기존 매니페스트의 장면 계열과 시드를 사용한다. 5차 가중치는 학습 예제에서 계산하고, 5차의 평가와 6차의 중간 sigma 선택은 Paris와 Times Square의 개발 8개와 기존 기본 카메라 경로로 진행한다. Indigo Lane, Tea Terraces, Alpine Pasture는 최종 평가에 쓰고, 2차에서 앞의 두 장면으로 선정한 격자의 기록은 선행 결과로 인용한다. [고정 입력 매니페스트](distillation_inputs.json) · [제출 생성 경로](../../synchronized_scene.py#L59)

교사와 학생의 출발 latent는 같은 앵커와 원시 노이즈에서 얻는다. \(T_i\)와 \(S_i\)는 인덱스 \(i\)의 교사와 학생 latent다. \(\Pi_i\)는 같은 sigma에서 가이드와 노이즈로 보호 영역을 복원하는 연산, \(M\)은 편집 가능한 latent 셀, \(\operatorname{sg}\)는 stop-gradient다. 모델의 좌우 clean 예측을 합친 값을 \(\hat z_{0,\theta}\)라 두고 다음 연산을 공통으로 쓴다.

$$
F_\theta(z,i,j)=\Pi_j\left[z+(\sigma_j-\sigma_i)\frac{z-\hat z_{0,\theta}(z,i)}{\sigma_i}\right],\qquad
\ell_M(x,y)=\frac{\lVert M\odot (x-y)\rVert_2^2}{4\,\sum M}.
$$

인덱스 19는 \(\sigma=0\)의 종점으로 사용한다. U-Net은 출발 인덱스의 양수 sigma와 실제 fractional timestep에서 평가한다. [현재 융합·보호 복원·도착점 구현](train_distillation.py#L29) · [교사 캐시](cache_teacher.py)

### 5차 4스텝 접합부 감독

**비교 조건.** 3차 도착점 LoRA의 500번째 체크포인트를 같은 옵티마이저 상태와 함께 복원한다. 5A는 도착점만, 5B는 도착점과 RGB 접합 기울기를 사용한다. 두 조건 모두 `[0,6,12,17,19]`, 추가 100업데이트, 누적 4, AdamW 및 학습률 \(10^{-4}\), 같은 예제와 구간 순서를 쓴다. 처음 세 구간은 기존 교사 쌍을 사용한다. 네 번째 구간의 예제는 현재 학생으로 처음 세 스텝을 순전파해 \(\operatorname{sg}(S_{17})\)을 만들고, 두 조건 모두 그 상태에서 마지막 한 스텝을 학습한다. 이때 최종 타깃은 같은 \(T_{19}\)다. 마지막 입력에 실제 추론 경로의 오차가 들어가므로 5B의 경계 감독이 묻는 조건이 최종 렌더와 맞는다. 원래 500업데이트 모델은 비교 화면에 포함한다. [3차 도착점 체크포인트와 성능](#3차-실측-결과)

**RGB 손실의 위치.** \(d\)는 앵커 안쪽으로의 픽셀 거리다. 제출 코드의 혼합 비율 \(r=\mathrm{smoothstep}((d-74)/23)\)을 그대로 사용한다. 학습하는 픽셀 쌍은 \(74<d<97\)인 전이 띠 \(B\)에 한쪽이라도 닿는 가로·세로 이웃이다. \(G\)는 기존 가이드 RGB를 \([0,1]\)로 바꾼 값이다. \(D\)는 SDXL VAE의 원래 scaling factor, FP32 tiled decode, \([0,1]\) 변환을 포함한다. \(P(z)=rG+(1-r)D(z)\)로 학생과 교사의 최종 합성 RGB를 얻는다. 차분은 부호를 가진 RGB 차분이며, 교사 차분을 빼고 절댓값을 취한다.

$$
L_B=\frac{1}{3|E_B|}\sum_{(p,q)\in E_B}
\left\|(P(S_{19})_q-P(S_{19})_p)-(P(T_{19})_q-P(T_{19})_p)\right\|_1,\qquad
L_5=\frac14\left(\sum_{k=0}^{3}\ell_{M,k}+\lambda_B L_B\right).
$$

\(L_B\)는 마지막 구간에 한 번 계산하고 VAE 가중치는 고정한다. 교사 float RGB는 기존 최종 latent에서 한 번 계산해 캐시한다. 양자화 검사에서는 VAE 출력의 uint8 변환과 최종 혼합 후 반올림을 제출 코드 순서로 적용해 저장된 교사 PNG를 확인한다. 학습의 RGB 차분은 float에서 계산한다. 가중치는 학습 계열별 첫 예제 한 개씩 사용해 마지막 편집 latent에 대한 두 손실의 gradient norm 중앙값 \(m_E,m_B\)를 한 번 잰 뒤, \(\lambda_B=\mathrm{clip}(0.2\,m_E/(m_B+10^{-8}),0.01,1.0)\)로 고정한다. 비교 조건 5A의 값은 0이다. 초기 norm, 고정 가중치와 업데이트별 손실을 기록한다. [기존 RGB 혼합](../../synchronized_scene.py#L180) · [기존 접합부 기울기 지표](compare_steps.py#L46)

**20 GB 검토.** 최종 스텝과 VAE를 연결한 1회 업데이트에서 유한한 RGB gradient와 VRAM을 계측한다. U-Net과 VAE 그래프를 동시에 유지하기 어려우면, 같은 tiled decoder의 RGB 손실에서 최종 latent에 대한 벡터-야코비안 곱을 먼저 계산하고 마지막 U-Net 스텝을 재계산해 그 gradient를 전달한다. VAE만으로도 예산이 부족하거나 overlap 블렌딩의 in-place 연산이 역전파를 막으면, native 분할에 따라 각 타일을 위 이웃과 먼저, 왼쪽 이웃과 다음으로 혼합한다. 타일 RGB의 gradient를 얻은 뒤 decoder를 타일별로 재계산해 overlap 좌표의 latent gradient를 합산한다. 순전파 일치, 작은 입력에서의 gradient 비교, 보호 코어 RGB와 4스텝 추론 호출수 8회를 각각 검증한다. 두 조건 모두 4스텝 추론을 사용하고, 학습에서 발생한 prefix·VAE·재계산 시간은 각각 잰다. [Diffusers v0.36.0 tiled VAE 구현](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/autoencoders/autoencoder_kl.py)

**회전에서의 판정.** 같은 좌·우 카메라의 19스텝 렌더에서 안정적인 픽셀의 깊이로 월드 점을 복원하고, 원래 파노라마 카메라에 투영해 \(B\)에 떨어지는 영역을 한 번 정한다. 고정 영역의 RGB 이웃 쌍 중 두 조건에서 공통으로 지원되는 쌍에 기울기 오차를 계산한다. 장면별 ROI 크기와 지원 비율도 저장한다. 5차 개발 기준으로 5A 대비 파노라마 접합 기울기 오차 10% 감소와 좌우 렌더 접합 오차 5% 감소를 제안한다. 앵커 바깥 PSNR 평균 하락 0.25 dB 이하, 각 장면의 ROI 지원율·경로 커버리지 감소 1%p 이하와 복귀 AbsRel 증가 1%p 이하를 함께 본다. 전체 경로, 공통 유효 깊이와 DA2 정합 배율도 기록한다. [카메라의 좌표 투영](../../src/reconstruction/geometry.py#L46) · [안정적인 깊이 평가](compare_steps.py#L55)

### 6차 2스텝 도착점 증류

**시간표.** `[0,2,19]`는 실제 sigma \(5.6958\to3.8011\to0\)인 기존 2스텝 대조다. 두 번째 검토 후보 `[0,6,19]`는 \(5.6958\to1.5663\to0\)이다. 두 경계 상태 \(T_2,T_6\)가 현재 캐시에 있다. 후보별로 같은 초기화에서 6B의 50업데이트 개발 파일럿을 수행한다. 개발 8개의 19스텝 대비 전진 커버리지 최악 하락폭이 1%p 이내인 후보끼리 복귀 깊이 AbsRel 최악값이 작은 쪽을 고른다. 동률은 개발 평균 편집 PSNR, 어느 후보도 커버리지 조건에 들지 못하면 전진 커버리지 하락폭이 작은 후보를 진단용으로 고른다. 고른 격자는 평가 장면을 생성하기 전에 잠그고, 6A/B/C에 공통 적용한다. [기존 2스텝 격자 선택과 Alpine Pasture 실패 사례](#2차-동일-호출-수-노이즈-배치와-solver-비교) · [저장 인덱스](cache_teacher.py#L22)

| 조건 | 첫 업데이트 입력 및 타깃 | 두 번째 업데이트 입력 및 타깃 |
| --- | --- | --- |
| 6A 무학습 | 공통 초기 latent에서 첫 스텝 실행 | 첫 스텝 출력에서 이어서 실행 |
| 6B 교사 상태 학습 | \(T_0 \mapsto T_j\) | \(T_j \mapsto T_{19}\) |
| 6C 학생 상태 학습 | \(T_0 \mapsto T_j\) | \(\operatorname{sg}(S_j) \mapsto T_{19}\) |

6B/C는 접합부 손실 전의 3차 도착점 LoRA 가중치에서 시작하고 두 조건에 AdamW 상태를 새로 만든다. 학습률 \(10^{-4}\), 업데이트 300회, 업데이트마다 예제 2개와 각 예제의 두 구간을 사용한다. 선정된 6B 파일럿의 50회는 그 조건의 300회에 포함한다. \(S_j=F_\theta(T_0,0,j)\)를 계산한 같은 순전파에서 첫 단계 손실을 얻고, 그 출력을 떼어 내 두 번째 단계에 재사용한다. Stop-gradient로 구간별 지도 구조를 통제하므로 오차를 가진 상태에 노출되는 효과를 단독으로 비교할 수 있다. 손실과 호출수는 두 조건에서 같다.

$$
L_6=\tfrac12\left[
 \ell_M(S_j,T_j)+\ell_M(F_\theta(z_{\mathrm{last}},j,19),T_{19})
\right],\qquad
z_{\mathrm{last}}=T_j\text{ (6B)}\;\;\text{또는}\;\;\operatorname{sg}(S_j)\text{ (6C)}.
$$

최종 추론에서는 6A/B/C가 모두 실제 첫 스텝 출력에서 두 번째를 시작한다. 파노라마 U-Net 호출은 4회, 앵커 33회를 포함하면 37회다. 내부 증류 지도는 모두 같은 19스텝 종점에 맞춘다. 두 번째 입력만 교사 상태로 바꾼 개발 진단에서 최종 latent MSE를 한 번 더 계산해, 자체 rollout 입력과 긴 최종 구간에서 발생한 오차를 가늠한다. [Progressive Distillation의 다중 구간 종점 지도](https://arxiv.org/abs/2202.00512) · [PTD의 detached rollout](https://arxiv.org/html/2610.11498#S3.SS3)

#### 6차 조건부 곡률 대조

6C에서 개발 복귀 오차가 5%를 넘는 예제를 찾는다. 이 예제들에서 두 번째 스텝을 교사 상태로 시작한 최종 latent MSE를 실제 rollout의 최종 latent MSE와 \(10^{-8}\) 중 큰 값으로 나눈다. 비율의 중앙값이 0.75 이상이면 여러 교사 업데이트를 하나로 합친 종점 구간에 오차가 남고, 다음 곡률 대조를 검토할 근거가 된다. 곡률 대조는 6C의 같은 체크포인트에서 두 조건을 각각 100업데이트 이어서 비교한다. 6D는 직선과 국소 속도 감독, 6E는 곡률과 같은 국소 속도 감독이다. 두 조건 모두 두 번째 구간의 19스텝 격자 내에서 상대 위치 0.25와 0.75에 가장 가까운 양수 sigma를 질의한다. 이에 해당하는 실제 인덱스는 \(j=2\)에서 `[3,8]`, \(j=6\)에서 `[7,11]`이다. 질의는 각 위치의 실제 sigma 및 fractional timestep을 사용한다.

최종 구간의 시작 \(z=\operatorname{sg}(S_j)\)와 \(h=0-\sigma_j\)에 대해 Euler 이동량을 \(A=h(z-\hat z_{0,\theta})/\sigma_j\)로 둔다. 6E의 1×1 convolution은 U-Net의 원래 출력층에 들어가는 특징에서 4채널 곡률 \(K\)를 예측한다. 가중치와 bias는 0에서 시작하고 LoRA와 함께 학습한다. 좌우와 CFG 출력은 본 샘플러의 가중치로 합친다. 6D는 \(K=0\)이다. 두 곡선 질의점은 모델 입력에 넣기 전에 보호 latent를 복원하고 stop-gradient를 건다. 고정 SDXL Base로 거기서 두 crop을 평가해 교사 속도 \(v^T\)를 계산한다.

$$
X(u)=\Pi_{\sigma_j+hu}\big[z+uA+u(1-u)K\big],\qquad
L_{\mathrm{traj}}=\sum_{u\in\{u_-,u_+\}} w(u)\,
\ell_M\!\left(A+(1-2u)K,\ h\,\operatorname{sg}\!\left[v^T(X(u),\sigma_j+hu)\right]\right).
$$

여기서 \(w_-=(u_+-.5)/(u_+-u_-)\), \(w_+=1-w_-\)를 쓰면 비대칭 격자에서도 가중 평균 위치가 0.5다. 총 손실은 \(L_6+0.25 L_{\mathrm{traj}}\)다. 두 학습 조건의 교사 타일 호출은 예제당 4회다. \(u(1-u)=0\)이 양 끝에서 성립하므로 곡률 헤드는 훈련에만 사용하고, 배포된 Euler의 두 번째 업데이트는 이동량 \(A\)로 계산한다. 이 대조는 공동 파노라마의 긴 종점 구간에 PTD의 끝점 보존 곡선만 적용하는 설계다. [PTD 곡선과 교사 질의](https://arxiv.org/html/2610.11498#S3.SS1) · [PTD 추론](https://arxiv.org/html/2610.11498#S3.SS3)

### 실행 전 검토와 기록할 값

- **동일성.** 5차는 파노라마 U-Net 8회와 전체 41회, 6차는 각각 4회와 37회를 계측한다. 양쪽 모두 CFG의 양·음 조건은 한 crop 호출에 배치한다. 가이드·마스크·원시 노이즈·첫 crop 입력·카메라를 해시로 확인한다. 6차의 저장 인덱스와 곡률 질의 인덱스는 실제 19스텝 sigma 격자에 대조했다.
- **판정.** 5차의 개발 기준과 함께, 최종 복귀 깊이 AbsRel의 장면별 **5% 성능 기준**과 **1% 미만 목표**를 적용한다. 공통 지지 픽셀만 보고 품질을 과대평가하는 일을 줄이기 위해 경로 최저·전진 시점·복귀 안정 깊이 지원율을 기록한다. 12스텝 무학습, 19스텝 참조, 4스텝 도착점 LoRA를 함께 보여 준다. 한 장면의 접합부 개선과 세 장면의 품질 기준 달성은 각각 실제 화면과 수치로 판단한다. [비교 코드](compare_distillation.py) · [12스텝 기존 대조](results/distillation/stage-3/summary.json)
- **시간.** KCLOUD에서 1·10회 업데이트의 VRAM과 시간을 먼저 잰다. 이전 도착점 학습의 업데이트당 약 7.2초는 U-Net 학습량 기준으로 100회 약 12분, 300회 약 36분에 해당한다. 5차 학생 prefix와 VAE 역전파, 6차 개발 격자 파일럿과 조건부 교사 질의는 별도로 계측한다. 최종 2·4스텝 후보와 12·19 대조의 생성 시간은 같은 GPU에서 실행 순서를 교대해 3회 측정한다. 장면별 중앙값과 파노라마, DA2·3DGS, 영상 내보내기 시간을 기록한다. [기존 시간 원본](results/distillation/run-timing.json)
- **구현 위치.** 학습은 `train_distillation.py`의 `SharedPrediction`과 마스크 복원을 재사용한다. 가이드와 접합 띠는 `probe_schedules.py`가 쓰는 함수에서 얻는다. 평가에는 `compare_distillation.py`의 고정 4스텝 검증을 2스텝 선택 격자까지 다룰 수 있게 확장한다. 수치와 파노라마 확대, 같은 카메라 렌더 및 투어를 연구 기록에 붙인다. [현재 격자 검사](probe_schedules.py#L50)
- **과제.** 데이터와 가중치 출처는 기존 팀 작성 프롬프트·시드, 허용 SDXL Base와 DA2, 팀 학습 LoRA 및 자체 계산 교사 신호다. 추론 입력은 팀 입력에서 생성한 앵커·가이드·마스크다. 자체 교사 latent와 RGB를 과제 결과에 반영하는 해석은 수업 측 확인 대상이다. [CreativeGen 모델 규정](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models) · [데이터·입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

우선 검토할 실행안은 5A/B와 6A/B/C다. 6D/E의 판단 근거는 개발 예제의 교사 시작점 진단에서 확보한다.

# 텍스트 기반 정적 3D 월드 생성

텍스트 기반 정적 3D 월드(T23D)를 생성한다. 카메라가 이동하며 새 면을 드러내면 같은 3D 상태를 갱신한다. 보류 시점에서 새 표면의 지지와 시차를, 돌아온 시점에서 이전 표면의 보존을 확인한다.

[English](README.md) · [설계 및 구현 PDF](docs/worldgen-design.pdf) · [실험 보고서 PDF](docs/worldgen-experiments.pdf) · [설계 LaTeX](docs/worldgen-design.tex) · [실험 LaTeX](docs/worldgen-experiments.tex)

기존 실험은 포즈 진단, 고정 카메라 재구성, SDXL 보완과 공개 시점 쌍 LoRA를 다뤘다. DL3DV 어댑터는 보류 RGB 오차를 줄였고 희소 깊이 오차는 늘었다. 소도시의 프롬프트 비교는 창작 파일럿이었다. 항구 S00–S01은 부두 일부를 추가하고 복귀 시 두 아치를 보존했다. 보류 좌우 뷰의 유효 대응은 최종 0개였고 보행 기준은 44점 중 4점이 통과했다. [실험 4](docs/experiment-04/README.md) · [항구의 확장과 복귀](docs/experiment-04/harbor-s00-s01.md)

## 입력과 결과

- **창작 실행.** 팀의 프롬프트, 시드와 선택적인 러프 맵·마스크에서 초기 RGB를 생성한다. 러프 맵은 배치와 카메라의 가이드다. 같은 지역의 여러 생성 포즈에서 하나의 지역 설명을 쓴다.
- **벤치 실행.** 데이터셋의 초기 RGB에서 출발해 제공된 카메라와 장면 설명으로 같은 확장 루프를 구동한다.
- **저장 월드.** 가우시안과 관측 출처, 각 키프레임의 RGB·깊이·유효 마스크·카메라·시드를 남긴다. 보류 시점과 재방문 시점은 최종 월드를 gsplat으로 렌더해 확인한다.

## 월드 확장

1. 초기 RGB에서 DA3 광축 깊이를 추정한다. 기록한 내부 파라미터와 포즈로 역투영해 첫 3D 상태를 초기화한다.
2. 다음 카메라에 기존 월드의 RGB·깊이·알파를 렌더한다. 지지가 부족한 영역이 있으면 렌더, 마스크와 고정된 지역 설명으로 4채널 SDXL Base 인페인트를 실행한다. [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Diffusers 인페인트 구현](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py#L1513-L1532)
3. 새 깊이를 겹치는 표면에 정렬한다. 신규 표본을 기존 포즈에 다시 투영하고 깊이·가림·중복 검사를 통과한 표면을 더한다. 카페와 항구에서는 DA3METRIC-LARGE의 깊이로 초기화한 가우시안을 층별로 융합해 gsplat으로 렌더했다. [DA3 모델 표](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [gsplat](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
4. 새 경로의 화면 지지와 보류 카메라의 시차를 검사한다. 출발 포즈로 돌아갈 때는 확장한 월드를 다시 렌더해 처음과 비교한다.

## 공개 벤치와 학습

- **Hypersim.** 공식 장면 분할에서 축 깊이·재투영·보류 시점 복원을 검증한다. 보완기 미세조정이 필요하면 학습 분할의 기준 RGB-D를 목표 카메라로 재투영해 부분 RGB와 마스크를 만들고, 목표 RGB로 감독한다. 개발에서는 예측 깊이로 만든 마스크와 워프도 평가한다. [Hypersim](https://github.com/apple-aiml-research/ml-hypersim)
- **WorldScore-Static.** 제공된 초기 이미지·카메라·다음 장면 설명으로 월드 확장을 평가한다. 첫 목표는 정적 사진풍 20사례와 시드 2개의 부분집합이다. WorldScore의 Hypersim 원천과 미세조정 장면의 중복을 점검한다. [WorldScore](https://haoyi-duan.github.io/WorldScore/)
- **기존 진단과 야외 평가.** RE10K의 재구성, Replica RGB-D의 가림·보완, DL3DV의 고정 4/1/2 분할을 재사용할 수 있다. Mip-NeRF 360은 실외의 보류 RGB 렌더링 평가 후보다. [Replica](docs/experiment-03/replica/README.md) · [DL3DV](docs/experiment-04/README.md#dl3dv-실외-데이터-준비) · [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)

공개 RGB로 시작하는 실행은 내부 연구 벤치다. 과제용 미세조정에는 허용된 데이터만 사용한다. 새 모델은 실제 체크포인트·리비전 또는 해시, 이용 조건, 쓰는 기능과 출력을 기록한다. SDXL Base와 GS 헤드가 없는 DA3METRIC-LARGE·DA3-BASE의 깊이 경로가 기준이다. [CreativeGen 과제 규칙](https://generative-models.kaist.ac.kr/creativegen/#important-notes) · [설계의 가중치 검토](docs/worldgen-design.pdf)

## 다음 실험

1. Hypersim에서 깊이·카메라 변환을 검증하고 동결한 SDXL Base·DA3의 보류 기하를 측정한다.
2. 항구의 짧은 왕복을 회귀 사례로 재사용한다. WorldScore-Static 부분집합에서 고정 텍스트·카메라·시드·호출 상한으로 B0(초기 월드), B1(단순 누적), B2(겹침 정렬), Full(신뢰도·가림 검사와 기존 관측 보존)을 비교한다. 보류 지지와 복귀 오차, 실패 사례, 생성 시간과 렌더 FPS·VRAM을 기록한다.
3. 보완이 병목으로 확인되면 기존 4채널 조건과 팀 LoRA를 사용해 미세조정하고, 같은 월드 루프에서 어댑터의 효과를 비교한다. 평가를 마친 구성을 자작 경로에 적용해 단일 20 GB GPU에서 재현한다.

Hypersim 로더와 WorldScore 평가 연동은 예정 단계다. [실험 보고서](docs/worldgen-experiments.pdf)

## 자작 맵 실험 1

같은 뷰 수에서 학습 모델의 통과 연결은 **8/60에서 38/60**으로 늘었다. 두 방식의 전체 경로는 **0/12**였다. 최종 침실 9뷰는 새 렌더 시드 **6/6**에서 전체 경로를 통과했다. 별도의 미사용 복합 맵 4개에서 통과 연결은 **7/72에서 30/72**로 늘었고, 두 방식의 전체 경로는 **0/12**였다. 학습 플래너의 회전 접근 연결은 모든 시드에서 탈락했다. 반복 텍스처 오매칭과 화면의 좁은 겹침 분포를 확인했다. [실험 기록, SIFT 대응 그림, 고정 포즈](docs/experiment-01/README.md)

실험 2는 확정한 침실 9뷰로 KCLOUD 단일 vGPU에서 DA3·gsplat을 실행했다. 검사 뷰 4개에서 affine 전후 깊이 MAE는 7.70 cm에서 8.80 cm로, 커버리지는 78.34%에서 74.61%로 바뀌었다. CUDA 기준 장치 메모리 피크는 5,543 MiB였다. [실험 2 결과와 비교 조건](docs/experiment-02/README.md)

실험 3은 같은 9뷰 월드에서 SDXL 보완샷을 한 장씩 만들었다. 문턱 검사 커버리지는 70.56%에서 깊이 보정 71.35%, affine 적용 73.28%로 높아졌다. 검사 경로 전체의 커버리지는 두 조건에서 하락했다. [실험 3 결과와 원인 분석](docs/experiment-03/README.md)

`requirements.txt`를 설치하고 월드 생성 프로젝트 폴더에서 실행한다.

~~~sh
python -m pose_selection runs/experiment-01/authored-poses-reproduction
~~~

학습 맵 6개, 개발 맵 2개, 평가 맵 4개를 사용하며 맵별 렌더 변형의 기본값은 3개다. 맵 구조로 본샷과 보조샷 후보를 만든다. 학습 맵에서 SIFT 검증 통과와 새롭게 삼각측량 가능한 표면 비율을 라벨로 구해 MLP를 학습한다. 체크포인트는 개발 손실로 고른다. [자작 맵 목록](pose_selection/layouts.json)

두 방식에 같은 본샷 수와 총 뷰 수를 적용하며, 이번 실험에서는 연결마다 별도 보조샷 1개를 배정한다. 평가 렌더 전에 `frozen-plans.json`에 포즈를 저장한다. 기존 통과 기준으로 계산한 결과는 `metrics.json`, 학습 라벨은 `labels.npz`, 체크포인트는 `model.npz`에 저장한다.

## RE10K 내부 포즈 점검

[FineSplat 연구용 배포](https://huggingface.co/datasets/HyebinKim/RE10K-test)에서 [장면 목록](pose_validation/scenes.json)에 있는 RE10K 아카이브 두 개를 사용한다. 두 파일은 약 166 MB이며 `data/pose-validation/`에 둔다. 월드 생성 프로젝트 폴더에서 실행한다.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pose_validation re10k-development data/pose-validation/test_000c3ab189999a83.tar runs/experiment-01/re10k-development.json
python -m pose_validation re10k-holdout data/pose-validation/test_00d83c48cb78ec83.tar runs/experiment-01/re10k-holdout.json
~~~

문턱 전후의 지정 프레임을 유지하고 처음에는 24프레임 간격의 본샷을 사용한다. CPU에서 긴 변 640 px의 SIFT 특징점을 비교하고, 출발 뷰와 보조 뷰에서 삼각측량한 점을 목표 뷰에 투영한다. 연결의 통과 조건은 **중앙값 ≤ 1.5 px, 90백분위 ≤ 4 px, 삼각측량각 1.5° 이상인 트랙 중 95% 이상이 세 카메라에서 양의 깊이, 검증 트랙 60개 이상, 양쪽 영상 각각 48칸 중 17칸 이상**이다. JSON에 포즈, 중간 뷰 시도와 실패 이유를 남긴다. 미통과 연결이 있으면 종료 코드 2를 반환한다. [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf)

| 장면 | 통과 연결 | 연결별 최대 중앙값 / P90 | 최소 트랙 / 겹침 셀 |
|---|---:|---:|---:|
| 거실 → 식당 | 14/14 | 0.50 / 1.19 px | 60 / 17 |
| 출입구 → 침실 | 4/12 | 0.41 / 1.15 px | 38 / 11 |

거실 경로는 중간 뷰 두 개를 추가해 통과했다. 본샷 15개와 보조샷의 합집합은 27개 포즈다. 출입구 경로의 8개 연결은 공통 특징점의 수와 분포가 부족했다. DL3DV-140은 후속 데이터 확장에 사용한다. 로더는 공식 장면의 `gaussian_splat/images_4`, `gaussian_splat/sparse/0`을 읽고, 바이너리 카메라 모델은 COLMAP으로 변환한다. [DL3DV-140 배포](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark)

### 좌우 이동 보조샷

`--prefer-lateral`은 공통 특징점과 격자 분포가 충분한 후보 가운데 시선 변화 15° 이내를 우선하고, 출발 카메라 기준 좌우 이동량이 큰 보조샷을 고른다. 같은 통과 기준을 적용한다. 기존 출입구의 미통과 연결 8개에서 각각 보조 프레임 276개를 검사했으며, 검증 트랙은 최대 58개였다.

거실에서 문틀을 지나 식당으로 들어가는 진단용 클립 `test_0122933cf8ab3317`은 처음 경로에서 두 선택 방식 모두 30개 중 28개 연결을 통과했다. `00078 → 00084` 연결에서 좌우 이동을 우선하면 삼각측량각 중앙값이 2.37°에서 3.64°로 늘었다. 이 비교에서는 보조샷까지의 전진 거리도 함께 늘었다.

~~~sh
python -m pose_validation re10k-sideways-doorway data/pose-validation/test_0122933cf8ab3317.tar runs/experiment-01/re10k-sideways-doorway-lateral.json --prefer-lateral
~~~

문턱 앞 본샷 `00144`를 가까운 `00146`으로 옮기고 중간 뷰를 추가한 경로에서는 **54개 연결이 모두 통과**했다. 본샷 55개와 보조샷을 합해 서로 다른 포즈는 81개였고, 최악의 연결별 P90은 1.54 px였다. 검증한 포즈 조합과 카메라는 `runs/experiment-01/re10k-sideways-doorway-repaired.json`에 저장한다.

## KCLOUD 20 GB 추론

단일 vGPU 한도는 포스터와 보고서 결과의 재현 추론에 적용된다. SDXL 생성, DA3, 뷰별 affine 정합과 최종 렌더까지 포함한다. LoRA를 쓰는 설정에서는 학습을 마친 어댑터를 불러오고 학습 자체는 별도로 측정한다. [CreativeGen 재현 규칙](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

한 번에 이미지 한 장을 처리한다. U-Net은 FP16으로 실행하고 비활성 컴포넌트를 CPU에 둔다. 이어서 DA3 깊이를 구한 뒤 GPU에서 내리고 현재 뷰의 affine을 맞춘다. 전체 월드는 CPU나 디스크에 보관하고 최종 렌더에서도 화면에 필요한 공간 구역만 GPU에 올린다. SDXL의 FP16 U-Net 파일은 약 5.14 GB이고, DA3METRIC-LARGE의 3.5억 파라미터를 16비트로 두면 약 0.70 GB다. 실제 피크에는 활성값, CUDA 버퍼, 가시 가우시안과 타일 교차 비용이 더해진다. [SDXL U-Net 가중치](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/unet/diffusion_pytorch_model.fp16.safetensors) · [DA3 모델 목록](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [Diffusers 오프로딩](https://huggingface.co/docs/diffusers/en/optimization/memory#model-offloading)

고정 포즈 재구성과 SDXL 이동 보완은 단일 KCLOUD vGPU에서 20 GB 이내로 완료했다. 전체 월드 검증은 1024 × 1024로 시작해 SDXL 초기 기준샷 생성부터 가우시안이 누적된 마지막 보완과 최종 렌더까지 GPU 총 사용량과 PyTorch의 최대 할당·예약량을 기록한다. 같은 프로세스에서 반복해 메모리 누적을 확인한다. 같은 GPU에서 학습할 경우 배치 한 장, 혼합 정밀도와 gradient checkpointing으로 시작해 optimizer 갱신까지 따로 측정한다. [PyTorch CUDA 메모리](https://docs.pytorch.org/docs/2.9/torch_cuda_memory.html)

ㄱ자 통로의 카메라 배치 예시, 정합 수식, 보완 판정 규칙과 참고 문헌은 통합 설계에 수록했다.

## 보고서 PDF 빌드

XeLaTeX와 `latexmk`, UnDotum 글꼴이 포함된 한글 컬렉션(`collection-langkorean`)을 갖춘 TeX Live를 사용한다. 저장소 루트에서 실행한다.

~~~sh
cd worldgen
for report in worldgen-design worldgen-experiments; do
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build "docs/$report.tex" &&
    cp "build/$report.pdf" "docs/$report.pdf" || exit $?
done
~~~

보고서 PDF와 LaTeX 원본은 모두 `docs/` 아래에 보관한다. 통합 실험 보고서는 `docs/experiment-01/`부터 `docs/experiment-04/`까지의 `results.tex`를 불러온다.

# 러프 맵 기반 3D 월드 생성

통로를 따라 움직이고 코너를 돌거나 같은 장소로 돌아와도 구조와 외관이 이어지는 단일 층 월드를 생성한다. 월드 생성은 360도 파노라마 뷰어와 별개의 CreativeGen 프로젝트다.

[English](README.md) · [통합 설계 PDF](docs/worldgen-design.pdf) · [LaTeX 소스](docs/worldgen-design.tex)

1~6단계 설계를 확정했다. 첫 구현은 고정된 SDXL Base로 여섯 단계를 끝까지 실행해 기준 월드를 확보한다. 자체 LoRA와 최소 포즈 비교는 그다음 실험이다. 현재 검증 범위는 예시 기하와 합성 깊이의 규칙 점검이다. 실제 월드 품질과 GPU 메모리는 구현 후 검증한다.

## 입력과 결과

- **장면 프롬프트.** 만들고 싶은 장면, 재질, 외관을 설명한다.
- **선택적인 러프 맵.** 통행 구역과 시야를 막는 벽, 시작점을 표시한 탑다운 스케치를 받는다. 프롬프트만 주어지면 SDXL Base로 통행 영역과 벽을 색으로 구분한 탑다운 맵을 먼저 만들고 같은 격자 변환을 적용한다.
- **월드.** 정규화 맵, 관측 출처를 포함한 색 점군, 가우시안 매개변수, 카메라 규약과 검사 경로를 저장한다. 통행 가능한 새 위치나 검사 경로에서는 저장한 가우시안을 gsplat으로 렌더한다.

## 6단계 설계

1. **공통 맵으로 변환한다.** 단일 층 2D 격자에 통행 가능 여부와 시야 차단 여부를 따로 기록하고 시작점과 칸 간격을 지정한다. 원본 맵과 변환 격자를 남기고 경로 연결, 개구부, 카메라가 지나갈 여유를 확인한다.
2. **3D 표현을 정한다.** XYZ, RGB, 신뢰도, 관측 출처를 색 점군으로 저장한다. 가우시안 렌더링에는 공분산과 불투명도를 붙인다. 벽과 바닥에 메시를 더하는 혼합 방식은 같은 맵과 RGB-D 기준 뷰로 비교한다.
3. **적은 수의 기준 카메라를 고른다.** 통로, 코너, 교차점과 출입구의 후보에서 광선을 쏴 새 경로 표본을 덮고, 표면을 공유하는 이전 뷰와 연결한다. 형상 보강이 필요하면 겹치는 기존 뷰를 재사용하거나 본샷 주변의 앞왼쪽, 앞오른쪽, 뒤왼쪽, 뒤오른쪽을 평가한다. 카메라 중심을 조금 옮기고 방위각을 같은 표면 쪽으로 소폭 보정해 시차를 얻는다. 보조샷 한 장부터 시작하고, 새 면이 보이거나 정합이 불확실할 때 더 찍는다.
4. **SDXL Base로 기준 이미지를 만든다.** 목표 포즈에서 맵 구조를 렌더하고, 선택한 이전 뷰에서 신뢰할 RGB를 재투영한다. 미관측 영역은 맵 렌더로 시작한다. 4채널 인페인트 경로에서 디노이징 스텝마다 신뢰되는 latent를 복원하고 가림 경계는 좁게 편집할 수 있게 둔다. 첫 뷰는 맵과 프롬프트를 쓰고, 보조샷은 본샷을 참조한다. [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Diffusers 인페인트 구현](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py#L1513-L1532)
5. **DA3 깊이를 보정하고 한 뷰씩 융합한다.** DA3 광축 깊이의 스케일과 오프셋을 공통 표면 및 맵의 벽·바닥 기준에 맞춘다. 깊이를 역투영해 색 점군과 가우시안을 초기화한다. 계획된 카메라를 고정하고 새 관측층의 작은 affine 변환 하나를 학습한다. 일치하는 표면은 합치고, 검증된 새 면을 추가하며, 깊이가 충돌하는 표본은 보류한다. SDXL, DA3, gsplat을 순서대로 실행하고 현재 뷰와 정합에 필요한 겹침만 GPU에 둔다. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) · [gsplat](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
6. **미관측 표면을 한 뷰씩 보완한다.** 검사용 시점에서 맵에 벽이나 바닥이 예상되지만 관측이 없는 구간을 찾는다. 기존 관측을 충분히 투영할 수 있는 후보 중 새 면적이 큰 포즈를 고른다. 스텝별 latent 복원으로 주변 픽셀을 보존하면서 빈 영역과 가까운 경계를 디노이징한다. 처음 검출한 빈 영역의 픽셀에서 융합 후보를 만들고, DA3와 affine 정합 뒤 기존 뷰에서 깊이 충돌과 가림을 검사한다. 임시 스플랫 렌더를 확인한 뒤 검증된 표본을 추가한다. 목표 커버리지나 호출 한도에 도달하거나 적합한 후보가 소진되면 종료 사유와 남은 공백을 기록한다.

4단계와 5단계는 기준 뷰마다 이어서 실행한다. 이후 뷰가 정합을 마친 표면을 재사용한다. 통로 형상이 깨지면 같은 포즈를 재시도하고, 그 뷰에 의존한 후속 가이드와 마스크를 다시 검사한다. 변경된 표면에 맞춰 필요한 이미지를 재생성하고 영향을 받은 융합을 다시 실행한다. 가림 때문에 부족한 관측은 새 면이 보이는 포즈를 고른다.

## 실험 데이터

- **RE10K.** 공식 학습 분할의 실내 클립에서 시점 쌍을 만든다. 보류한 영상으로 카메라와 소수 뷰 재구성을 확인한다. 배포 카메라 메타데이터는 CC BY 4.0이다. 학습에 쓸 원본 영상별로 이용 조건과 프레임 ID를 확인해 기록한다. [RealEstate10K](https://google.github.io/realestate10k/download.html)
- **DL3DV-10K.** DL3DV-140 밖의 실내 장면에서 RGB와 COLMAP 포즈로 학습 쌍을 만든다. DL3DV-140의 실내 장면은 재구성과 이동 중 보완 평가에 사용한다. [DL3DV-140](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) · [이용 조건](https://github.com/DL3DV-10K/Dataset/blob/main/License.md)
- **Replica RGB-D.** 보조 데이터다. 렌더링한 정답 깊이와 카메라 궤적으로 DA3 오차, 정합, 가림 판정을 진단한다. [Replica RGB-D 배포 및 평가](https://github.com/cvg/nice-slam#reconstruction-error)

공개 RGB·RGB-D를 입력으로 하는 실험은 독립 연구 벤치마크다. 원본 영상과 장면 ID로 학습과 평가를 구분한다. 파인튜닝에는 이용 조건이 확인된 촬영 프레임을 사용하고, 검사 프레임은 평가값 계산에만 쓴다. CreativeGen 제출 월드는 팀이 만든 프롬프트, 시드, 러프 맵과 파이프라인이 생성한 관측으로 재현한다. [CreativeGen 과제 규칙](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

## SDXL LoRA 학습

RE10K와 DL3DV의 실내 시점 쌍을 학습에 사용한다. 맵 기준이나 기준 뷰와 별도 입력 프레임 사이의 삼각측량으로 DA3 깊이 단위를 맞춘다. 목표 프레임은 학습 타깃으로 쓰고, 신뢰할 깊이 기준을 확보한 쌍을 사용한다. 기준 RGB와 보정 깊이를 목표 카메라에 재투영해 보존 마스크를 만든다.

노이즈 시점 하나에서 편집 영역에는 촬영한 목표 RGB의 latent를, 보존 영역에는 재투영 latent를 사용한다. 기본 가중치, VAE와 두 텍스트 인코더는 고정하고, 편집 영역과 접합부의 노이즈 예측 손실로 U-Net 어텐션의 일반 LoRA를 학습한다. 기준 월드가 확보되면 이전 뷰를 참조하는 기준샷과 보완샷에서 맵 초기화, 마스크, 스케줄러, 스텝, 강도, 시드를 고정해 비교한다. 자동 맵과 첫 기준샷은 SDXL Base로 생성한다. [Diffusers SDXL LoRA 예제](https://github.com/huggingface/diffusers/blob/v0.35.2/examples/text_to_image/train_text_to_image_lora_sdxl.py) · [CreativeGen 과제 규칙](https://generative-models.kaist.ac.kr/creativegen/#faq)

## 실험 순서

1. **카메라 포즈를 확정한다.** 데이터의 카메라를 공통 규약으로 옮기고 재투영과 겹침을 점검한다. 자작 맵에서 코너와 통로를 덮는 본샷·보조샷과 검사 포즈를 고정한다.
2. **3D 재구성을 검증한다.** 실제 RGB와 고정 포즈에서 DA3 깊이, 색 점군, 가우시안을 한 뷰씩 융합한다. Affine 정합 전후의 공유 면과 검사 뷰를 비교한다. 색 점군과 벽·바닥 메시 혼합은 같은 RGB-D로 비교한다.
3. **이동하며 공백을 보완한다.** 같은 초기 월드에서 코너를 돌며 빈 면을 한 뷰씩 채운다. WonderWorld의 깊이 평가를 참고해 접합부에서 스케일·오프셋 보정과 affine 정합을 비교한다. [WonderWorld](https://kovenyu.com/wonderworld/)
4. **전체 월드를 생성한다.** 기본 SDXL로 자작 맵의 왕복 경로와 자동 맵 생성 경로를 검증하고, 저장된 가우시안으로 검사 경로를 재생한다. 샷별 비교에서는 포즈, 가이드, 해상도와 샘플링 설정을 고정하고 기본 SDXL과 LoRA의 보존 RGB, 접합부 깊이 오차, 이미지당 지연 시간과 실제 U-Net 호출 수를 측정한다. 편집 영역의 RGB 오차는 보류한 촬영 프레임에서 잰다. 전체 월드 비교는 같은 입력과 포즈 예산에서 수행한다. 각 월드는 자체 관측으로 후속 가이드를 구성하며 피크 메모리를 기록한다.
5. **포즈 수를 줄이고 학습 전략을 비교한다.** 포즈 예산별로 월드를 새로 구성한다. 같은 포즈 집합에서 어댑터나 affine 정합 전략의 효과를 비교한다. 사전 커버리지·일관성·가림 기준을 만족한 가장 작은 실험 예산을 기록한다.

본샷·보조샷·보완샷과 스케일 보정에 별도로 쓰는 관측의 포즈를 모두 센다. 비교군에 같은 재시도 한도를 적용하고, 같은 포즈의 재시도도 SDXL 호출 수에 매번 반영한다. 최종 검사 장면과 포즈는 미리 고정하고, 허용 오차는 별도의 개발 장면에서 정한다.

검사 뷰에서 맵이 벽·바닥을 예측한 광선을 공통 분모로 두고 그 면의 깊이 지지가 확인된 비율을 잰다. 가려진 면, 렌더링 공백과 맵 충돌은 따로 기록한다.

## KCLOUD 20 GB 추론

단일 vGPU 한도는 포스터와 보고서 결과의 재현 추론에 적용된다. SDXL 생성, DA3, 뷰별 affine 정합과 최종 렌더까지 포함한다. LoRA를 쓰는 설정에서는 학습을 마친 어댑터를 불러오고 학습 자체는 별도로 측정한다. [CreativeGen 재현 규칙](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

한 번에 이미지 한 장을 처리한다. U-Net은 FP16으로 실행하고 비활성 컴포넌트를 CPU에 둔다. 이어서 DA3 깊이를 구한 뒤 GPU에서 내리고 현재 뷰의 affine을 맞춘다. 전체 월드는 CPU나 디스크에 보관하고 최종 렌더에서도 화면에 필요한 공간 구역만 GPU에 올린다. SDXL의 FP16 U-Net 파일은 약 5.14 GB이고, DA3METRIC-LARGE의 3.5억 파라미터를 16비트로 두면 약 0.70 GB다. 실제 피크에는 활성값, CUDA 버퍼, 가시 가우시안과 타일 교차 비용이 더해진다. [SDXL U-Net 가중치](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/unet/diffusion_pytorch_model.fp16.safetensors) · [DA3 모델 목록](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [Diffusers 오프로딩](https://huggingface.co/docs/diffusers/en/optimization/memory#model-offloading)

첫 검증은 단일 KCLOUD vGPU에서 1024 × 1024로 시작한다. 모델 전환, 가우시안이 누적된 마지막 보완과 최종 렌더까지 GPU 총 사용량과 PyTorch의 최대 할당·예약량을 기록한다. 같은 프로세스에서 반복해 메모리 누적을 확인하고 제출에 사용하는 각 설정을 검증한다. 순차 실행과 국소 렌더를 전제로 20 GB 안에 들어갈 가능성이 있으며, KCLOUD 실측이 남았다. 같은 GPU에서 학습할 경우 배치 한 장, 혼합 정밀도와 gradient checkpointing으로 시작해 optimizer 갱신까지 따로 측정한다. [PyTorch CUDA 메모리](https://docs.pytorch.org/docs/2.9/torch_cuda_memory.html)

ㄱ자 통로의 카메라 배치 예시, 정합 수식, 보완 판정 규칙과 참고 문헌은 통합 설계에 수록했다.

## 설계 PDF 빌드

XeLaTeX와 `latexmk`, UnDotum 글꼴이 포함된 한글 컬렉션(`collection-langkorean`)을 갖춘 TeX Live를 사용한다. 저장소 루트에서 실행한다.

~~~sh
cd worldgen
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build docs/worldgen-design.tex
~~~

컴파일하면 `build/worldgen-design.pdf`가 생성된다.

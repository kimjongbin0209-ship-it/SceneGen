# A·C 가이드 LoRA와 깊이 감독 Gaussian affine 비교

## 실험 조건

기존 DL3DV 실외 4/1/2 장면과 학습·개발·보류 88/14/6쌍을 그대로 썼다. 목표 B의 포즈와 카메라 내부 파라미터, 검사 E 6개를 동결했다. 기존 LoRA와 새 LoRA는 SDXL U-Net의 Q·K·V 각 140개 층과 FFN의 입력·출력 각 70개 층에 rank 8을 적용했다. 학습률 `1e-4`, 첫 30스텝 선형 warmup, 배치 1, 512×288, 학습 시드 378040 및 입력 순서와 총 300스텝을 공유한다. 평가는 같은 최종 300스텝 어댑터, 생성 시드 378041·378042와 실제 U-Net 호출 22회다. B에 투영된 가이드 RGB와 편집 마스크만 학습 입력에서 변경했다. [기존 LoRA와 설정](README.md#실외-qkv-및-ffn-warmup-대조)

| 조건 | 어댑터 | 가이드·마스크 |
|---|---|---|
| 기존 | 기존 Q·K·V·FFN warmup LoRA | 기존 A 재투영 |
| 가이드 교체 | 같은 기존 어댑터 | A·C 포즈 조건 |
| 재학습 | A·C 가이드로 다시 학습한 rank 8 LoRA | 같은 A·C 포즈 조건 |

가이드는 A·C만 DA3-BASE에 포즈 조건으로 넣어 얻은 깊이로 만들었다. A·C 입력 간 삼각측량으로 각 축 깊이의 양의 스케일을 맞췄다. 두 관측을 B에 z-buffer로 투영한 뒤 깊이 상대 차이 8%, 왕복 오차 2 px로 일치 여부를 검사했다. 다른 참조에서 가려지거나 시야 밖에 있는 단일 관측은 허용했다. 양쪽 투영이 같은 B 위치에서 다른 깊이를 주장하면 그 픽셀을 인페인팅에 넘겼다. RGB와 깊이 조건의 모든 파일 입력에서 각 장면의 목표 B 사진을 차단했다. B 촬영 RGB와 검사 깊이 파일은 기존 정답과 동일한 해시를 유지했다. [가이드 코드](../../reconstruction/dl3dv_ac_guides.py) · [이전 포즈 조건 깊이 결과](dl3dv-posed-depth.md)

| 분할 | 쌍 | 기존 보존 마스크 | A·C 보존 마스크 | 보존에 추가 | 편집으로 전환 |
|---|---:|---:|---:|---:|---:|
| 학습 | 88 | 61.24% | 52.69% | 9.83% | 18.38% |
| 개발 | 14 | 66.41% | 46.54% | 7.16% | 27.03% |
| 보류 | 6 | 63.05% | 58.33% | 9.34% | 14.05% |

픽셀 비율의 분모는 B 화면 전체다. C의 관측을 추가하고 기존 A 픽셀 일부는 신뢰 검사에서 거르면서 두 종류의 변화가 함께 생겼다. 개발 마스크 면적이 달라 기존·재학습의 개발 노이즈 MSE는 서로 다른 영역을 집계한다. 모델 비교는 공통 평가 포즈와 고정된 영역에서 한다.

## 가우시안 중심 학습

3D에서 생성기의 효과를 재기 위해 모든 조건에서 같은 A 촬영 RGB와 DA3Metric 깊이로 만든 월드를 고정했다. 생성 B의 DA3Metric 깊이를 기존 관측 재투영에 스케일·오프셋으로 맞춘 뒤, 원래 고정한 B의 편집 마스크에서 똑같이 점을 뽑았다. 이 단계의 가우시안 후보 중심은 $\mu=\mathbf C+R^\top(zK^{-1}[u,v,1]^\top)$이다.

Affine 조건은 B 한 장의 가우시안에 공통인 행렬과 이동을 학습했다. $\mu'=\mathbf o+A_{\mathrm{aff}}(\mu-\mathbf o)+\mathbf t$를 쓰며, $\Sigma'=A_{\mathrm{aff}}\Sigma A_{\mathrm{aff}}^\top$로 타원체 모양과 방향도 옮긴다. 학습 신호는 A와 겹치는 B 보존 영역의 점-평면, 픽셀 재투영, gsplat 렌더 깊이 및 색이다. 여기에 변환된 중심의 광축 깊이와 대응하는 A 관측 깊이의 상대 Huber 손실을 가중치 0.25로 더했다. 이동량은 보존 깊이 중앙값으로 장면 단위를 정규화해 제한했다. 학습에서 뺀 B 픽셀 블록의 점-평면과 깊이를 검사하고, 통과한 변환을 원래 B 마스크의 가우시안에 적용했다. 동일 RGB·마스크·초기 깊이로 스케일 보정만 한 결과와 비교했다. E의 촬영 RGB와 깊이는 성능 측정에만 썼다. [재구성 코드](../../reconstruction/dl3dv_guide_ablation.py) · [기술 보고서](../worldgen-design.tex)

E에서 A만으로 유효 깊이와 알파 0.35 이상의 지지를 얻지 못한 픽셀을 기존 새 영역으로 고정했다. 전체 카메라의 삼각측량 희소 광선은 시드당 2,567개이며, 새 영역은 시드당 321개다. 상대 깊이 오차 10% 이내 비율에는 빈 광선을 포함한다. 공통 깊이 오차는 같은 시드의 6개 재구성 조건이 모두 지원하는 광선에서 계산한다. 문틀·난간 경계 F1은 기존 검사 사진의 고정 영역에서 2 px 허용 거리로 계산한다. 경계 F1은 렌더의 대비와 화면 지지에도 영향을 받으므로 확대 렌더와 함께 읽는다. [고정 영역 좌표](dl3dv-structure-rois.json)

## 보류 E 결과

| 가이드·학습 조건 | 정합 | 새 영역 화면 커버리지 ↑ | 새 희소 깊이 통과율 ↑ | 공통 새 깊이 AbsRel ↓ | 공통 기존 깊이 AbsRel ↓ |
|---|---|---:|---:|---:|---:|
| 기존 | 깊이 | 59.71% | **26.01% (167/642)** | 32.31% | 11.44% |
| 기존 | 깊이+affine | 63.17% | 24.45% (157/642) | 33.21% | 11.68% |
| 가이드 교체 | 깊이 | 62.36% | 18.69% (120/642) | 31.92% | 11.18% |
| 가이드 교체 | 깊이+affine | **66.50%** | 23.36% (150/642) | 31.72% | 11.34% |
| 재학습 | 깊이 | 56.02% | 23.36% (150/642) | **27.95%** | **11.09%** |
| 재학습 | 깊이+affine | 56.25% | 24.45% (157/642) | 28.69% | 11.36% |

공통 새 깊이는 357개 광선의 가중 평균이다. 새 화면 커버리지는 카메라·시드별 화면 비율의 평균이다. 기존 단독 조건의 희소 깊이 통과 수는 이전 실행과 카메라·시드별로 일치했다. 생성 B의 동일 편집 영역 RGB MAE는 기존 0.2057, 가이드 교체 0.1861, 재학습 0.1914였다. 새 가이드의 RGB 이점과 별도 3D 검사의 깊이 통과율은 서로 다른 순위를 보였다. [뷰별 수치와 변환 행렬](evidence/dl3dv-ac-guide-affine-reconstruction.json) · [장면별 집계](evidence/dl3dv-ac-guide-affine-summary.json)

학습 가능한 affine을 36개 샷 중 35개에서 최적화했고 28개 변환이 입력 겹침 검사를 통과했다. 재학습 조건에서는 12개 모두 24스텝씩 최적화했고, 10개의 변환을 적용했다. 적용한 10개에서 B 검증 블록의 상대 중심 깊이 중앙 오차를 뷰별로 구해 평균하면 **3.38% → 2.41%**였다. 편집 가우시안의 중심 이동 중앙값은 B의 보존 깊이 중앙값 대비 **3.77%**였다. E 신규 통과는 150개에서 157개로 증가했다. E 공통 신규 깊이 오차는 27.95%에서 28.69%로 올라, 겹침에서 잘 맞는 뷰 전체 변환은 새 표면의 일부 광선에만 이득을 줬다.

새 가이드로 기존 LoRA를 그대로 쓴 경우 affine의 효과가 더 컸다. 새 깊이 통과 광선은 120개에서 150개, 화면 커버리지는 62.36%에서 66.50%로 증가했다. 벽돌 입구의 재학습·affine은 기존 깊이 조건의 138/380에 비해 **140/380**이 통과했다. 상가는 **17/262**로 기존의 29/262보다 적었다. 보류 장면 두 개와 학습 시드 하나의 파일럿이다.

KCLOUD 단일 GPU의 장치 전체 피크는 가이드 준비 **15.96 GB**, 학습 **18.77 GB**, 생성 **18.71 GB**, 재구성 **16.94 GB**였다. 기존과 같은 동결 선형층 CPU 오프로딩을 썼다. [가이드 작성 기록](evidence/dl3dv-ac-guide-preparation.json) · [학습 기록](evidence/dl3dv-ac-guide-training.json) · [생성 기록](evidence/dl3dv-ac-guide-generation.json)

![기존 및 A·C 가이드와 편집 마스크 비교](evidence/dl3dv-ac-guide-masks.jpg)

## 문틀과 난간

| 보류 구조 F1 ↑ | 기존 깊이 | 기존 affine | 가이드 교체 깊이 | 가이드 교체 affine | 재학습 깊이 | 재학습 affine |
|---|---:|---:|---:|---:|---:|---:|
| 문틀, 2영역×2시드 | 0.411 | 0.413 | **0.463** | 0.457 | 0.431 | 0.429 |
| 난간, 6영역×2시드 | 0.431 | 0.431 | **0.445** | 0.437 | 0.429 | 0.429 |

- **E00098 문틀.** 시드 378041에서 재학습 RGB의 affine을 적용하면 새 깊이 통과가 7개에서 18개로 늘었다. 같은 렌더에서 문틀 F1은 0.261에서 0.245로 낮아졌다. 왼쪽 문의 색과 위치 단서는 새 가이드에 남았고, 가는 문틀은 주변 배경과 섞여 보인다.
- **E00311 난간.** 난간 가로대의 색은 남았고 세로살은 배경에 뭉친다. 재학습과 affine 후에도 아래쪽 화면에 빈 부분이 남는다.
- **E00204 사선 난간.** 재학습·affine의 신규 깊이 통과 수는 시드 378041에서 32→17개, 시드 378042에서 30→44개였다. 확대 렌더에서는 가는 손잡이의 연속성이 네 가지 결과에서 약했다.

두 입력의 깊이 검사 뒤 새 마스크에 작은 구멍이 늘었다. 보류 6뷰에서 8-연결 편집 마스크의 64픽셀 미만 성분은 기존 뷰당 평균 1.7개, A·C에서 283.2개였다. 64픽셀은 8×8 잠재 셀과 같은 면적이다. 마스크 단편화가 영향을 줬는지는 같은 가이드를 잠재 해상도에서 정리하는 별도 대조로 볼 수 있다. 전역 affine의 B 겹침 검사는 뷰 위치 오차를 다루고, 문틀과 난간의 국소 형상은 깊이·가시성이 확인된 구조별 조건에서 따로 검증할 필요가 있다.

![벽돌 입구의 문틀과 난간 확대. 시드 378041](evidence/dl3dv-ac-guide-affine-structures.jpg)

[보류 카메라 6개 전체 비교](evidence/dl3dv-ac-guide-affine-renders.jpg) · [새 LoRA 300스텝 가중치](../../runs/experiment-04/dl3dv-ac-guide-affine/training/final-adapter/pytorch_lora_weights.safetensors) · [두 시드의 전체 PNG와 광선 배열](../../runs/experiment-04/dl3dv-ac-guide-affine/reconstruction)

## 재현

~~~sh
trial=runs/experiment-04/dl3dv-ac-guide-affine-reproduction
original=runs/experiment-04/dl3dv-outdoor-lora/pairs
prior=runs/experiment-04/dl3dv-qkvffn-warmup
rois=docs/experiment-04/dl3dv-structure-rois.json
python -m reconstruction.dl3dv_ac_guides "$DL3DV_SCENES" "$original" \
  --base "$DA3_BASE_DIR" --implementation "$LIGHTGLUE_CODE" --weights "$LIGHTGLUE_WEIGHTS" \
  --output "$trial/guides"
python -m reconstruction.lora train "$trial/guides" --sdxl "$SDXL_DIR" \
  --steps 300 --development-probes 10 30 --warmup-steps 30 --save-final \
  --target-profile qkv-ffn --frozen-offload-mib 1500 --output "$trial/training"
python -m reconstruction.dl3dv_guide_ablation generate "$original" "$prior" \
  --guides "$trial/guides" --training "$trial/training" --sdxl "$SDXL_DIR" --output "$trial/generation"
python -m reconstruction.dl3dv_guide_ablation reconstruct "$original" "$prior" \
  --scenes "$DL3DV_SCENES" --generated "$trial/generation" --rois "$rois" \
  --metric "$DA3_DIR" --implementation "$LIGHTGLUE_CODE" --weights "$LIGHTGLUE_WEIGHTS" \
  --output "$trial/reconstruction"
~~~

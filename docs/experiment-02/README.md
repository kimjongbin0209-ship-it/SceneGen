# 실험 2 침실 고정 포즈 3D 재구성

기술 보고서의 깊이 보정과 뷰별 affine 융합을 확정한 침실 9뷰에 적용했다. 입력은 같은 자작 장면에서 렌더한 640×480 RGB이며, 기준 카메라 9개와 평가 카메라 E1–E4의 행렬은 입력 번들에 저장돼 있다. [확정한 9뷰 계획](../experiment-01/evidence/bedroom-9view-approach-support-frozen-plan.json) · [기술 보고서](../worldgen-design.pdf)

## KCLOUD 실행 결과

자작 침실 시드 `1310337519`에서 카메라를 고정하고 두 월드를 완성했다. 검사 뷰 4개의 공통 유효 광선 1,081,111개에서 깊이 MAE를 계산했다. 합계는 광선 단위로 집계했다.

| 검사 뷰 | MAE 정합 전 | MAE 정합 후 | 커버리지 정합 전 | 커버리지 정합 후 |
|---|---:|---:|---:|---:|
| E1 | 6.23 cm | 6.22 cm | 85.09% | 85.51% |
| E2 | 10.49 cm | 11.30 cm | 77.30% | 75.25% |
| E3 문턱 | 9.35 cm | 12.04 cm | 70.56% | 58.35% |
| E4 | 5.07 cm | 6.12 cm | 80.05% | 78.61% |
| 합계 | **7.70 cm** | **8.80 cm** | **78.34%** | **74.61%** |

공통 광선에서 RMSE는 16.41 cm에서 17.55 cm로 늘었고 P90은 13.65 cm에서 13.63 cm로 변했다. 첫 뷰 이후 8개 affine 모두 입력 뷰의 보류 겹침에서 point-to-plane 오차를 줄여 통과했다. 별도 검사에서는 정합 전의 재구성이 더 낮은 MAE와 높은 커버리지를 얻었다. E3에서 깊이 오차 또는 점군 지지 부족에 걸린 광선은 68,023개에서 99,517개로 늘었다. [원본 측정값과 뷰별 변환](evidence/bedroom-kcloud-metrics.json)

KCLOUD A100D-20C 한 대에서 최고 장치 사용량은 CUDA 샘플 기준 5,543 MiB, `nvidia-smi` 기준 3,991 MiB였다. PyTorch 할당 및 예약 피크는 각각 2,161 MiB와 2,416 MiB였다. 실험 프로세스의 라이브러리 경로를 커널과 일치하는 설치 버전으로 지정했다. gsplat 첫 CUDA 확장 컴파일도 이 실행의 메모리 기록에 들어 있다. [버전과 코드 체크섬](evidence/bedroom-kcloud-runtime.json) · [nvidia-smi 로그](evidence/bedroom-kcloud-nvidia-smi.csv)

작업공간 실행 폴더 `runs/experiment-02/bedroom-9view-kcloud`에는 전후 가우시안, 추정·보정 깊이, 검사 뷰별 RGB·기대 깊이·알파·커버리지 마스크와 비교 그림을 저장했다.

## E3 문턱 커버리지 진단

침실 9뷰 포즈, 순서, RGB와 보정한 DA3 깊이를 고정했다. E3는 별도로 잡은 검사 포즈이며, 자작 렌더의 정답 깊이로 벽·바닥을 평가했다. 두 조건의 공통 유효 광선 250,311개에서 MAE는 9.35 cm에서 12.04 cm로 늘었다. 벽·바닥 광선 263,320개에 대한 커버리지는 185,801개(70.56%)에서 153,643개(58.35%)로 줄었다. [정합 전후 깊이 오차와 커버리지 마스크](evidence/bedroom-e3-depth-coverage.png)

기존에 통과했던 광선 43,104개가 탈락했고 새로 통과한 광선은 10,946개다. 탈락한 광선 중 34,507개는 렌더 깊이가 허용 범위를 벗어났으며, 그중 33,657개는 정답 표면보다 가깝게 렌더됐다. 6,603개는 렌더 깊이 기준은 통과했으나 근처 가우시안 중심의 깊이 지지가 부족했고, 1,994개는 유효한 렌더 깊이가 없었다. 손실은 정면 벽과 왼쪽 벽에 집중됐다. [광선별 집계](evidence/bedroom-e3-pixel-audit.json)

저장된 변환을 모두 끄거나 모두 켰을 때 기존 가우시안 배열과 E3 커버리지 마스크가 동일하게 재현됐다. 그 뒤 나머지 변환값을 고정한 상태에서 변환 하나씩을 빼고 융합을 다시 실행했다. 반대 조건에서는 해당 변환 하나만 적용했다. 각 조건에 기준 뷰 9장을 모두 사용했다.

| 변환의 기준 뷰 | 해당 변환만 제외 | 전체 정합 대비 | 해당 변환만 적용 | 정합 전 대비 |
|---|---:|---:|---:|---:|
| C1 | 59.96% | +1.61 pp | 69.85% | −0.71 pp |
| M2 | 58.75% | +0.40 pp | 66.83% | −3.73 pp |
| C2 | 58.87% | +0.53 pp | 69.56% | −1.00 pp |
| M3 | 57.80% | −0.55 pp | 72.17% | +1.61 pp |
| C3 | **62.87%** | **+4.52 pp** | 65.63% | −4.93 pp |
| M4 | 61.33% | +2.98 pp | 65.93% | −4.63 pp |
| C4 | 58.97% | +0.62 pp | 70.21% | −0.35 pp |
| M5 | 58.26% | −0.09 pp | 71.70% | +1.14 pp |

C3 보조샷의 변환이 이 실행에서 가장 큰 영향을 줬다. 전체 정합 결과에 남은 C3 가우시안 12,892개의 변환만 역으로 적용했을 때도 62.50%까지 회복됐다. C3는 입력 겹침의 보류 점 대응에서 point-to-plane 중앙값을 3.25 cm에서 1.38 cm로 낮춰 채택됐다. 이 침실에서는 겹침에서의 개선이 E3에서의 개선으로 이어지지 않았다. [변환별 재실행 수치](evidence/bedroom-e3-affine-replay.json)

## 기준 RGB 출처와 데이터 검증 범위

입력 RGB 9장은 `bedroom-doorway` 격자를 시드 `1310337519`와 확정한 카메라로 절차 렌더링한 이미지다. 렌더러는 격자의 벽·바닥·천장과 박스 형태의 물체를 그리고 코드에서 만든 패턴을 입힌다. RGB는 DA3의 입력과 가우시안 색에 썼다. 검사 뷰의 정답 깊이는 평가에만 사용했다. [자작 격자](../../pose_selection/layouts.json) · [절차 렌더러](../../pose_selection/rendering.py)

이 실행은 포즈와 정답 깊이를 아는 통제 장면에서 깊이 정합과 융합을 점검한 결과다. 사전학습 DA3로 추론하고 각 뷰의 affine을 최적화했다. 기술 보고서의 다음 데이터 검증은 RE10K의 보류 RGB·재투영 비교와 Replica RGB-D에서 입력 깊이를 정답으로 바꾸는 비교를 포함한다. SDXL 레퍼런스 생성과 LoRA 학습은 별도 단계다. [실험 설계](../worldgen-design.pdf)

## 비교 조건

- DA3METRIC-LARGE는 한 장씩 추론한다. 504×378 처리 좌표계의 평균 초점거리로 `f/300`을 한 번 적용한다. 러프 맵의 벽·바닥과 신뢰되는 이전 관측으로 광축 깊이 보정 계수를 맞추고, 동일한 보정 깊이를 정합 전후에 사용한다. [DA3 공식 문서](https://github.com/ByteDance-Seed/Depth-Anything-3#-faq)
- 정합 전은 깊이를 보정한 색 점군·가우시안을 순차 융합한다. 정합 후는 다음 층의 중심과 공분산에 제한된 affine을 적용하고 같은 규칙으로 융합한다. ICP의 point-to-plane, 고정 겹침 영역의 gsplat RGB·깊이, 원래 관측 픽셀로의 재투영을 학습 신호로 사용한다. 별도의 입력 영역에서 point-to-plane 오차가 개선돼야 변환을 채택한다.
- 두 월드의 평가가 끝날 때까지 입력 카메라 행렬과 평가 카메라 행렬을 고정한다. 깊이 오차는 양쪽 gsplat 렌더에서 유효 깊이를 얻은 가시 벽·바닥의 같은 광선에서 계산한다. 커버리지의 분모는 러프 맵이 벽·바닥을 예측한 공통 광선이다. 가림을 별도 집계하고, 깊이 차이 `max(0.10 m, 정답 깊이 × 0.035)` 이내에 있는 렌더와 점군 깊이 지지를 함께 확인한다. 렌더 유효성의 알파 하한은 0.35다. [gsplat RGB+ED](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
- DA3를 내린 후 gsplat을 실행한다. 누적 월드는 CPU에 저장하고, 카메라 한 대의 가시 영역을 GPU에 올려 packed 모드로 렌더한다. 20 GB 한도는 20,000,000,000바이트다. 메모리 기록에는 장치 전체 사용량과 PyTorch 할당·예약 피크가 담긴다.

## 실행

월드 프로젝트 디렉터리의 CUDA 환경에서 실행한다. 확정된 입력 번들은 `runs/experiment-02/bedroom-9view-input-check`에 있다. `--check-inputs`는 해당 RGB-D 파일의 체크섬과 포즈를 점검한다. 기본 모델은 공식 DA3METRIC-LARGE이며 이미 받은 공식 스냅샷 경로는 `--model`로 지정할 수 있다.

~~~sh
python -m reconstruction runs/experiment-02/bedroom-9view-input-check \
  --output runs/experiment-02/bedroom-9view-kcloud
~~~

저장된 깊이와 변환을 사용한 E3 분석은 다음 명령으로 재실행할 수 있다.

~~~sh
python -m reconstruction.affine_ablation runs/experiment-02/bedroom-9view-input-check \
  runs/experiment-02/bedroom-9view-kcloud \
  --output runs/experiment-02/bedroom-9view-e3-affine-replay
~~~

## RE10K 실사 내부 검증

클립마다 시간순으로 13개 프레임을 정하고, 이 중 9장은 깊이 추정과 재구성에, 4장은 검사에 할당한다. 문턱을 별도로 확인한 장면은 RGB 궤적에서 검사 위치를 골라 [포즈 목록](evidence/re10k-doorway-plans.json)에 고정했다. 전처리본 전체 비교는 모든 클립에 동일한 균등 인덱스 규칙을 적용한다. 두 조건에서 같은 원본 카메라와 RGB를 사용한다. 입력 RGB끼리 삼각측량한 깊이로 클립의 공통 스케일과 DA3 보정 배율을 맞춘다. 검사 RGB는 재구성을 끝낸 뒤 평가용 관측과 대응점을 얻는 데 사용한다.

- **재투영 오차.** 입력 두 장에서 삼각측량되고 검사 RGB에도 대응하는 특징점을 평가 집합으로 고정한다. 입력 카메라에서 렌더한 깊이로 특징점을 역투영하고 검사 카메라에 투영해 관측 위치와의 오차를 측정한다. 비교값은 같은 유효 트랙에서 계산하며 단위는 이미지 긴 변 640px 기준이다.
- **커버리지.** 같은 검사 트랙의 위치에서 알파가 0.35 이상이고, 렌더 깊이와 근처 가우시안 중심 깊이가 모두 삼각측량 깊이의 허용 범위에 들어오면 커버된 것으로 센다. 허용 범위는 공통 스케일에서 `max(0.10, 0.035 × 삼각측량 깊이)`다. 평가 트랙 수와 화면 점유 칸, 서로 다른 렌더에서 모두 재투영 가능한 트랙 수를 함께 저장한다. 모든 픽셀의 유효 렌더 비율은 별도 지표다. RE10K의 카메라와 삼각측량 깊이는 추정치다.

재구성은 뷰 하나씩 DA3 깊이를 얻고 가우시안을 융합한다. 전체 작업은 [Google의 공식 클립 목록](https://google.github.io/realestate10k/download.html)과 [전처리 RGB 배포](https://huggingface.co/datasets/lhmd/re10k_torch/tree/cbced0a67d6bfb1d2bd4b7ccb72ca9f17ea4af0a)의 train·test 인덱스를 대조한다. 공식 목록에만 있는 클립도 SQLite에 기록한다. 조각 하나를 내려받아 처리한 뒤 임시 파일을 삭제하며, 중단 후 같은 명령을 실행하면 저장된 클립부터 건너뛴다. 공개 데이터로 얻은 내부 측정값과 스냅샷은 `runs/experiment-02/re10k/`에 둔다.

~~~sh
python -m reconstruction.re10k_batch run <catalog> --output <run> --model <DA3-snapshot>
python -m reconstruction.re10k_batch summary <run>/results.sqlite
~~~

`<catalog>`에는 공식 아카이브의 `tar -tzf` 출력인 `official-files.txt`와 고정 리비전에서 받은 `test-index.json`, `train-index.json`을 둔다.

### Test 전용 비교

저장한 체크포인트와 입력 체크섬을 확인한 뒤, 접근 가능한 test의 모든 조각을 단일 KCLOUD CUDA 작업으로 처리한다. 각 클립의 카메라 13개와 입력·검사 분할은 기존 실행의 규칙을 그대로 사용한다. 처리한 클립을 SQLite에 저장하고, 재실행 시 완료 및 평가 불가 상태를 건너뛴다. 점수를 낼 수 없는 클립, RGB가 없는 클립, 접근 실패한 조각을 집계에 기록한다.

문턱 비교에는 test 조각 이름을 `re10k-test-rgb-audit-2026-11-20-v1`과 함께 SHA-256으로 정렬해 고른 6개 조각의 클립을 사용한다. 점수를 보기 전에 각 검사 뷰 앞·중간·뒤 RGB를 확인한다. 구분되는 실내 공간 사이의 개구부를 통과한 뷰를 문턱으로, 같은 공간에서 이동하거나 실외에 머무는 뷰를 일반으로 기록한다. 전환 여부가 모호한 구간은 별도로 센다. 검토한 RGB의 해시를 고정된 실험 RGB와 대조한다. 전체 test 결과, 이 표본의 구간별 결과, 문턱이 포함된 같은 클립 내 일반 구간 비교를 함께 저장한다.

~~~sh
python -m reconstruction.re10k_test <catalog> --output <existing-run> \
  --contacts <contacts> --model <DA3-snapshot> --workers 1
python -m reconstruction.re10k_strata <existing-run>/results.sqlite \
  --index <audit-index.json> --labels <manual-labels.json> --output <report.json>
~~~

중단 시점의 RE10K 내부 보고서와 LaTeX 원본을 이 디렉터리에 보존했다. [내부 보고서 PDF](re10k-test-affine-report.pdf) · [LaTeX 원본](re10k-test-affine-report.tex)

SQLite 체크포인트와 집계 파일은 `runs/experiment-02/re10k/test-report/`에 있고, RGB 검토 표본의 인덱스와 라벨은 `runs/experiment-02/re10k/test-audit-sample/`에 있다.

전처리본에서 빠진 클립은 공식 메타데이터의 원본 영상별로 묶는다. 공개로 재생 가능한 영상을 한 편씩 받아, 공식 타임스탬프와 디코딩한 프레임 시각이 일치하는 경우 같은 9뷰·4뷰 비교를 수행한다. 복구 결과는 별도 폴더에 기록한다. 비공개·삭제 영상과 다운로드 오류는 원본별 상태 파일에 담긴다.

~~~sh
python -m reconstruction.re10k_original <catalog> --output <original-run> \
  --yt-dlp <yt-dlp-archive> --yt-python <python-for-yt-dlp> --model <DA3-snapshot>
~~~

# 창고의 두 보조 시점과 지도 보강

[추가 시점별 SDXL 영상·DA2 깊이](index.html) · [같은 카메라에서 3D 월드 비교](viewer.html#C40-01) · [실험 보고서](../../../worldgen-experiments.pdf)

C30과 C31의 카메라 간격은 0.70m다. C40은 C14 중심에서 옆으로 1.25m 떨어진 평가 전용 위치다. C32–39의 16개 방향은 지도에서 비어 있는 영역을 관측한다. 각 카메라의 NPZ에는 SDXL의 최종 RGB, 실제 가이드, 생성 마스크, 시드, 프롬프트, K와 world-to-camera 행렬을 보관했다. 깊이 NPZ에는 동결 DA2 Outdoor Large의 원시 깊이, 적용 척도, RGB 파일의 SHA-256과 모델 가중치 해시를 기록했다.

## 동결 입력으로 CPU 재현

저장소 루트에서 Python, NumPy, SciPy, OpenCV를 설치한 프로젝트 환경으로 실행한다. 아래 실험에는 GPU나 생성 체크포인트가 필요 없다. 출력 경로는 예시다.

~~~sh
evidence=docs/experiment-04/evidence/warehouse-stereo
python -m reconstruction.warehouse_stereo evaluate "$evidence" --parent "$evidence/foreground-proposal.npz" --output /tmp/warehouse-feature-replay
python -m reconstruction.warehouse_budget "$evidence" "$evidence/foreground-proposal.npz" /tmp/warehouse-budget-replay --donors protected
python -m reconstruction.warehouse_budget "$evidence" "$evidence/foreground-proposal.npz" /tmp/warehouse-local-replay --donors local
~~~

세 방식은 같은 입력과 가우시안 106,510개를 쓴다. 단안은 각 영상에서 독립적으로 3D 점을 만든다. 다중 시점은 깊이의 왕복 합의가 있는 위치에서 3D 좌표를 평균한다. 밀도 방식은 같은 후보 중 양쪽 RGB와 깊이에 공통인 경계에 더 많은 점을 배분한다. C14-02 창고 보존율은 7,934개 광선의 동결 DA2 깊이 일치율이다. C40 경계의 최장 연속 길이는 57개 표본 중 깊이와 방향성 RGB 경계가 모두 맞는 최장 구간이다. 합격선은 46개다.

| 방식 | 일치 픽셀 | 창고 보존율 | 창고 자체의 전경 오류 | 옆면 최장 연속 |
|---|---:|---:|---:|---:|
| 기준 월드 | 3,709 | 46.75% | 104 | 24 |
| 단안 깊이 | 4,078 | 51.40% | 291 | 29 |
| 다중 시점 깊이 | 4,029 | 50.78% | 243 | 24 |
| 다중 시점 깊이와 밀도 조절 | 4,046 | 51.00% | 236 | 24 |

[최종 방식별·포즈별 결과](ablation.json), [변경 픽셀과 제거 효과](diagnosis.json), [최초의 국소 재배치 실험](local-ablation.json), [완전 비가시 조건](hidden-ablation.json), [실제 특징점 대응](results.json), [평가 경계 좌표](side-seam.json).

## 지도와 재촬영

배치와 8·12·16m 거리 가정별 결과는 [coverage.json](coverage.json)에 있다. [실제 깊이 비교](ground-depth.json)는 DA2 원시 미터 깊이를 지도 바닥과 대조한다. [격자별 표본](ground-samples.npz)에는 셀의 x,z 좌표와 각 포즈에서 기하적으로 볼 수 있는 셀의 DA2 원시 깊이를 담았다. 평가 전용 C40은 지도 커버리지 분모와 분자에서 제외했다.

로컬의 이전 항구 실행 폴더, 팀 LoRA, SDXL Base와 DA2 체크포인트가 준비돼 있으면 다음 순서로 다시 촬영한다. SDXL 생성은 기존 프로젝트의 Metal 파이프라인을 사용한다. C40의 수동 경계선은 동결 RGB 해시를 확인해야 재사용할 수 있다.

~~~sh
run=runs/experiment-04/harbor-lucid-map/station-first/warehouse-stereo
python -m reconstruction.warehouse_capture prepare
python -m reconstruction.warehouse_capture capture
python -m reconstruction.warehouse_depths "$run"
python -m reconstruction.warehouse_stereo freeze "$run"
~~~

생성에 사용한 팀 LoRA와 SDXL 구성 파일 해시는 [체크포인트 기록](checkpoints.json)에 있다. SDXL의 구조 제어 분기와 DA3 추론은 이번 촬영에서 사용하지 않았다. MVSplat, DepthSplat, TripoSplat의 아이디어와 이번 실험의 차이점은 PDF에 정리했다.

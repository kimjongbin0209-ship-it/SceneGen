"""Assemble measured depth supervision and multi-view fusion results after all renders finish."""

import json

import cv2
import numpy as np

from .harbor_dense_capture import OUT
from .harbor_dense_gallery import summarize

NAMES = {
    "raw": "동결 DA2",
    "metric": "미터 손실",
    "pearson": "미터 + Pearson",
    "pearson_zoom": "미터 + Pearson + 줌",
}


def read(path):
    return json.loads(path.read_text())


def report():
    bank = read(OUT / "cameras.json")["rows"]
    if len(bank) != 1024 or not (OUT / "capture-complete.json").exists():
        raise ValueError("Incomplete capture")
    model = OUT / "metric-depth"
    sel = read(model / "selection.json")
    test = read(model / "test.json")
    paths = [
        ("이전 월드", None),
        ("80장 · 분산", OUT / "world-0080"),
        ("80장 · 근접 5쌍", OUT / "world-0080-paired"),
        ("320장 · 기존 깊이", OUT / "world-0320"),
        ("1,024장 · 기존 깊이", OUT / "world-1024"),
    ]
    paths.extend(
        (f"1,024장 · {NAMES[name]}", OUT / ("world-1024-" + name))
        for name in ("metric", "pearson", "pearson_zoom")
    )
    paths.extend(
        (f"3D 중심 최적화 · {NAMES[name]}", OUT / ("world-1024-fit-" + name))
        for name in ("metric", "pearson", "pearson_zoom")
    )
    for _, path in paths[1:]:
        if not (path / "results.json").exists():
            raise ValueError("Missing evaluation " + str(path))
    base = read(OUT / "world-1024/results.json")
    old = base["scores"]["parent"]
    w = old["warehouse"]
    dense = summarize(base)
    paired = summarize(read(OUT / "world-0080-paired/results.json"))
    fit = summarize(read(OUT / "world-1024-fit-pearson_zoom/results.json"))
    prefit = summarize(
        read(
            OUT
            / ("world-1024" + ("" if sel["chosen"] == "raw" else "-" + sel["chosen"]))
            / "results.json"
        )
    )
    base_pct = 100 * w["matching_depth"] / w["pixels"]
    zoom_effects = [
        f"{zoom}배 {test['pearson'][zoom]['macro']['abs_rel']:.3f} → {test['pearson_zoom'][zoom]['macro']['abs_rel']:.3f}"
        for zoom in ("0.78", "1.0", "1.28")
    ]
    lines = [
        "# 항구의 1,024개 SDXL 시점과 미터 깊이 감독",
        "",
        "[촬영 지도와 RGB-D](index.html) · [3D 월드 비교](viewer.html) · [카메라 행렬이 담긴 촬영본](frames)",
        "",
        f"가우시안 수를 고정했을 때 1,024장과 동결 DA2로 만든 창고의 일치율은 **{dense['warehouse_pct']:.2f}%**였다. 기준 월드에서 {dense['warehouse_pct'] - base_pct:+.2f}%p, 근접 80장 대조군에서 {dense['warehouse_pct'] - paired['warehouse_pct']:+.2f}%p 변했다. 49개 경로 포즈에서는 근접 80장보다 지지 픽셀이 {dense['route_net'] - paired['route_net']:+,}개 변했다.",
        "",
        f"검증에서 고른 깊이 헤드로 융합한 뒤 가우시안 중심을 미터·Pearson·줌으로 최적화하자 창고 일치율이 {prefit['warehouse_pct']:.2f}%에서 **{fit['warehouse_pct']:.2f}%**, 평가 전용 옆면의 최장 연속 길이가 {prefit['side_longest']}에서 **{fit['side_longest']}/57**이 됐다. 원본 대비 보호 벽 추가 가림은 {fit['guard_front']:,}개, 소실은 {fit['guard_lost']:,}개였다.",
        "",
        "Hypersim 시험 2장면 평균에서 깊이 보정 헤드의 줌 증강 전후 AbsRel은 "
        + ", ".join(zoom_effects)
        + "였다. 장면마다 개선 방향이 달라 아래에 각각의 값을 표시했다.",
        "",
        "## 촬영과 비교 조건",
        "",
        "128개 보행 위치마다 가로 화각 80°의 카메라를 45°씩 돌려 8방향을 촬영했다. 본토·부두 117곳, 동쪽 섬 11곳이다. 위치 사이의 최소 간격은 2.55 m다. 각 뷰마다 고유한 시드로 SDXL Base와 팀 LoRA를 실행했다. 지도 조감도의 시점 투영, 기존 3D 렌더, 가까운 앞선 촬영의 깊이 재투영, 같은 위치의 회전 영상을 가이드에 사용했다. SDXL은 512×288에서 16단계 스케줄과 strength 0.64로 실행했고, 384×216 RGB를 저장해 DA2 Metric Outdoor Large의 깊이를 추정했다. 신규 촬영 수에 증강 이미지, 이전 80장, 평가용 C40을 포함하지 않았다.",
        "",
        "모든 조건은 같은 106,510개 가우시안에서 시작한다. 원래 보호 광선과 창고 윤곽을 건드리지 않는 낮은 기여도의 가우시안 중 최대 8,192개를 교체한다. 서로 다른 위치에서 깊이가 10% 이내로 맞고, 왕복 재투영 오차가 1.5픽셀 미만이며, 색·시차 조건도 통과한 표면만 후보로 쓴다. 허용된 총 가우시안 수는 모든 월드에서 같다. 첫 80장은 넓게 흩어진 10곳이다. 근접 80장은 미리 정한 5개 위치 쌍의 촬영을 완성된 뱅크에서 골라 재융합한 대조군이다. 이 부분집합의 가이드에는 뱅크의 앞선 촬영이 반영될 수 있다.",
        "",
        "## 같은 카메라에서 실제 가우시안 렌더 비교",
        "",
        "| 방식 | 창고 일치 / 7,934 | 보존율 | 창고에서 너무 가까움 | C40 경계 일치 / 57 | C40 최장 연속 / 57 | 보호 벽 추가 가림 / 소실 | 49포즈 지지 픽셀 순증 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 이전 월드 | {w['matching_depth']:,} | {100 * w['matching_depth'] / w['pixels']:.2f}% | {w['too_near']} | {old['side']['both']} | {old['side']['longest']} | 0 / 0 | 0 |",
    ]
    for label, path in paths[1:]:
        r = summarize(read(path / "results.json"))
        lines.append(
            f"| {label} | {r['warehouse_px']:,} | {r['warehouse_pct']:.2f}% | {r['warehouse_front']:,} | {r['side_hits']} | {r['side_longest']} | {r['guard_front']} / {r['guard_lost']} | {r['route_net']:+,} |"
        )
    lines.extend(
        [
            "",
            "창고는 C14-02 기준 깊이와 허용 오차 max(0.12 m, 10%) 내에서 일치한 광선이다. C40은 가장 가까운 새 카메라에서 1.37 m 떨어진 평가 전용 옆 시점이다. 동결 SDXL 경계와 DA2 깊이가 동시에 맞는 최장 연속 길이의 기존 기준은 46/57이다. 두 지표 모두 생성 장면의 대리 기준이며 실측 3D 정답은 없다. 보호 집합은 별도 60개 포즈의 329,192개 광선이다. 49포즈의 지지 수는 표면을 렌더할 수 있는 픽셀 수를 측정한다.",
            "",
            "이전 창고 전용 촬영 비교에서는 단일 깊이 4,078/7,934 (51.40%), 다중 깊이 4,029/7,934 (50.78%), 모서리 밀도 조절 4,046/7,934 (51.00%)까지 일치했다. 이때 창고 내부의 너무 가까운 픽셀은 각각 291, 243, 236개로 원본 104개보다 많았다. 이번 전역 촬영은 공통 원본 3,709/7,934에서 다시 시작했다.",
            "",
            "## 지도에서 보이는 면적과 실제 깊이",
            "",
            "![근접 80장과 1,024장의 지도 가시성과 DA2 바닥 깊이 일치도](ground-comparison.png)",
            "",
            "| 촬영 뱅크 | 지도 한 위치 이상 | 지도 두 위치 이상 | DA2 미터 깊이 한 위치 이상 | DA2 미터 깊이 두 위치 이상 |",
            "|---|---:|---:|---:|---:|",
            "| 이전 39위치·80포즈 | 94.0% | 52.2% | 34.5% | 2.1% |",
        ]
    )
    for label, path in paths[1:5]:
        rec = read(path / "results.json")
        d = rec["coverage"]
        num = d["cells"]
        vals = [
            d[k][v] / num * 100 for k in ("geometric", "raw_depth") for v in ("1", "2")
        ]
        lines.append(
            "| " + label + " | " + " | ".join(f"{x:.1f}%" for x in vals) + " |"
        )
    lines.extend(
        [
            "",
            "분모는 보행 가능한 0.5 m 격자 4,879개이다. 건물 가림과 12 m 범위를 적용하고 같은 위치의 여러 방향은 한 번만 센다. 깊이 측정은 뷰별 척도 보정 전의 DA2 추정값과 가상 바닥 깊이가 max(0.3 m, 20%) 이내로 일치하는지 검사한다. 바닥 위 물체나 생성 경관과 배치도의 차이도 이 수치를 낮출 수 있다.",
            "",
            "| 1,024장 깊이 모델 | 두 위치 이상에서 지도 바닥과 일치 | 뷰별 척도 정렬 뒤 |",
            "|---|---:|---:|",
        ]
    )
    for label, path in paths[4:8]:
        cov = read(path / "results.json")["coverage"]
        rates = [
            100 * cov[k]["2"] / cov["cells"]
            for k in ("corrected_depth", "aligned_depth")
        ]
        lines.append(f"| {label} | {rates[0]:.1f}% | {rates[1]:.1f}% |")
    lines.extend(
        [
            "",
            "| 1,024장 깊이 모델 | 두 위치 이상에서 검증한 표본 | 검증 후 고유 복셀 | 모서리 후보 | 벽 보호 통과 | 모서리에 실제 배정 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, path in paths[4:8]:
        counts = read(path / "results.json")["fusion"]
        keys = (
            "verified_samples",
            "unique_voxels",
            "tested_corner",
            "safe_corner",
            "corner_inserted",
        )
        lines.append(
            "| " + label + " | " + " | ".join(f"{counts[k]:,}" for k in keys) + " |"
        )
    lines.extend(
        [
            "",
            "| 49개 평가 포즈의 실제 렌더 | 추가로 채운 픽셀 | 새로 빈 픽셀 | 지도 바닥 깊이와 맞는 광선 / 투영한 바닥 광선 |",
            "|---|---:|---:|---:|",
        ]
    )
    route = base["route"]
    floor_total = sum(p["floor_projected"] for p in route)
    lines.append(
        f"| 이전 월드 | 0 | 0 | {sum(p['floor_before'] for p in route):,} / {floor_total:,} |"
    )
    for label, path in paths[2:]:
        rec = read(path / "results.json")
        s = summarize(rec)
        floor = sum(p["floor_after"] for p in rec["route"])
        lines.append(
            f"| {label} | {s['route_gain']:,} | {s['route_loss']:,} | {floor:,} / {floor_total:,} |"
        )
    lines.extend(
        [
            "",
            "## Hypersim의 미터 깊이와 줌 감독",
            "",
            "![두 시험 장면의 중앙 프레임을 3개 화각으로 관측한 정답 깊이와 네 모델의 예측](metric-depth-comparison.png)",
            "",
            "공식 분할의 학습 4장면 63프레임, 검증 2장면 31프레임, 시험 2장면 32프레임을 썼다. 동결 DA2 위의 작은 잔차 CNN을 같은 초기 가중치와 같은 프레임 순서로 각각 600회 학습했다. 광학 줌은 원본 RGB-D에서 초점거리를 0.78, 1.00, 1.28배로 바꾸고 실제로 관측된 범위를 새 내부행렬로 샘플링한다. 카메라 중심과 축 깊이의 미터 단위는 유지하고 줌한 RGB마다 DA2를 새로 실행했다. Pearson 보조 손실은 이미지별 유효 픽셀의 1−r이다. 일정 배율과 오프셋에서도 r이 같으므로 미터 단위 Huber 오차와 로그 깊이 오차를 함께 최적화했다.",
            "",
            f"기본 화각의 검증 장면 평균 AbsRel로 선택한 헤드는 **{NAMES[sel['chosen']]}**이다. 아래는 모델 선택 뒤 측정한 시험 장면 평균이다.",
            "",
            "| 감독 | 줌 | AbsRel ↓ | MAE (m) ↓ | RMSE (m) ↓ | Pearson r ↑ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, data in test.items():
        for zoom in ("0.78", "1.0", "1.28"):
            r = data[zoom]["macro"]
            lines.append(
                f"| {NAMES[name]} | {zoom} | {r['abs_rel']:.3f} | {r['mae_m']:.3f} | {r['rmse_m']:.3f} | {r['pearson']:.3f} |"
            )
    lines.extend(
        [
            "",
            "[검증 장면별 전체 지표](metric-depth/selection.json) · [시험 장면별 전체 지표](metric-depth/test.json) · [프레임별 원본 측정값](metric-depth/test-frames.json)",
            "",
            "| 시험 장면 | 줌 | 미터 손실 AbsRel | + Pearson | + Pearson·줌 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for scene in sorted(test["metric"]["1.0"].keys() - {"macro"}):
        for zoom in ("0.78", "1.0", "1.28"):
            vals = [
                test[arm][zoom][scene]["abs_rel"]
                for arm in ("metric", "pearson", "pearson_zoom")
            ]
            lines.append(
                f"| {scene} | {zoom} | " + " | ".join(f"{v:.3f}" for v in vals) + " |"
            )
    lines.extend(
        [
            "",
            "## 3D 가우시안의 깊이 감독",
            "",
            "검증에서 선택된 같은 헤드로 1,024장을 융합한 월드에서 시작해 새 가우시안 중심만 움직였다. 고정한 투영 면적과 투과율로 가중 기대 깊이를 미분하고, 실제 측정은 전체 가우시안을 다시 정렬·렌더했다. 세 조건은 같은 포즈·에폭·초기값을 사용한다. 줌아웃에서 옆 여백은 같은 위치의 인접 방향 RGB-D로 채우고 관측되지 않은 상하 여백은 손실에서 제외한다. 훈련 뒤 보호 광선을 침범하는 이동은 되돌린다. C40은 깊이 감독, 교체 대상 선택, 융합 판단에 들어가지 않는다.",
            "",
        ]
    )
    f = read(OUT / "world-1024-fit-pearson_zoom/results.json")
    lines.append(
        f"최종 3D 감독의 공통 유효 학습 포즈는 {f['common_training_poses']}개다. 줌 조건은 에폭당 {f['rays_per_epoch']:,}개의 깊이 광선으로 3에폭 최적화했다. [3D 최적화와 보호 광선의 상세 결과](world-1024-fit-pearson_zoom/results.json)"
    )
    lines.extend(
        [
            "",
            "항구에는 실측 정답 깊이가 없어 기존 3D 표면과 맞춘 DA2 추정값을 감독 신호로 사용했다. 실내 Hypersim 시험표만 미터 정답과의 오차를 보여준다. 항구의 대리 지표는 SDXL이 여러 시점에서 같은 건물을 그렸는지까지 보장하지 않는다.",
            "",
            "![기존 월드와 근접 80장, 1,024장, 줌 감독의 창고와 옆면 렌더](warehouse-comparison.png)",
            "",
            "## 선행 연구와 적용 범위",
            "",
            "FSGS는 단안 깊이와 가우시안 렌더 깊이의 상관을 기하 제약으로 사용했다. 여기서는 유효 광선의 Pearson 손실과 미터 깊이 Huber 손실을 함께 적용해 표면의 상대적 기복과 절대 거리를 각각 감독했다. [FSGS, ECCV 2024](https://zehaozhu.github.io/FSGS/)",
            "",
            "Chung 등은 단안 깊이의 척도와 오프셋을 희소 SfM 관측에 맞춘 뒤 3D 가우시안을 감독했다. 항구에서는 기존 렌더의 신뢰 영역에서 뷰별 배율을 구하고, 기하·색 검증을 통과한 후보에만 새 가우시안을 배정했다. [Depth-Regularized Optimization for 3D Gaussian Splatting in Few-Shot Images](https://arxiv.org/abs/2311.13398)",
            "",
            "DA2의 공식 미터 모델은 실내용에 Hypersim, 실외용에 Virtual KITTI 2를 사용했다. 항구에 사용하던 실외용 모델을 모든 조건에서 동결해 깊이 보정 학습의 효과를 비교했다. [Depth Anything V2 공식 미터 모델](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)",
        ]
    )
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    order = [
        ("Before", OUT / "world-1024/parent"),
        ("80 paired", paths[2][1] / "result"),
        ("1024 raw", OUT / "world-1024/result"),
        ("1024 + fit/zoom", OUT / "world-1024-fit-pearson_zoom/result"),
    ]
    strips = []
    for tag, (x, y, w, h) in [
        ("warehouse", (0, 98, 168, 76)),
        ("side", (119, 95, 168, 76)),
    ]:
        parts = []
        for name, prefix in order:
            img = cv2.imread(str(prefix) + "-" + tag + ".png")[y : y + h, x : x + w]
            tile = cv2.copyMakeBorder(
                cv2.resize(img, None, fx=1.5, fy=1.5),
                24,
                0,
                1,
                1,
                cv2.BORDER_CONSTANT,
                value=(244, 244, 239),
            )
            cv2.putText(tile, name, (6, 17), 0, 0.48, (37, 55, 43), 1, cv2.LINE_AA)
            parts.append(tile)
        strips.append(np.hstack(parts))
    cv2.imwrite(str(OUT / "warehouse-comparison.png"), np.vstack(strips))


if __name__ == "__main__":
    report()

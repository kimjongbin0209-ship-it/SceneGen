"""Publish the frozen C40 comparison, matched camera traces and XYZ ablation."""

import json
import re

import cv2
import numpy as np

from .gaussian_cpu import fragments
from .harbor_dense_capture import EVIDENCE, write_json
from .harbor_surface_audit import RAW, ROOT, ZOOM, trace
from .town import load_world
from .town_viewer import encode_world, write_viewer
from .warehouse_budget import observation

ARMS = {
    "raw": ("원본 DA2", RAW),
    "zoom": ("줌 깊이", ZOOM),
    "raw-shape-zoom-scale": ("원본 깊이 형상 + 줌 척도", ROOT / "raw-shape-zoom-scale"),
    "zoom-shape-raw-scale": ("줌 깊이 형상 + 원본 척도", ROOT / "zoom-shape-raw-scale"),
    "full-local-depth": (
        "같은 표면의 국소 깊이를 반영한 전체 융합",
        ROOT / "full-local-depth",
    ),
    "prune-only": ("기존 창고 배정을 철회", ROOT / "prune-only"),
    "match-only": ("확인한 표면만 융합 · 전역 척도", ROOT / "match-only"),
    "local-aligned": ("확인한 표면만 융합 · 국소 척도", ROOT / "local-aligned"),
    "local-xyz-on": ("국소 표면 2개 · XYZ 학습", ROOT / "local-xyz-on"),
    "local-xyz-stop": ("국소 표면 2개 · XYZ 고정", ROOT / "local-xyz-stop"),
    "full-xyz-on": ("전체 국소 보정 월드 · XYZ 학습", ROOT / "full-xyz-on"),
    "full-xyz-stop": ("전체 국소 보정 월드 · XYZ 고정", ROOT / "full-xyz-stop"),
}


def read(path):
    return json.loads(path.read_text())


def figures(worlds, results):
    cam, ref, _, _ = observation(EVIDENCE, "C40-01")
    panels = [
        ("C40 reference", None),
        ("Raw DA2", "raw"),
        ("Zoom depth", "zoom"),
        ("Local surface", "local-aligned"),
        ("Full XYZ on", "full-xyz-on"),
        ("Full XYZ stop", "full-xyz-stop"),
    ]
    tiles = []
    pts = results["points_xy"]
    for name, key in panels:
        if key:
            img = cv2.imread(str(ARMS[key][1] / "result-side.png"))
            cond = results["conditions"][key]
        else:
            img = cv2.cvtColor(ref, cv2.COLOR_RGB2BGR)
        crop = img[96:171, 124:172]
        tile = np.full((266, 159, 3), (245, 246, 242), "u1")
        tile[38:263, 6:150] = cv2.resize(
            crop, (144, 225), interpolation=cv2.INTER_NEAREST
        )
        cv2.putText(tile, name, (4, 16), 0, 0.49, (35, 50, 43), 1, cv2.LINE_AA)
        if key:
            cv2.putText(
                tile,
                f"Longest  {cond['longest']} / 57",
                (4, 32),
                0,
                0.40,
                (35, 50, 43),
                1,
                cv2.LINE_AA,
            )
            for (_, y), ok in zip(pts, cond["both_bits"], strict=True):
                line = 38 + (y - 96) * 3
                tile[line : line + 3, 151:158] = (100, 152, 45) if ok else (79, 83, 210)
        tiles.append(tile)
    cv2.imwrite(str(ROOT / "seam-comparison.png"), np.hstack(tiles))
    base = worlds["prune-only"]
    fit = worlds["local-aligned"]
    sel = np.flatnonzero((base.means != fit.means).any(1))
    px, _, _, _ = fragments(fit.take(sel), cam)
    band = np.zeros((cam.height, cam.width), bool)
    for x, y in pts:
        band[y - 2 : y + 3, x - 2 : x + 3] = True
    return {
        "accepted": len(sel),
        "projected_uv": cam.project(fit.means[sel])[0].tolist(),
        "trace_window_intersections": int(band.ravel()[px].sum()),
    }


def viewer():
    payload = json.loads(
        re.search(
            r'<script type="application/json" id="town-data">(.*?)</script>',
            (EVIDENCE / "viewer.html").read_text(),
            re.DOTALL,
        )[1]
    )
    models = (
        "raw",
        "zoom",
        "full-local-depth",
        "prune-only",
        "local-aligned",
        "full-xyz-on",
        "full-xyz-stop",
    )
    pose = read(EVIDENCE / "pair.json")["heldout"]["pose"]
    with np.load(EVIDENCE / "anchor.npz") as f:
        front = f["pose"].tolist()
    payload.update(
        title="항구 창고 · 국소 깊이와 XYZ 비교",
        scenes={k: encode_world(ARMS[k][1] / "world.npz") for k in models},
        sceneLabels={k: ARMS[k][0] for k in models},
        initialScene="local-aligned",
        stations=[["C40-01", pose], ["C14-02", front]],
        initialStation="C40-01",
        stationLinks=True,
        referenceGallery="../index.html",
    )
    write_viewer(payload, ROOT / "viewer.html")


def report():
    datasets = {k: read(p / "results.json") for k, (_, p) in ARMS.items()}
    worlds = {k: load_world(p / "world.npz")[0] for k, (_, p) in ARMS.items()}
    traces = trace(worlds)
    contact = figures(worlds, traces)
    write_json(
        ROOT / "seam-traces.json", {**traces, "strict_accepted_contact": contact}
    )
    evidence = read(ROOT / "source-evidence.json")
    d = read(ROOT / "local-diagnosis.json")
    lines = [
        "# 창고 옆면의 깊이 척도, 표면 대응과 XYZ 고정 실험",
        "",
        "[같은 C40에서 3D 월드 전환](viewer.html) · [1,024개 원본 RGB-D](../index.html) · [57개 지점의 개별 판정](seam-traces.json)",
        "",
        f"국소 정렬을 적용한 전체 재융합은 {datasets['full-local-depth']['scores']['result']['side']['longest']}/57, 검증된 표면만 남긴 조건은 {datasets['local-aligned']['scores']['result']['side']['longest']}/57이었다. 동일한 색 학습에서 전체 신규 가우시안의 XYZ를 열면 {datasets['full-xyz-on']['scores']['result']['side']['longest']}/57, 고정하면 {datasets['full-xyz-stop']['scores']['result']['side']['longest']}/57이었다. 벽 보호 조건은 모든 조건에서 충족했다. 옆면 통과 기준에는 도달하지 못했다.",
        "",
        "동일한 SDXL RGB 1,024장, 카메라 128곳, 원래 가우시안 106,510개를 모든 조건에 사용했다. C40의 RGB·깊이·윤곽은 실패 원인 분석과 최종 평가에만 사용했다. 카메라 선택과 국소 정렬은 지도, 기존 정면 C14 창고 영역, 1,024장의 촬영만 사용했다. 통과 조건은 C40 연속 길이 47/57 이상과 기존 60개 포즈, 329,192개 보호 광선의 추가 전경 침범 0개다.",
        "",
        "## 38에서 14로 끊긴 구간",
        "",
        "원본 깊이에서 6–43번이 연속 통과했다. 줌 깊이에서는 20–30번에서 윤곽이 끊겨 6–19번과 31–43번이 남았다. 두 렌더에서 깊이만 통과한 지점 수는 각각 39/57이다. 두 렌더의 5×5 창에서 깊이 판정과 방향성 색 경계 판정을 교차시켰다. 원본 깊이 판정과 줌 윤곽은 14/57, 줌 깊이 판정과 원본 윤곽은 38/57이다.",
        "",
        f"끊긴 구간의 고유 렌더 광선 75개에서 신규 가우시안의 합성 가중치 비중은 {evidence['lost_window_gaussians']['raw']['new_weight_fraction']:.1%}에서 {evidence['lost_window_gaussians']['zoom']['new_weight_fraction']:.1%}로 늘었다. 두 조건에서 신규 가우시안 19개가 색에 기여했으나 위치와 기여도가 바뀌었다. [가중치와 위치](source-evidence.json)",
        "",
        "![C40의 창고 모서리. 오른쪽 띠는 각 높이의 깊이와 윤곽 동시 통과를 녹색으로 표시한다.](seam-comparison.png)",
        "",
        "## 척도와 생성된 윤곽의 구분",
        "",
        "각 뷰의 깊이 지도를 유효 픽셀 중앙값으로 나눠 형상을 고정하고, 상대 조건의 정렬 후 중앙값을 곱한 뒤 후보 생성부터 다시 실행했다. 원본 형상에 줌 척도를 주면 38→18, 줌 형상에 원본 척도를 주면 14→24였다. 뷰별 배율과 뷰 내부 깊이 형상 모두가 융합 결과에 영향을 미쳤고, 두 효과는 비선형이다. [척도 교환 결과](scale-audit.json)",
        "",
        f"C40 기준 깊이에서 역투영한 20–30번을 입력 카메라에서 다시 찾았다. 시차 2.5–40°로 보이는 지점·위치 조합 {evidence['lost']['ray_station_pairs']}개 중 두 깊이 추정이 모두 기준의 15% 또는 0.20m 이내인 조합은 {evidence['lost']['depth_compatible']}개, 서로 다른 위치는 {evidence['lost']['depth_compatible_stations']}곳이었다. 이들 {evidence['lost']['patch_agrees']}개 모두 참조 경계와 패치 모양이 맞았다. 두 추정이 모두 더 가까운 조합은 {evidence['lost']['likely_occluded']}개, 판정 유보는 {evidence['lost']['indeterminate']}개다. 이는 생성된 C40 참조를 이용한 사후 검사이고 실측 가시성 정답은 없다. 관측이 뒷받침되는 부분에서 SDXL이 서로 다른 모서리를 그렸다는 증거는 없었다.",
        "",
        "## 같은 표면만으로 국소 깊이 보정",
        "",
        "창고 배치도와 기존 정면 관측이 표시한 공간에서 서로 다른 광학 중심의 카메라 쌍을 구했다. 카메라를 수평 스테레오로 정렬하고 11×11 RGB 패치를 독립적으로 양방향 탐색했다. 상관 0.84, 두 번째 피크와 차이 0.06, 왕복 오차 0.85픽셀, 색·시차 검사를 통과해야 했다. 후보 주변에서도 전체 시차 범위를 다시 검색했다. 같은 방향의 다른 거리 물체를 분리하기 위해 가까운 독립 패치 3개 이상이 지지하는 국소 면에서만 뷰별 척도를 추정했다. 평가할 패치는 자신의 배율 계산에서 제외했다. 같은 창의 겹친 픽셀도 배제했다.",
        "",
        f"실제 대응 {d['tracks']}개 중 국소 기하 지지 {d['supported_true']}개, 독립 척도를 구한 대응은 {d['calibration_patches']}개였다. 음성 대조로 대응 행을 23픽셀 틀었을 때도 {d['negative_tracks']}개가 패치 검사를, {d['supported_null']}개가 국소 기하 검사를 통과했다. 반복 무늬로 인한 거짓 대응이 남을 수 있다. 27개 대응의 양쪽 관측에서 삼각측량 깊이 대비 상대 오차 중앙값은 전역 {d['heldout_patch_errors']['global'][1]:.1%}, 국소 {d['heldout_patch_errors']['local'][1]:.1%}였다. [독립 패치 오차](local-diagnosis.json) · [카메라 쌍별 판정](matching.json)",
        "",
        f"깊이만 역투영했을 때 1.5픽셀 왕복 조건을 통과한 대응은 국소 보정 뒤에도 0개였다. 독립 RGB 특징의 양쪽 픽셀과 보정된 미터 깊이를 함께 최소제곱으로 풀자 22개가 양쪽 1.5픽셀 및 깊이 10% 허용 범위를 통과했다. 중복을 제거한 20개 중 기존 보호 광선과 정면 창고 보호를 통과한 가우시안은 2개였다. 둘 다 D014-01·D125-01에서 왔고 C40의 57개 윤곽 검사 창과 겹친 프래그먼트는 {contact['trace_window_intersections']}개였다. [후보 단계별 수](construction.json)",
        "",
        "전체 융합 조건은 8개 뷰의 색·깊이가 연속적인 2,559픽셀에만 국소 배율을 반영한 뒤 1,024장 전체 파이프라인을 다시 실행했다. 엄격한 국소 조건에서는 기존 줌 월드의 창고 배정 153개를 철회하고 검증된 표면으로 교체했다. 비어 있는 할당은 기여도가 낮아 처음 제외됐던 원래 가우시안으로 복원했다. 철회만 한 대조군을 별도로 렌더해 신규 두 표면의 효과를 구분했다.",
        "",
        "## 같은 포즈에서 실제 렌더 비교",
        "",
        "| 조건 | 깊이 지지 / 57 | 색 경계 / 57 | 둘 다 통과 / 57 | 최장 연속 / 57 | 창고 정면 일치 / 7,934 | 60포즈 벽 추가 가림 / 소실 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, (name, _) in ARMS.items():
        r = datasets[k]
        v = r["scores"]["result"]
        a = v["side"]
        g = r["guards"]
        if (
            len(g) != 60
            or sum(q["rays"] for q in g) != 329192
            or len(worlds[k]) != 106510
        ):
            raise ValueError("Changed evaluation protocol")
        assert a == {field: traces["conditions"][k][field] for field in a}
        lines.append(
            f"| {name} | {a['depth_support']} | {a['appearance_edge']} | {a['both']} | **{a['longest']}** | {v['warehouse']['matching_depth']:,} | {sum(x['nearer'] for x in g)} / {sum(x['lost'] for x in g)} |"
        )
    on, off = [datasets[k] for k in ("full-xyz-on", "full-xyz-stop")]
    a = on["thickness"]
    b = off["thickness"]
    lines += [
        "",
        "## XYZ 그래디언트 차단",
        "",
        f"전체 국소 보정 월드의 새 가우시안 8,192개에서 같은 초기값, {on['training_poses']}개 학습 포즈, 에폭당 {on['rays_per_epoch']:,}개 유효 광선, 3에폭, 미터·Pearson 깊이와 RGB 손실을 사용했다. 원래 가우시안과 공분산을 고정했다. 두 조건의 RGB 최종값이 수치적으로 동일함을 확인했다. XYZ 학습 시 {on['moved']:,}개 중심이 이동했고, 고정 시 {off['moved']}개가 이동했다. 최대 이동량은 각각 {on['max_shift_m']:.3f}m, {off['max_shift_m']:.3f}m였다.",
        "",
        f"전체 월드에서 반경 1.5m 내 9개의 인접 중심이 정의하는 국소 법선 방향 두께를 비교했다. 유효 그룹 {a['groups']:,}개에서 XYZ 학습 후/전 두께 비의 10·50·90백분위는 {a['p10_median_p90']}이고 고정 시 {b['p10_median_p90']}였다. 창고 부피 안의 유효 그룹은 {on['warehouse_thickness']['groups']}개여서 창고 자체의 체계적 평탄화는 이 측정으로 단정할 수 없다. 중심 고정은 초기 융합 깊이의 오차를 보정하지 않는다.",
        "",
        "[전체 XYZ 학습 결과](full-xyz-on/results.json) · [전체 XYZ 고정 결과](full-xyz-stop/results.json) · [두 신규 표면의 접촉 검사](seam-traces.json)",
        "",
        "재현 모듈은 worldgen의 reconstruction 아래에 있다. 같은 데이터에서 harbor_surface_tracks, harbor_surface_fusion, harbor_surface_gradients 순서로 국소 깊이와 좌표 실험을 실행한다. 척도 교환과 검사 창의 근거는 harbor_surface_audit, harbor_surface_evidence 순서로 계산한다. 마지막으로 harbor_surface_report가 각 월드의 C40을 다시 렌더해 저장된 수치를 검증하고 뷰어를 내보낸다.",
    ]
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")
    viewer()


if __name__ == "__main__":
    report()

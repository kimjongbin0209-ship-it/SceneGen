"""Export the source-detail and held-out endpoint comparisons from measured artifacts."""

import json
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .gaussian_cpu import fragments, render
from .geometry import pixels_at
from .harbor_dense_capture import EVIDENCE, write_json
from .harbor_endpoint_capture import (
    BASE,
    OUT,
    SOURCES,
    auxiliary,
    load_sources,
    visible,
)
from .harbor_surface_audit import RAW
from .keyframe_mask import optical_center
from .town import load_world
from .town_viewer import encode_world, write_viewer
from .warehouse_budget import observation, seam_samples

MODES = {
    "standard-joint": "512 공동 생성",
    "high-independent": "1280 각 뷰 독립 생성",
    "high-joint-downsampled": "1280 공동 생성 후 512 대응",
    "high-joint": "1280 공동 생성·대응",
    "outline-joint": "1280 경계 강조 참조로 공동 생성",
    "directional-joint": "1280 경계 강조 · AX1 디테일 유지",
}


def read(path):
    return json.loads(path.read_text())


def inspect_references(plan):
    """Compare the same source-defined crop on the same display grid, before/after display sharpening."""
    sources = load_sources()
    images = {}
    measures = {}
    for name, (_, rgb, _), (x, _, _) in zip(
        SOURCES, sources, plan["source_landmarks_x_top_bottom"], strict=True
    ):
        original = Image.fromarray(rgb)
        original.save(OUT / (name + "-source.png"))
        standard = Image.open(OUT / "standard" / (name + "-reference.png")).convert(
            "RGB"
        )
        high = Image.open(OUT / "high" / (name + "-reference.png")).convert("RGB")
        crisp = high.filter(
            ImageFilter.UnsharpMask(radius=1.6, percent=150, threshold=3)
        )
        crisp.save(OUT / "high" / (name + "-crisp.png"))
        images[name] = []
        measures[name] = {}
        for label, im in [
            ("source", original),
            ("512", standard),
            ("1280", high),
            (
                "outline",
                Image.open(OUT / "outline" / (name + "-reference.png")).convert("RGB"),
            ),
        ]:
            normalized = im.resize(high.size, Image.Resampling.LANCZOS)
            s = high.width / rgb.shape[1]
            crop = normalized.crop(
                tuple(round(v * s) for v in [x - 33, 73, x + 33, 146])
            )
            images[name].append(crop)
            gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
            grad = np.hypot(
                cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            )
            measures[name][label] = round(float(np.percentile(grad[3:-3, 3:-3], 90)), 2)
    rows = list(images.values())
    w, h = rows[0][0].size
    canvas = Image.new("RGB", ((w + 8) * 4 + 12, 40 + (h + 30) * 2), "#faf9f4")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except OSError:
        font = ImageFont.load_default()
    for j, title in enumerate(
        [
            "Source   384 x 216",
            "SDXL   512 x 288",
            "SDXL   1280 x 720",
            "1280   contour contrast",
        ]
    ):
        draw.text((8 + j * (w + 8), 6), title, font=font, fill="#24312e")
    for i, (name, row) in enumerate(images.items()):
        y = 34 + i * (h + 30)
        draw.text((8, y), name, font=font, fill="#354b42")
        for j, tile in enumerate(row):
            canvas.paste(tile, (8 + (w + 8) * j, y + 21))
    canvas.save(OUT / "reference-detail.jpg", quality=93)
    write_json(
        OUT / "reference-detail.json",
        {
            "statistic": "P90 luminance Sobel magnitude in the same rendered 1280-wide crop, display-only, no ground truth",
            "views": measures,
        },
    )
    return measures


def endpoint_audit(plan, results):
    """Inspect C40 target depths after freezing the trial worlds. Never feed these estimates back."""
    from .harbor_endpoint_stereo import CONDITIONS

    cam, _, _, z = observation(EVIDENCE, "C40-01")
    pts, order = seam_samples(read(EVIDENCE / "side-seam.json")["vertices"])
    pts = pts[np.argsort(order)]
    x, y = pts.T
    xyz = optical_center(cam) + cam.rays()[y, x] * z[y, x, None]
    cams = [auxiliary(row, (512, 288)) for row in plan["pair"]]
    parent = load_world(BASE)[0]
    checks = []
    matrix = {}
    for n, c in enumerate(cams):
        mask = cv2.imread(str(OUT / "standard" / f"mask-{n}.png"), 0) > 0
        uv, depth = c.project(xyz)
        pix, inside = pixels_at(uv, c)
        in_mask = inside & (depth > 0.5) & mask[pix[:, 1], pix[:, 0]]
        clear = visible(c, render(parent, c), xyz)
        checks.append((in_mask, clear))
    for name, (folder, _, w) in CONDITIONS.items():
        if name not in ("standard-joint", "high-joint"):
            continue
        cc = [auxiliary(p, (w, w * 9 // 16)) for p in plan["pair"]]
        matrix[folder + "_K"] = np.stack([c.intrinsic for c in cc])
        matrix[folder + "_W2C"] = np.stack([c.world_to_camera for c in cc])
    np.savez_compressed(OUT / "camera-matrices.npz", **matrix)
    missing = ~np.array(results["parents"]["xyz-stop"]["depth_bits"], bool)
    groups = {
        "upper_missing": missing & (np.arange(len(pts)) < len(pts) // 2),
        "steps_20_30": (np.arange(len(pts)) >= 19) & (np.arange(len(pts)) < 30),
        "lower_missing": missing & (np.arange(len(pts)) >= len(pts) // 2),
    }
    measured = {}
    inside = checks[0][0] & checks[1][0]
    clear = checks[0][1] & checks[1][1]
    for key, g in groups.items():
        measured[key] = {
            "count": int(g.sum()),
            "in_both_masks": int((inside & g).sum()),
            "both_predicted_clear_in_mask": int((g & inside & clear).sum()),
            "median_xz_offset_m": round(
                float(
                    np.median(
                        np.linalg.norm(xyz[g][:, [0, 2]] - plan["proxy_xz"], axis=1)
                    )
                ),
                3,
            )
            if g.any()
            else None,
        }
    write_json(OUT / "endpoint-audit.json", measured)
    return measured


def gallery():
    def section(title, cards):
        return (
            "<h2>"
            + title
            + '</h2><div class="cards">'
            + "".join(
                f'<figure><a href="{p}"><img loading="lazy" src="{p}" alt="{label}"></a><figcaption>{label}</figcaption></figure>'
                for p, label in cards
            )
            + "</div>"
        )

    sections = []
    native = [
        (f"native-references/{name}.png", f"{name} · 1536 × 864") for name in SOURCES
    ]
    if all((OUT / path).is_file() for path, _ in native):
        sections.append(section("지도와 포즈에서 직접 생성한 SDXL 원본", native))
    if (OUT / "native-references/world/viewer.html").is_file():
        sections.append(
            '<nav><a href="native-references/world/viewer.html">고해상도 참조로 만든 3D 월드 열기</a></nav>'
        )
    for name in SOURCES:
        sections.append(
            section(
                name,
                [
                    (f"{name}-source.png", "기존 입력 · 384 × 216"),
                    (f"standard/{name}-reference.png", "SDXL · 512 × 288"),
                    (f"high/{name}-reference.png", "SDXL · 1280 × 720"),
                    (f"outline/{name}-reference.png", "경계 강조 · 융합 입력"),
                    (f"high/{name}-crisp.png", "표시용 선명화 · 1280 × 720"),
                ],
            )
        )
    for n in range(2):
        sections.append(
            section(
                f"보조 시점 AX{n + 1}",
                [
                    (f"high/guide-{n}.png", "고해상도 인페인팅 입력"),
                    (f"standard/joint-{n}.png", "공동 생성 · 512 × 288"),
                    (f"high/independent-{n}.png", "독립 생성 · 1280 × 720"),
                    (f"high/joint-{n}.png", "공동 생성 · 1280 × 720"),
                    (f"outline/joint-{n}.png", "경계 강조 참조로 공동 생성"),
                    (f"directional/joint-{n}.png", "AX1 디테일을 유지한 공동 생성"),
                ],
            )
        )
    (OUT / "index.html").write_text(
        """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>창고 모서리 참조 이미지</title><style>
body{max-width:1400px;margin:24px auto;padding:0 20px 50px;background:#f8f8f3;color:#192b29;font:16px system-ui,sans-serif}h1{font-size:30px;margin-bottom:8px}h2{font-size:21px;margin:32px 0 10px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:12px}figure{margin:0}img{width:100%;height:auto;display:block;aspect-ratio:16/9}figcaption{margin-top:5px;font-size:14px}a{color:#245f52}
</style><main><h1>창고 모서리 참조 이미지</h1><p>이미지를 누르면 원본 크기로 열립니다. 표시용 선명화는 3D 융합에서 제외했습니다.</p><nav><a href="reference-detail.jpg">같은 영역 확대 비교</a> · <a href="viewer.html">C40 월드 뷰어</a> · <a href="report.md">실험 보고서</a></nav>"""
        + "".join(sections)
        + "</main></html>"
    )


def viewer():
    payload = json.loads(
        re.search(
            r'<script type="application/json" id="town-data">(.*?)</script>',
            (EVIDENCE / "viewer.html").read_text(),
            re.DOTALL,
        )[1]
    )
    models = {
        "base": ("기존 XYZ 고정", BASE),
        "standard": ("512 공동", OUT / "xyz-stop-standard-joint/world.npz"),
        "directional": (
            "1280 경계 강조 · AX1 유지",
            OUT / "xyz-stop-directional-joint/world.npz",
        ),
        "joint": ("1280 공동", OUT / "xyz-stop-high-joint/world.npz"),
        "outline": ("1280 경계 강조", OUT / "xyz-stop-outline-joint/world.npz"),
        "raw": ("원본 DA2", RAW / "world.npz"),
        "raw_joint": ("원본 DA2 + AX1 유지", OUT / "raw-directional-joint/world.npz"),
    }
    with np.load(EVIDENCE / "anchor.npz") as f:
        front = f["pose"].tolist()
    payload.update(
        title="항구 창고 · 해상도와 보조 카메라",
        scenes={k: encode_world(p) for k, (_, p) in models.items()},
        sceneLabels={k: label for k, (label, _) in models.items()},
        initialScene="directional",
        stations=[
            ["C40-01", read(EVIDENCE / "pair.json")["heldout"]["pose"]],
            ["C14-02", front],
        ],
        initialStation="C40-01",
        stationLinks=True,
        referenceGallery="index.html",
    )
    write_viewer(payload, OUT / "viewer.html")


def seam_figure(result):
    _, ref, _, _ = observation(EVIDENCE, "C40-01")
    points, order = seam_samples(read(EVIDENCE / "side-seam.json")["vertices"])
    points = points[np.argsort(order)]
    x0, y0 = points.min(0) - [20, 8]
    x1, y1 = points.max(0) + [21, 9]
    box = (int(x0), int(y0), int(x1), int(y1))
    panels = [("C40 reference", Image.fromarray(ref), None)]
    for name, label in [
        ("xyz-stop", "XYZ fixed"),
        ("xyz-stop-high-joint", "1280 joint"),
        ("xyz-stop-directional-joint", "1280 anchored"),
        ("raw", "Raw depth"),
        ("raw-directional-joint", "Raw + anchored"),
    ]:
        existing = name in result["parents"]
        im = Image.open(
            OUT / (name + "-before.png") if existing else OUT / name / "result-side.png"
        )
        row = (result["parents"] if existing else result["trials"])[name]
        panels.append((label, im, row))
    w, h = (x1 - x0) * 3, (y1 - y0) * 3
    step = w + 17
    sheet = Image.new("RGB", (len(panels) * step + 8, h + 55), "#faf9f3")
    draw = ImageDraw.Draw(sheet)
    for i, (label, im, row) in enumerate(panels):
        start = 8 + step * i
        draw.text((start, 6), label, fill="#25352f")
        if row:
            draw.text((start, 22), f"{row['longest']} / 57", fill="#25352f")
        sheet.paste(im.crop(box).resize((w, h), Image.Resampling.NEAREST), (start, 44))
        if row:
            for (_, y), hit in zip(points, row["bits"], strict=True):
                y = 44 + 3 * (y - y0)
                draw.rectangle(
                    (start + w + 1, y, start + w + 7, y + 2),
                    fill="#419669" if hit else "#c66553",
                )
    sheet.save(OUT / "seam-comparison.png")


def point_locations():
    cam, rgb, _, _ = observation(EVIDENCE, "C40-01")
    points, ids = seam_samples(read(EVIDENCE / "side-seam.json")["vertices"])
    points = points[np.argsort(ids)]
    result = OUT / "xyz-stop-directional-joint"
    with np.load(result / "allocation.npz") as f:
        kept = load_world(result / "world.npz")[0].take(f["slots"])
    uv, _ = cam.project(kept.means)
    mask = np.zeros(rgb.shape[:2], bool)
    for x, y in points:
        mask[y - 2 : y + 3, x - 2 : x + 3] = True
    px, which, _, _ = fragments(kept, cam)
    hit = mask.ravel()[px]
    nearest = (
        np.linalg.norm(uv[:, None] - points[None], axis=2).min(1)
        if len(uv)
        else np.array([])
    )
    out = {
        "new_gaussians": len(kept),
        "intersecting_gaussians": len(np.unique(which[hit])),
        "intersecting_pixels": len(np.unique(px[hit])),
        "closest_center_to_trace_px": round(float(nearest.min()), 2)
        if len(uv)
        else None,
    }
    write_json(OUT / "c40-point-locations.json", out)
    sc = 3
    img = Image.fromarray(rgb).resize(
        (cam.width * sc, cam.height * sc), Image.Resampling.BILINEAR
    )
    draw = ImageDraw.Draw(img)
    draw.line([tuple(p * sc) for p in points], fill="#ffce36", width=4)
    for x, y in uv * sc:
        if np.isfinite([x, y]).all():
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#e23d8b", width=2)
    draw.rectangle((0, 0, 553, 31), fill="#f8f8f0")
    draw.text(
        (9, 8),
        "C40  |  Yellow: 57-point target     Pink: triangulated Gaussian centers",
        fill="#202d2a",
    )
    img.save(OUT / "c40-point-locations.jpg", quality=90)
    return out


def write_report():
    plan = read(OUT / "plan.json")
    from .harbor_endpoint_stereo import CONDITIONS, DIRECTIONAL, capture_matches

    result = read(OUT / "results.json")
    extra = read(OUT / "directional-results.json")
    if result["parents"] != extra["parents"]:
        raise ValueError("Changed evaluation baseline")
    result["trials"].update(extra["trials"])
    diagnostics = {
        k: r[2]
        for k, r in capture_matches(CONDITIONS | DIRECTIONAL, verify=True).items()
    }
    write_json(OUT / "match-diagnostics.json", diagnostics)
    detail = inspect_references(plan)
    audit = endpoint_audit(plan, result)
    gallery()
    viewer()
    seam_figure(result)
    intersections = point_locations()
    primary = result["trials"]["xyz-stop-directional-joint"]
    raw = result["trials"]["raw-directional-joint"]
    h = result["trials"]["xyz-stop-high-joint"]
    lines = [
        "# 항구 창고 모서리의 보조 스테레오와 참조 해상도",
        "",
        f"경계를 강조한 1280×720 참조로 AX1의 디테일을 유지하며 공동 인페인팅한 결과, C40의 최장 연속 길이는 XYZ 고정 월드에서 {result['parents']['xyz-stop']['longest']}→{primary['longest']}/57, 원본 DA2 월드에서 {result['parents']['raw']['longest']}→{raw['longest']}/57이었다. 통과선은 47/57이며 기존 60포즈의 추가 벽 가림과 소실은 각각 0이어야 한다.",
        "",
        "[참조 이미지와 보조 뷰를 원본 크기로 보기](index.html) · [같은 C40에서 3D 월드 비교](viewer.html) · [지점별 수치](results.json)",
        "",
        "## 참조 이미지를 선명하게 만드는 방법",
        "",
        "1,024장 촬영에 포함된 D001-01과 D087-01의 384×216 RGB를 출발점으로 삼았다. 동일한 팀 LoRA, SDXL Base 1.0, 프롬프트, 시드 두 개로 512×288과 1280×720에서 각각 img2img를 실행했다. 모서리, 벽과 물 사이 경계, 석재 줄눈과 깊은 피사계 심도를 명시했다. 고해상도 조건은 새 디테일을 합성하므로 입력 영상이 실제로 관측한 공간 정보의 양은 동일하다.",
        "",
        "추가 조건에서는 1280 참조의 밝기 채널에 국소 명암 보정과 세 공간 척도의 경계 강조를 적용한 뒤 이 참조를 보조 카메라에 투영하고 동일한 시드로 다시 인페인팅했다. 갤러리의 별도 표시용 샤픈은 계측 경로에서 제외했다. 표의 수치는 같은 구도를 1280 너비에 맞춘 뒤 지정된 확대 영역에서 측정한 Sobel 경사 크기 90백분위다. 값이 크면 해당 영역의 밝기 변화가 강하다.",
        "",
        "| 참조 | 기존 입력 | SDXL 512 | SDXL 1280 | SDXL 1280 + 경계 강조 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, r in detail.items():
        lines.append(
            f"| {s} | {r['source']:.1f} | {r['512']:.1f} | {r['1280']:.1f} | {r['outline']:.1f} |"
        )
    lines += [
        "",
        "![같은 모서리의 원본, 512, 1280 및 경계 강조 참조](reference-detail.jpg)",
        "",
        "## 카메라를 고른 근거",
        "",
        f"이전 진단에서 20–30번 모서리가 부분적으로 관측된 D001·D087을 사용했다. 두 원본 RGB의 지정된 범위에서 수직 경계가 강한 열을 찾고 광선 교차로 대략적인 위치를 구했다. D001에는 부두 기둥, D087에는 벽과 개구부가 보여 두 윤곽의 동일성에는 불확실성이 있다. {plan['candidate_pairs']}개 후보에서 추정 모서리 양 끝이 시야 안에 들고, 기존 월드 깊이 기준으로 더 가려진 끝의 공동 가시율이 가장 큰 쌍을 선택했다. C40의 위치에는 0.85m 제외 반경을 뒀다. 새 보조 카메라를 정하거나 융합할 때 C40의 RGB·추정 깊이·평가선을 사용하지 않았다. 두 출발 위치를 지정한 이전 진단에는 C40이 사용됐다.",
        "",
        "| 카메라 | x, z (m) | 높이 (m) | 방위 / 피치 | 수평 화각 |",
        "|---|---|---:|---|---:|",
    ]
    for a in plan["pair"]:
        x, z, yaw = a["pose"]
        lines.append(
            f"| {a['id']} | {x:.2f}, {z:.2f} | {a['height_m']:.2f} | {yaw:.2f}° / {a['pitch_deg']:.2f}° | {a['hfov_deg']:.0f}° |"
        )
    fractions = plan["planned_joint_clear_fraction_lower_middle_upper"]
    lines += [
        "",
        f"기선 {plan['baseline_m']:.2f}m에서 기존 월드가 예측한 두 뷰의 공동 가시율은 대략적인 모서리의 위·중간·아래 영역에서 각각 {fractions[2]:.0%}, {fractions[1]:.0%}, {fractions[0]:.0%}였다. [배치와 원본 경계 좌표](plan.json) · [두 해상도의 카메라 내·외부 행렬](camera-matrices.npz)",
        "",
        "## 두 시점에서 관측한 표면의 융합",
        "",
        "기존 월드와 원본 DA2 깊이로 보조 시점에 참조 색을 재투영했다. 편집 띠를 저주파 영상으로 초기화하고, SDXL의 22개 노이즈 제거 단계에서 두 마스크의 대응 잠재값을 35%씩 교환했다. 독립 조건은 같은 입력·마스크·시드에서 교환율을 0으로 뒀다. 공동 생성은 대응하기 쉬운 패턴을 그릴 수 있으므로 RGB 일치만으로 실제 모서리의 위치를 보증하지 않는다.",
        "",
        "두 마스크 내부에서만 에피폴라 패치, 최고·차점 상관 차이, 역방향 재탐색, 양방향 광류, 시차와 양의 깊이를 검사했다. 두 뷰 모두에서 재투영 오차가 기준 너비 384에서 1.2픽셀 이내이고 겹치지 않는 이웃 세 개가 국소 면을 지지해야 했다. 융합에 사용한 XYZ는 두 새 RGB의 삼각측량 결과다. 기존 DA2 깊이와 대략적인 모서리 평면은 안내 영상과 탐색에 사용했다. 4cm 복셀로 중복을 제거하고 벽 보호를 통과한 후보만 가우시안 중심에 복사했다. 각 월드에서 중심 이동은 0m이고 총 가우시안 수는 106,510개다.",
        "",
        "| 입력 | 대응 탐색 | 왕복 대응 | 틀린 행 대조¹ | 광류 | 삼각측량 | 국소 면 지지 | 4cm 복셀 | 보호 후 융합² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in MODES.items():
        t = result["trials"]["xyz-stop-" + key]
        lines.append(
            f"| {label} | {t['probes']} | {t['reciprocal']} | {t['wrong_row_reciprocal']} | {t['lk']} | {t['triangulated']} | {t['neighbor_supported']} | {t['unique_voxels']} | {t['inserted']} |"
        )
    lines += [
        "",
        "¹ 목표 행을 기준 너비 384에서 19픽셀 옮긴 왕복 패치 검사다. ² XYZ 고정 월드 기준이다. 후보의 훈련 입력은 새 보조 시점 두 장이다.",
        "",
        "## C40의 실제 3D 렌더와 벽 보호",
        "",
        "| 출발 월드 | 조건 | 융합 | 깊이 / 57 | 방향성 색 경계 / 57 | 같은 픽셀에서 둘 다 / 57 | 최장 연속 / 57 | 60포즈 추가 가림 / 소실³ | 통과 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p, title in [("xyz-stop", "XYZ 고정"), ("raw", "원본 DA2")]:
        b = result["parents"][p]
        lines.append(
            f"| {title} | 기존 | — | {b['depth_support']} | {b['appearance_edge']} | {b['both']} | {b['longest']} | — | — |"
        )
        for key, label in MODES.items():
            t = result["trials"][p + "-" + key]
            _, near, lost, _, _ = t["guard_rays_near_lost_vs_parent_vs_original"]
            status = "통과" if t["passed"] else "미달"
            lines.append(
                f"| {title} | {label} | {t['inserted']} | {t['depth_support']} | {t['appearance_edge']} | {t['both']} | **{t['longest']}** | {near} / {lost} | {status} |"
            )
    lines += [
        "",
        "³ 출발 월드 대비 60포즈의 보호 광선 329,192개를 다시 렌더했다. 최초 보호 월드 대비 가림과 소실도 results.json에 별도로 기록했다. C40의 참조 RGB는 생성 영상이고 참조 깊이는 단안 추정값이다. 이 비교는 고정된 합성 월드의 재현성 평가다.",
        "",
        "![C40에서 깊이와 윤곽이 동시에 이어진 지점을 녹색으로 표시](seam-comparison.png)",
        "",
        "## 양 끝에서 깊이가 돌아왔는지",
        "",
        "| C40 구간 | 기존 깊이 누락 | 두 편집 마스크 안 | 양쪽에서 가림 없이 보인다고 예측 | 고해상도 공동 생성으로 깊이 복구 | AX1 유지 시 깊이 복구 | AX1 유지 후 신규 투영 픽셀⁴ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, (k, label) in enumerate(
        [("upper_missing", "위쪽"), ("lower_missing", "아래쪽")]
    ):
        a = audit[k]
        e = primary["endpoints"][i]
        n = h["endpoints"][i]
        lines.append(
            f"| {label} | {a['count']} | {a['in_both_masks']} | {a['both_predicted_clear_in_mask']} | {n['recovered_depth']} | {e['recovered_depth']} | {e['new_fragment_pixels']} |"
        )
    middle = audit["steps_20_30"]
    lines += [
        "",
        f"20–30번의 C40 추정 깊이를 두 보조 카메라에 사후 재투영하면, 11곳 중 {middle['in_both_masks']}곳이 양쪽 마스크 안에 있고 그중 {middle['both_predicted_clear_in_mask']}곳을 기존 월드가 공동 가시로 예측했다. ⁴ 깊이가 빠졌던 5×5 검사 창에서 새 가우시안의 프래그먼트가 걸린 고유 픽셀 수다. 최종 합성에 기여하거나 깊이 기준을 통과했는지는 별도로 판정했다. [구간별 사후 진단](endpoint-audit.json)",
        "",
        "## 선행 연구와 재현 범위",
        "",
        "기존 점군을 목표 시점으로 투영해 인페인팅을 안내하고, 생성 결과를 세계 좌표계에 정렬하는 순서는 LucidDreamer의 Dreaming과 Alignment를 참고했다. 이번 실험에서는 정렬 조건을 두 RGB의 삼각측량, 고정 XYZ, 기존 벽 보호로 정했다. [LucidDreamer 프로젝트](https://luciddreamer-cvlab.github.io/)",
        "",
        "공통 공간에 대응하는 여러 확산 경로를 연결하는 발상은 MultiDiffusion과 관련된다. 여기서는 카메라 보정으로 대응하는 두 편집 영역의 잠재값을 섞었다. 외부 3D 생성 모델 가중치와 비디오 확산 모델은 사용하지 않았다. [MultiDiffusion 논문](https://proceedings.mlr.press/v202/bar-tal23a.html)",
        "",
        "재현 시 worldgen에서 다음 순서로 실행한다. SDXL 생성 단계는 로컬 모델과 Metal GPU를 사용한다.",
        "",
        "```sh",
        "python -m reconstruction.harbor_endpoint_capture prepare",
        "python -m reconstruction.harbor_endpoint_capture generate",
        "python -m reconstruction.harbor_endpoint_capture outline",
        "python -m reconstruction.harbor_endpoint_stereo",
        "python -m reconstruction.harbor_endpoint_report",
        "```",
        "",
    ]
    where = lines.index("## 선행 연구와 재현 범위")
    lines[where:where] = [
        f"융합한 가우시안 {intersections['new_gaussians']}개를 C40으로 직접 렌더했을 때 57개 검사 창에 걸친 가우시안은 {intersections['intersecting_gaussians']}개, 고유 픽셀은 {intersections['intersecting_pixels']}개였다. [가우시안 중심과 평가선의 위치](c40-point-locations.jpg) · [프래그먼트 접촉 수](c40-point-locations.json)",
        "",
    ]
    depth = read(OUT / "post-inpaint-depth.json")
    depth["trials"].update(read(OUT / "directional-depth.json")["trials"])
    where = lines.index("## C40의 실제 3D 렌더와 벽 보호")
    reason_rows = [
        "## 인페인팅이 끝난 뒤 남은 영상 특징",
        "",
        "참조의 선명도가 두 뷰의 생성 결과에 전달됐는지 확인했다. 양방향으로 잠재값을 섞을 때 생기는 세부 손실을 검사하기 위해 같은 강조 참조·마스크·시드에서 AX1의 잠재값은 유지하고 AX2만 AX1을 35% 반영하는 대조군을 추가했다. 왕복 대응 결과와 C40 기준은 그대로 적용했다. [실패 단계 원자료](match-diagnostics.json) · [한쪽 디테일을 보존한 월드의 결과](directional-results.json)",
        "",
        "| 조건 | 편집 영역 밝기 표준편차 AX1 / AX2 | 첫 패치 저대비 | 상대 뷰 마스크 밖 | 상관 0.84 미달 | 반복 패턴으로 모호 | 정방향 일치 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, t in diagnostics.items():
        f = t["forward"]
        std = t["mask_gray_std"]
        reason_rows.append(
            f"| {MODES[key]} | {std[0]:.1f} / {std[1]:.1f} | {f.get('low_contrast', 0)} | {f.get('outside_mask', 0)} | {f.get('low_ncc', 0)} | {f.get('ambiguous', 0)} | {f.get('accepted', 0)} |"
        )
    lines[where:where] = [*reason_rows, ""]

    where = lines.index("## 선행 연구와 재현 범위")
    depth_rows = [
        "## 인페인팅 후 깊이 재추정",
        "",
        "완성된 보조 이미지 두 장에서 각각 DA2 Metric Outdoor Large 깊이를 다시 추정했다. 편집 마스크 밖의 안정된 기존 월드 픽셀로 뷰별 척도를 맞춘 뒤, 채택 전 중복 제거를 통과한 삼각측량 점과 비교했다. 이 사후 측정은 융합 좌표에 영향을 주지 않는다. [깊이 추정과 척도](post-inpaint-depth.json)",
        "",
        "| 조건 | 삼각측량 점 | 두 깊이 모두 삼각측량의 15% 이내 |",
        "|---|---:|---:|",
    ]
    for key, t in depth["trials"].items():
        count = t["both_within_15_percent"]
        depth_rows.append(
            f"| {MODES[key]} | {t['tracks']} | {count if count is not None else '척도 추정 불가'} |"
        )
    with np.load(OUT / "directional-joint-matches.npz") as f:
        xyz = f["xyz"]
    tangent = np.array(plan["tangent_xz"])
    plane_dist = abs(
        (xyz[:, [0, 2]] - plan["proxy_xz"]) @ (tangent[::-1] * [-1.0, 1.0])
    )
    check = {
        "count": len(xyz),
        "within_20cm": int((plane_dist <= 0.20).sum()),
        "median_distance_m": float(np.median(plane_dist)) if len(xyz) else None,
    }
    write_json(OUT / "proxy-agreement.json", check)
    if len(xyz):
        d = depth["trials"]["directional-joint"]
        depth_rows += [
            "",
            f"AX1 디테일을 유지한 조건에서 독립 패치 세 개 이상이 지지한 삼각측량 점 중 중복 제거 후 {len(xyz)}개가 남았다. 이 중 {check['within_20cm']}개가 잠재값 공유를 안내한 임시 평면에서 20cm 이내였고 거리 중앙값은 {100 * check['median_distance_m']:.1f}cm였다. DA2가 두 뷰 모두에서 15% 이내로 지지한 점은 {d['both_within_15_percent']}개였다. DA2 자체의 척도 오차도 가능하다. 이 실험은 생성된 두 영상의 대응이 안내 평면을 따를 수 있음을 보여준다. [안내 평면과의 거리](proxy-agreement.json)",
        ]
    lines[where:where] = [*depth_rows, ""]
    lines.insert(
        lines.index("python -m reconstruction.harbor_endpoint_report"),
        "python -m reconstruction.harbor_endpoint_stereo --check-depth",
    )
    idx = lines.index("python -m reconstruction.harbor_endpoint_report")
    lines[idx:idx] = [
        "python -m reconstruction.harbor_endpoint_capture directional",
        "python -m reconstruction.harbor_endpoint_stereo --directional",
        "python -m reconstruction.harbor_endpoint_stereo --directional --check-depth",
    ]
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    write_report()

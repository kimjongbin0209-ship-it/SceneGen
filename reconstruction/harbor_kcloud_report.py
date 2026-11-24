"""Build human-readable KCLOUD result tables directly from the recorded experiment outputs."""

import argparse
import json
from html import escape
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def percent(a, b):
    return f"{100 * a / b:.2f}%" if b else "—"


def render(root):
    world = root / "world"
    archive = root / "ablation"
    v = read(world / "verification.json")
    scene = read(world / "world.json")
    four = [read(world / (r["id"] + ".json")) for r in scene["rows"]]
    gpu = read(world / "memory.json")
    anchor = read(root / "anchor/memory.json")
    hyp = read(archive / "hypersim.json")
    harbor = read(archive / "harbor.json")
    raster = read(archive / "raster-depth.json")
    out = [
        "# KCLOUD 항구와 깊이 실측",
        "",
        "[가우시안 월드 뷰어](world/viewer.html) · [생성된 네 참조](index.html) · [두 카메라 사이의 신규 시점](world/novel.png) · [KCLOUD 이동 렌더](world/walk.webp)",
        "",
        "## 생성과 재현",
        "",
        (
            f"{gpu['gpu']} 한 장, PyTorch {gpu['torch_version']}, CUDA {gpu['cuda_version']}. "
            f"앵커 샘플 {anchor['stages']['sample_D001-01']['seconds']:.2f}초, 프로세스 PyTorch 할당 피크 "
            f"{anchor['stages']['sample_D001-01']['allocated_peak_bytes'] / 1e9:.3f} GB, 다른 작업을 포함한 GPU 사용 피크 "
            f"{anchor['device_used_peak_bytes'] / 1e9:.3f} GB. 네 포즈 파이프라인의 장치 전체 피크는 {gpu['device_used_peak_bytes'] / 1e9:.3f} GB다."
        ),
        "",
        "| 포즈 | 시드 | 제자리에서 보존 | 다른 위치에서만 보존 | 새로 생성 | 기존 영역 변경 | 추가 가우시안 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    pixels = 1536 * 864
    for r, step in zip(four, scene["rows"], strict=True):
        out.append(
            f"| {r['id']} | {r['seed']} | {r['pan']:,} | {r['translated_only']:,} | {pixels - r['known']:,} | {r['preserved_edited']:,} | {step['added']:,} |"
        )
    n = scene["novel"]
    rr = v["novel_render"]
    ar = v["anchor_replay"]
    out.extend(
        [
            "",
            (
                f"최종 가우시안 {scene['gaussians']:,}개, 두 카메라 중간에서 alpha ≥ 0.8인 광선 "
                f"{n['supported']:,}/{n['pixels']:,} ({percent(n['supported'], n['pixels'])}). "
                f"저장 월드 재렌더 시 픽셀 차이 {rr['changed_pixels']:,}개, 최대 채널 차이 {rr['max_error_uint8']}/255. "
                f"SDXL 앵커 재생성에서 변화한 픽셀 {ar['changed_pixels']:,}/{pixels:,}, 최대 채널 차이 {ar['max_error_uint8']}/255. "
                f"PNG SHA-256 일치 여부는 {ar['equal_file']}다. 보존 영역은 생성 직후 원래 색으로 합성했다."
            ),
            "",
            "[입력·출력 검증](world/verification.json) · [가중치·실행 환경](world/environment.json) · [단계별 메모리·시간](world/memory.json) · [앵커 피크](anchor/memory.json)",
            "",
            "## Hypersim 장면별 깊이",
            "",
            "분할별로 고정한 합성 장면 RGB와 축 깊이 정답을 사용했다. 같은 프레임·줌에서는 모든 해당 방법의 유효 광선 교집합에서 계산했다. 아래 표는 줌 1.0의 프레임별 AbsRel 평균(낮을수록 좋음)이다. δ1은 예측과 정답의 큰 값/작은 값이 1.25 미만인 비율이다.",
            "",
            "| 분할·장면 | 프레임 | 공통 광선 | DA3 Metric | DA2 Indoor | DA2 Outdoor | 미터 감독 | +Pearson | +Pearson·줌 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    methods = [
        "da3-metric",
        "da2-indoor",
        "da2-outdoor",
        "metric",
        "pearson",
        "pearson_zoom",
    ]
    rows = {(r["split"], r["scene"], r["zoom"], r["arm"]): r for r in hyp}
    for split, sceneid in sorted({(r["split"], r["scene"]) for r in hyp}, reverse=True):
        subset = [rows[split, sceneid, 1.0, k] for k in methods]
        out.append(
            f"| {split} {sceneid} | {subset[0]['frames']} | {subset[0]['pixels']:,} | "
            + " | ".join(f"{r['abs_rel']:.4f}" for r in subset)
            + " |"
        )
    out.extend(
        [
            "",
            "시험 두 장면에 동일 가중치를 준 줌별 AbsRel도 비교했다.",
            "",
            "| 줌 | DA2 Outdoor | 미터 감독 | +Pearson | +Pearson·줌 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for zoom in sorted({r["zoom"] for r in hyp}):
        cells = []
        for k in methods[2:]:
            arms = [
                r["abs_rel"]
                for r in hyp
                if r["split"] == "test" and r["zoom"] == zoom and r["arm"] == k
            ]
            cells.append(f"{sum(arms) / len(arms):.4f}")
        out.append(f"| {zoom:.2f} | " + " | ".join(cells) + " |")
    out.extend(
        [
            "",
            "[장면별 전체 지표](ablation/hypersim.json) · [프레임별 지표와 입력 SHA](ablation/hypersim-frames.json) · [벤치 가중치 SHA](ablation/hypersim-backend.json)",
            "",
            "## D083-06 보류 렌더",
            "",
            "소스는 D001-01, D001-02, D083-05다. 알파 0.8 이상에서 비하늘 지지를 센다. 새 영역은 평가 영상에서 SDXL이 직접 채운 부분이다. 이전 두 방향에서 앞당겨진 광선은 새 표면의 깊이가 기존보다 max(0.05m, 2.5%) 이상 가까워진 경우다. 이 항구 측정에는 정답 깊이가 없다.",
            "",
            "| 깊이 | 정렬 | 가우시안 | 비하늘 지지 | 새 영역 지지 | 공통 RGB MAE | 공통 기존 광선 앞당김 / 소실 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in harbor["arms"]:
        mae = r["common_rgb_mae"]
        val = f"{mae:.4f}" if mae is not None else "—"
        out.append(
            f"| {r['arm']} | {r['alignment']} | {r['gaussians']:,} | {percent(r['support'], r['denominator'])} | "
            f"{r['fresh_support']:,}/{r['fresh_denominator']:,} | {val} | {r['common_newly_in_front']:,} / {r['common_previous_lost']:,} |"
        )
    out.extend(
        [
            "",
            (
                f"공통 RGB MAE는 전체 {len(harbor['arms'])}조건에서 모두 지지한 {harbor['arms'][0]['common_support']:,}광선의 0–1 RGB 오차다. 모든 조건에서 보호 대상으로 관측된 이전 광선은 {harbor['arms'][0]['common_previous_supported']:,}개다. "
                "raw는 입력 척도, fit은 겹침 타일에서 척도·오프셋 선택, ground는 카메라 높이, scale은 겹침 척도, seam은 경계 잔차, color_fit은 색까지 맞는 겹침이다. "
                "track-global·local은 원 깊이까지 맞는 대응, reproject-global·local은 두 카메라의 재투영을 통과한 대응에서 척도를 추정한다. xyz_fixed와 xyz_on은 같은 RGB·미터·Pearson 손실에서 중심 학습만 바꾼 짝이다."
            ),
            "",
            "[조건별 분모·채택 수·계수·중심 이동](ablation/harbor.json) · [실제 대응점 수](ablation/tracks.json)",
            "",
            "## 같은 월드에서 렌더 깊이 읽기",
            "",
            "| 뷰 | 공통 광선 | ED MAE(m) | 알파 0.5 중심 MAE(m) | 평면 교차 MAE(m) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in raster:
        d = r["against_source_DA2"]
        out.append(
            f"| {r['id']} | {r['rays']:,} | "
            + " | ".join(
                f"{d[k]['mae_m']:.3f}" for k in ("expected", "opacity50", "plane50")
            )
            + " |"
        )
    out.extend(
        [
            "",
            "비교 대상은 각 뷰의 DA2 원 깊이다. 이 값은 저장된 3D에서 깊이를 읽는 방식의 차이를 보여준다. [렌더 깊이 원자료](ablation/raster-depth.json)",
        ]
    )
    (root / "results.md").write_text("\n".join(out) + "\n")
    gallery = [
        '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>KCLOUD 항구 참조</title>',
        "<style>body{font:16px system-ui;background:#111c20;color:#edf2f2;max-width:1100px;margin:auto;padding:24px}a{color:#b4e4d5}img{width:100%;height:auto;border-radius:6px}figure{margin:1.6em 0}figcaption{line-height:1.6}h1{font-size:1.8rem}</style>",
        '<h1>KCLOUD 항구 · 포즈별 참조</h1><p><a href="world/viewer.html">3D 월드 열기</a> · <a href="world/novel.png">중간 시점의 CUDA 렌더</a> · <a href="world/walk.webp">KCLOUD 이동 렌더</a></p>',
    ]
    for r in four:
        key = escape(r["id"])
        gallery.append(
            f'<figure><a href="world/{key}.png"><img src="world/{key}.png" alt="{key} 포즈에서 생성한 항구" width="1536" height="864"></a>'
            f'<figcaption><strong>{key}</strong> · seed {r["seed"]} · <a href="world/{key}-edit.png">편집 마스크</a><br>{escape(r["prompt"])}</figcaption></figure>'
        )
    (root / "index.html").write_text("\n".join(gallery) + "</html>\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)

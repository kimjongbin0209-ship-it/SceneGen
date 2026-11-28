"""Build an offline gallery for the render angles at each map position."""

import json
from pathlib import Path


def write_gallery(output, layout, positions, coverage, size_px, *, projected=False):
    payload = {
        "positions": [{"id": name, **record} for name, record in positions.items()],
        "coverage": coverage,
        "size_px": size_px,
        "projected": projected,
        "regions": [{"polygon": region.polygon, "semantic": region.semantic} for region in layout.regions],
        "landmarks": [{"id": item.id, "bounds": [item.lower[0], item.lower[2], item.upper[0], item.upper[2]]}
                      for item in layout.landmarks],
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    template = Path(__file__).with_name("camera_gallery.html").read_text(encoding="utf-8")
    (output / "gallery.html").write_text(template.replace("@@GALLERY@@", data), encoding="utf-8")

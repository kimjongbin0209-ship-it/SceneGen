"""Project fixed semantic polygons and landmark volumes into a pinhole view."""

from dataclasses import dataclass
from itertools import product
import json
import re

import numpy as np

from ..geometry import Camera
from ..re10k import CapturedPose
from ..town_geometry import camera_at


CLASSES = ("unknown", "land", "road", "sidewalk", "water", "forest", "building", "field", "rock",
           "floor", "wall", "ceiling")
NEAR = 0.03
FAR = 120.0
MAX_LANDMARKS = 16
BOX_CORNERS = np.array(tuple(product((0., 1.), repeat=3)))
POSITION_VIEW_SIZE = (1024, 576)
DEFAULT_ANGLES = (
    {"id": "center", "yaw_offset_deg": 0., "pitch_offset_deg": 0.},
    {"id": "left", "yaw_offset_deg": -9., "pitch_offset_deg": 0.},
    {"id": "right", "yaw_offset_deg": 9., "pitch_offset_deg": 0.},
)


def identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None:
        raise ValueError(f"Invalid ID {value!r}.")
    return value


def rectangle(bounds):
    x0, z0, x1, z1 = np.asarray(bounds, dtype=float)
    if not np.isfinite((x0, z0, x1, z1)).all() or x1 <= x0 or z1 <= z0:
        raise ValueError(f"Invalid map footprint {bounds}.")
    return ((x0, z0), (x1, z0), (x1, z1), (x0, z1))


def inside_polygon(polygon, x, z):
    inside = np.zeros_like(x, dtype=bool)
    boundary = inside.copy()
    for (ax, az), (bx, bz) in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        dx, dz = bx - ax, bz - az
        boundary |= ((np.abs((x - ax) * dz - (z - az) * dx) <= 1e-8)
                     & (np.minimum(ax, bx) <= x) & (x <= np.maximum(ax, bx))
                     & (np.minimum(az, bz) <= z) & (z <= np.maximum(az, bz)))
        if dz != 0:
            inside ^= ((az > z) != (bz > z)) & (x < ax + (z - az) * dx / dz)
    return inside | boundary


@dataclass(frozen=True)
class Region:
    polygon: tuple
    semantic: int
    elevation: float
    prompt: str


@dataclass(frozen=True)
class Landmark:
    id: str
    phrase: str
    lower: tuple
    upper: tuple
    semantic: int


@dataclass(frozen=True)
class Grounding:
    phrase: str
    box: tuple
    id: str = ""

    def __post_init__(self):
        x0, y0, x1, y1 = self.box
        if not isinstance(self.phrase, str) or not self.phrase.strip():
            raise ValueError("Each landmark needs a grounding phrase.")
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"Invalid normalized XYXY grounding box {self.box}.")


@dataclass(frozen=True)
class MapView:
    semantic: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    grounding: tuple

    @classmethod
    def empty(cls, shape):
        return cls(np.zeros(shape, np.uint8), np.zeros(shape, np.float32), np.zeros(shape, bool), ())


def camera_record(camera):
    return {"size_px": [camera.width, camera.height], "intrinsic": camera.intrinsic.tolist(),
            "world_to_camera": camera.world_to_camera.tolist()}


def camera_from_record(row):
    width, height = row["size_px"]
    k = np.asarray(row["intrinsic"], dtype=float)
    w2c = np.asarray(row["world_to_camera"], dtype=float)
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1])
            or min(k[0, 0], k[1, 1]) <= 0 or not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0)
            or w2c.shape != (3, 4) or not np.isfinite(w2c).all()):
        raise ValueError("Expected a pinhole camera with positive focal lengths and a 3×4 world-to-camera matrix.")
    rotation = w2c[:, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Expected a proper world-to-camera rotation.")
    return Camera(CapturedPose(-rotation.T @ w2c[:, 3]), k, width, height, w2c)


def camera_center(camera):
    return -camera.world_to_camera[:, :3].T @ camera.world_to_camera[:, 3]


def camera_at_position(position_m, yaw_deg, pitch_deg, size):
    """Keep the optical center fixed while rotating the camera in world coordinates."""
    yaw, pitch = np.radians((yaw_deg, pitch_deg))
    c, s = np.cos(yaw), np.sin(yaw)
    p, q = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[-s, 0., c], [c*q, -p, s*q], [c*p, q, s*p]])
    origin = np.asarray(position_m, dtype=float)
    width, height = size
    intrinsic = camera_at(0., 0., 0., size=size).intrinsic
    return Camera(CapturedPose(origin), intrinsic, width, height, np.column_stack((rotation, -rotation @ origin)))


def volume_bounds(origin, rays, lower, upper):
    parallel = np.abs(rays) < 1e-10
    a = (np.asarray(lower) - origin) / np.where(parallel, 1, rays)
    b = (np.asarray(upper) - origin) / np.where(parallel, 1, rays)
    entry = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
    exit = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
    blocked = (parallel & ((origin < lower) | (origin > upper))).any(axis=-1)
    return entry, exit, blocked


def volume_depth(origin, rays, lower, upper):
    entry, exit, blocked = volume_bounds(origin, rays, lower, upper)
    depth = np.where(entry >= NEAR, entry, exit)
    return np.where(~blocked & (exit >= entry) & (depth >= NEAR), depth, np.inf)


def volume_window(camera, lower, upper):
    """Limit ray casting to the image rectangle of a fully front-facing volume."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    corners = lower + BOX_CORNERS * (upper - lower)
    pixels, z = camera.project(corners)
    if np.all(z < NEAR) or np.all(z >= FAR):
        return None
    if np.any(z < NEAR):
        return np.s_[:, :]
    start = np.maximum(0, np.floor(pixels.min(axis=0)))
    stop = np.minimum([camera.width, camera.height], np.ceil(pixels.max(axis=0)) + 1)
    if np.any(start >= stop):
        return None
    x0, y0 = start.astype(int)
    x1, y1 = stop.astype(int)
    return np.s_[y0:y1, x0:x1]


@dataclass(frozen=True)
class SemanticMap:
    regions: tuple
    landmarks: tuple

    @classmethod
    def from_dict(cls, data):
        regions = []
        for row in data.get("regions", ()):
            polygon = np.asarray(row["polygon"], dtype=float)
            elevation = float(row.get("elevation", 0))
            if (polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2
                    or not np.isfinite(polygon).all() or not np.isfinite(elevation)):
                raise ValueError("Expected a finite XZ polygon and elevation.")
            x, z = polygon.T
            if abs(x @ np.roll(z, -1) - z @ np.roll(x, -1)) < 1e-8:
                raise ValueError("A map polygon needs a nonzero area.")
            regions.append(Region(tuple(map(tuple, polygon)), CLASSES.index(row["class"]), elevation,
                                  row.get("prompt", "")))
        landmarks = []
        for row in data.get("landmarks", ()):
            (x0, z0), _, (x1, z1), _ = rectangle(row["footprint"])
            base, height = float(row.get("elevation", 0)), float(row["height"])
            if not np.isfinite((base, height)).all() or height <= 0:
                raise ValueError("A landmark needs a finite positive height.")
            phrase = row["phrase"].strip()
            if not phrase:
                raise ValueError("A landmark needs a phrase.")
            landmarks.append(Landmark(identifier(row["id"]), phrase, (x0, base, z0), (x1, base + height, z1),
                                      CLASSES.index(row.get("class", "building"))))
        if len({landmark.id for landmark in landmarks}) != len(landmarks):
            raise ValueError("Landmark IDs must be unique.")
        return cls(tuple(regions), tuple(landmarks))

    def prompt_at(self, camera, default):
        x, _, z = camera_center(camera)
        return next((region.prompt for region in reversed(self.regions)
                     if region.prompt and inside_polygon(region.polygon, x, z)), default)

    def project(self, camera):
        ray = camera.rays()
        origin = camera_center(camera)
        shape = (camera.height, camera.width)
        depth = np.full(shape, np.inf)
        semantic = np.zeros(shape, np.uint8)
        instance = np.full(shape, -1, np.int32)
        for region in self.regions:
            dy = ray[..., 1]
            crossing = np.divide(region.elevation - origin[1], dy, out=np.zeros_like(dy), where=abs(dy) > 1e-10)
            x = origin[0] + ray[..., 0] * crossing
            z = origin[2] + ray[..., 2] * crossing
            hit = (crossing >= NEAR) & (crossing < FAR) & (crossing <= depth) & inside_polygon(region.polygon, x, z)
            depth[hit] = crossing[hit]
            semantic[hit] = region.semantic
        for index, landmark in enumerate(self.landmarks):
            window = volume_window(camera, landmark.lower, landmark.upper)
            if window is not None:
                crossing = volume_depth(origin, ray[window], landmark.lower, landmark.upper)
                hit = (crossing < FAR) & (crossing < depth[window])
                depth[window][hit] = crossing[hit]
                semantic[window][hit] = landmark.semantic
                instance[window][hit] = index

        # Visible proxy silhouettes give clipped image-space boxes, including near-plane crossings.
        entries = []
        for index, landmark in enumerate(self.landmarks):
            y, x = np.nonzero(instance == index)
            if len(x) >= 4:
                box = (x.min() / camera.width, y.min() / camera.height,
                       (x.max() + 1) / camera.width, (y.max() + 1) / camera.height)
                entries.append((len(x), Grounding(landmark.phrase, box, landmark.id)))
        entries.sort(key=lambda entry: (-entry[0], entry[1].id))
        valid = np.isfinite(depth)
        return MapView(semantic, np.where(valid, depth, 0).astype(np.float32), valid,
                       tuple(grounding for _, grounding in entries[:MAX_LANDMARKS]))


def legacy_map(data):
    """Use the footprints and camera positions already authored for the harbor or town."""
    source = data.get("map", data)
    harbor = "land_m" in source
    prompts = data.get("prompts", {})
    regions = [{"polygon": rectangle(source["ground_bounds_m"]), "class": "water" if harbor else "land"}]
    for label, key in (("land", "land_m"), ("sidewalk", "sidewalks_m"), ("road", "roads_m")):
        for index, bounds in enumerate(source.get(key, ())):
            prompt = prompts.get("S00", "") if harbor and label == "sidewalk" and index == 0 else ""
            regions.append({"polygon": rectangle(bounds), "class": label, "prompt": prompt})
    phrases = data.get("landmark_phrases", {})
    landmarks = [{"id": item["id"], "footprint": item["footprint_m"], "height": item["height_m"],
                  "phrase": phrases.get(item["id"], item["id"].replace("-", " "))}
                 for item in source.get("buildings", ())]
    return SemanticMap.from_dict({"regions": regions, "landmarks": landmarks})


@dataclass(frozen=True)
class CameraAngle:
    id: str
    yaw_offset_deg: float
    pitch_offset_deg: float


@dataclass(frozen=True)
class CameraPosition:
    id: str
    label: str
    position_m: tuple
    yaw_deg: float
    pitch_deg: float
    angles: tuple
    prompt: str = ""
    ground_only: bool = False

    def view_id(self, angle):
        return f"{self.id}.{angle.id}"

    def cameras(self, size):
        return tuple((self.view_id(angle), camera_at_position(self.position_m, self.yaw_deg + angle.yaw_offset_deg,
                                                             self.pitch_deg + angle.pitch_offset_deg, size))
                     for angle in self.angles)


@dataclass(frozen=True)
class Plan:
    layout: SemanticMap
    style: str
    default: str
    negative: str
    seed: int
    route: tuple
    inspections: tuple
    positions: tuple = ()

    def text(self, camera, view_id=None):
        local = next((position.prompt for position in self.positions if position.prompt
                      and any(position.view_id(angle) == view_id for angle in position.angles)), "")
        return " ".join(filter(None, (self.style, local or self.layout.prompt_at(camera, self.default))))

    def is_ground_only(self, name):
        return any(position.ground_only and any(position.view_id(angle) == name for angle in position.angles)
                   for position in self.positions)


def map_from_dict(data):
    source = data.get("map", data)
    if "ground_bounds_m" in source:
        return legacy_map(data)
    if not {"regions", "landmarks"}.intersection(source):
        raise ValueError("A semantic map needs regions or landmarks.")
    return SemanticMap.from_dict(source)


def read_map(path):
    return map_from_dict(json.loads(path.read_text()))


def read_angles(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("Expected a nonempty list of camera angles.")
    angles = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each camera angle needs an id and optional yaw/pitch offsets.")
        yaw, pitch = float(row.get("yaw_offset_deg", 0.)), float(row.get("pitch_offset_deg", 0.))
        if not np.isfinite((yaw, pitch)).all():
            raise ValueError("Camera angle offsets must be finite.")
        angles.append(CameraAngle(identifier(row.get("id")), yaw, pitch))
    if (len({angle.id for angle in angles}) != len(angles)
            or len({(angle.yaw_offset_deg % 360, angle.pitch_offset_deg) for angle in angles}) != len(angles)):
        raise ValueError("Camera angle IDs and orientations must be unique within a position.")
    return tuple(angles)


def read_positions(data):
    if "camera_positions" not in data:
        return ()
    rows = data["camera_positions"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty camera_positions list.")
    defaults = read_angles(data.get("camera_angles", DEFAULT_ANGLES))
    positions = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each camera position needs an id and position_m.")
        name = identifier(row.get("id"))
        origin = np.asarray(row.get("position_m"), dtype=float)
        yaw, pitch = float(row.get("yaw_deg", 0.)), float(row.get("pitch_deg", 0.))
        label, prompt = row.get("label", name), row.get("prompt", "")
        ground_only = row.get("ground_only", False)
        if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite((yaw, pitch)).all():
            raise ValueError(f"Expected finite [x, y, z] meters, yaw and pitch for {name}.")
        if not isinstance(label, str) or not label.strip() or not isinstance(prompt, str) or type(ground_only) is not bool:
            raise ValueError(f"Expected a camera label and optional scene prompt for {name}.")
        angles = read_angles(row["angles"]) if "angles" in row else defaults
        if not all(-90 <= pitch + angle.pitch_offset_deg <= 90 for angle in angles):
            raise ValueError(f"Camera pitch must be within [-90, 90] degrees for {name}.")
        positions.append(CameraPosition(name, label.strip(), tuple(float(v) for v in origin), yaw, pitch, angles,
                                        prompt.strip(), ground_only))
    if len({position.id for position in positions}) != len(positions):
        raise ValueError("Camera position IDs must be unique.")
    return tuple(positions)


def plan_size(data, size, legacy_size):
    if size is None:
        size = data.get("size_px", POSITION_VIEW_SIZE if "camera_positions" in data else legacy_size)
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(side) is not int or side < 1 for side in size)):
        raise ValueError("Expected a positive [width, height] image size.")
    return tuple(size)


def prompt_plan(prompt, negative, seed, size):
    """Make a map-free camera sweep independent of the scene prompt."""
    positions = []
    for index in range(15):
        distance = index * .25
        lateral = .50 * np.sin(index * np.pi / 7)
        positions.append({"id": f"View{index:02d}", "label": f"시점 {index + 1}",
                          "position_m": [distance, 1.65, float(lateral)]})
    return {"title": prompt, "size_px": size, "seed": seed, "default_prompt": prompt,
            "negative_prompt": negative, "map": {"regions": [], "landmarks": []},
            "camera_positions": positions, "camera_source": "procedural_sweep"}


def load_plan(path, size=None, *, legacy_size=(768, 768)):
    data = json.loads(path.read_text())
    size = plan_size(data, size, legacy_size)

    def read_views(rows):
        views = []
        for row in rows:
            if isinstance(row, dict):
                name = row["id"]
                camera = camera_from_record(row["camera"]).resized(*size)
            else:
                name, x, z, yaw = row
                if not np.isfinite((x, z, yaw)).all():
                    raise ValueError(f"Nonfinite pose for {name}.")
                camera = camera_at(x, z, yaw, size=size)
            views.append((identifier(name), camera))
        return tuple(views)

    positions = read_positions(data)
    route = read_views(data.get("views", data.get("anchors", data.get("references", ()))))
    route += tuple(view for position in positions for view in position.cameras(size))
    inspections = read_views(data.get("inspection", ()))
    ids = [name for name, _ in route + inspections] + [position.id for position in positions]
    if not route or len(set(ids)) != len(ids):
        raise ValueError("A world plan needs a camera route with unique view IDs.")
    prompts = data.get("prompts", {})
    seed = data.get("seed", data.get("anchor_candidates", [[378, 0]])[0][0])
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("The seed must be a nonnegative 63-bit integer.")
    return Plan(map_from_dict(data), data.get("style_prompt", ""), data.get("default_prompt", prompts.get("S01", data.get("prompt", ""))),
                data.get("negative_prompt", prompts.get("negative", data.get("negative", ""))), seed, route, inspections, positions)

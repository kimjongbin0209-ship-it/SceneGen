"""Fixed cameras and ray-cast surfaces for a single authored outdoor block."""

from dataclasses import dataclass

import numpy as np

from pose_selection.maps import CELL_METERS, HORIZONTAL_FOV, Pose, yaw_difference
from .geometry import Camera


SIZE = (640, 360)
FAR = 28.0
SPACING = 0.06


@dataclass(frozen=True)
class Face:
    axis: int
    coordinate: float
    sign: int
    bounds: tuple
    color: tuple

    @property
    def plane_axes(self):
        return tuple(axis for axis in range(3) if axis != self.axis)

    def points(self):
        low_first, high_first, low_last, high_last = self.bounds
        lines = [np.linspace(low, high, max(1, int(np.ceil((high-low)/SPACING))), endpoint=False)
                 for low, high in ((low_first, high_first), (low_last, high_last))]
        for values, high in zip(lines, (high_first, high_last), strict=True):
            values += (high - values[0]) / (2*len(values))
        a, b = np.meshgrid(*lines, indexing="ij")
        points = np.empty((a.size, 3), dtype=np.float32)
        points[:, self.axis] = self.coordinate
        points[:, self.plane_axes] = np.column_stack((a.ravel(), b.ravel()))
        return points


def inside_rect(x, z, rect):
    a, b, c, d = rect
    return (x >= a) & (x <= c) & (z >= b) & (z <= d)


def masonry(u, v, width, height, joint):
    course = np.floor(v/height)
    across = u + np.remainder(course, 2)*width/2
    variation = np.remainder(17*np.floor(across/width)+13*course, 23)/22-.5
    a = np.remainder(across, width)
    b = np.remainder(v, height)
    edge = np.minimum(np.minimum(a,width-a), np.minimum(b,height-b))
    return variation, 1-np.clip(edge/joint,0,1)


def facade(points, face, depth):
    axis = 2 if face.axis == 0 else 0
    low, high = face.bounds[2:] if axis == 2 else face.bounds[:2]
    height = face.bounds[1] if axis == 2 else face.bounds[3]
    u,y = points[:,axis]-low,points[:,1]
    base = np.array(face.color,dtype=np.float32)
    rgb = np.broadcast_to(base,(len(y),3)).copy()
    detail = np.clip((24-depth)/15,0,1)
    is_brick = (base[0]-base[1] > 39)
    if is_brick:
        variation, joint = masonry(u,y,.26,.081,.006)
        rgb += detail[:,None]*(24*variation+32*joint)[:,None]
    else:
        rgb += (1.9*np.sin(u*13+y*17)+1.3*np.sin(y*36-u*27))[:,None]
    rgb[y<.29] = base*.71
    rgb[(y>=.29)&(y<.36)] = base*.83+18
    rgb[(y>height-.28)&(y<height-.20)] = base*.76
    rgb[y>height-.15] = base*.80+34
    bays = max(2,int(round((high-low)/1.45)))
    spacing = (high-low)/bays
    bay = np.minimum(bays-1,np.floor(u/spacing))
    offset = u-(bay+.5)*spacing
    entry = bay==bays//2
    bottom = np.where(entry,.06,.76)
    top = min(2.53,height-.48)
    half = np.where(entry,.30,min(.47,.33*spacing))
    opening = (abs(offset)<half+.095)&(y>bottom-.09)&(y<top+.12)
    rgb[opening] = (108,79,62) if is_brick else (117,111,100)
    frame = (abs(offset)<half+.043)&(y>bottom-.04)&(y<top+.057)
    rgb[frame] = (212,182,144) if is_brick else (224,219,196)
    glass = (abs(offset)<half)&(y>bottom)&(y<top)
    reflection = 13*np.clip((y-.6)/1.65,0,1)+6*np.sin((u+y)*2.8)
    window = np.where(entry[:,None], [58,70,66], [57,78,88])
    rgb[glass] = (window+reflection[:,None])[glass]
    muntins = glass & ((abs(offset)<.026)|(abs(y-1.96)<.031))
    rgb[muntins] = (129,111,88) if is_brick else (153,154,137)
    sill = ~entry & (abs(offset)<half+.12)&(abs(y-(bottom-.055))<.043)
    rgb[sill] = base*.70+42
    return rgb


class Town:
    def __init__(self, plan):
        self.plan = plan
        x0, z0, x1, z1 = plan["ground_bounds_m"]
        self.faces = [Face(1, 0., 1, (x0, x1, z0, z1), (159, 153, 144))]
        footprints = []
        for building in plan["buildings"]:
            a, b, c, d = building["footprint_m"]
            y, color = building["height_m"], tuple(building["rgb"])
            footprints.append((a, b, c, d))
            self.faces.extend((
                Face(0, a, -1, (0., y, b, d), color),
                Face(0, c, 1, (0., y, b, d), color),
                Face(2, b, -1, (a, c, 0., y), color),
                Face(2, d, 1, (a, c, 0., y), color),
                Face(1, y, 1, (a, c, b, d), (105, 113, 120)),
            ))
        self.footprints = footprints
        self.tour = np.asarray(plan["path"], dtype=float)
        if self.tour[0, 0] != 0 or np.any(np.diff(self.tour[:, 0]) <= 0):
            raise ValueError("The outdoor path needs increasing times starting at zero.")
        refs = plan["references"]
        if not 1 <= len(refs) <= 16 or len({row[0] for row in refs}) != len(refs):
            raise ValueError("Expected a distinct set of up to 16 reference cameras.")
        for _, x, z, _ in refs:
            if not self.walkable(x, z):
                raise ValueError("A reference camera is outside the walkway.")
        for seconds in np.linspace(0, self.tour[-1, 0], 240):
            x, z, _ = self.at_time(seconds)
            if not self.walkable(x, z):
                raise ValueError(f"The path leaves the walkway at {seconds:.2f} seconds.")

    def walkable(self, x, z):
        return any(inside_rect(x, z, rect) for rect in self.plan["sidewalks_m"]) and not any(
            inside_rect(x, z, (a-.22, b-.22, c+.22, d+.22)) for a,b,c,d in self.footprints
        )

    def at_time(self, seconds):
        i = int(np.clip(np.searchsorted(self.tour[:, 0], seconds)-1, 0, len(self.tour)-2))
        a, b = self.tour[i:i+2]
        u = (seconds-a[0])/(b[0]-a[0])
        # Interpolate positions linearly and turn slowly near the ends of each segment.
        turn = u*u*(3-2*u)
        return (*(a[1:3] + u*(b[1:3]-a[1:3])), a[3] + turn*yaw_difference(b[3],a[3]))

    def samples(self):
        grouped = [face.points() for face in self.faces]
        ground = grouped[0]
        hidden = np.zeros(len(ground), bool)
        for rect in self.footprints:
            hidden |= inside_rect(ground[:, 0], ground[:, 2], rect)
        grouped[0] = ground[~hidden]
        return np.concatenate(grouped), np.repeat(np.arange(1, len(grouped)+1), [len(points) for points in grouped])

    def normal_lookup(self):
        values = np.zeros((len(self.faces)+1,3), dtype=np.float32)
        for i, face in enumerate(self.faces, 1):
            values[i, face.axis] = face.sign
        return values

    def cast(self, camera, *, shade=False):
        width, height = camera.width, camera.height
        origin = camera.pose.center * CELL_METERS
        ray = camera.rays().astype(np.float32)
        depth = np.full((height,width), FAR, dtype=np.float32)
        plane = np.zeros(depth.shape, dtype=np.uint16)
        for index, face in enumerate(self.faces, 1):
            velocity = ray[..., face.axis]
            facing = velocity*face.sign < -1e-6
            t = np.divide(face.coordinate-origin[face.axis], velocity, out=np.zeros_like(depth), where=facing)
            a, b = face.plane_axes
            lo1, hi1, lo2, hi2 = face.bounds
            u, v = origin[a]+ray[...,a]*t, origin[b]+ray[...,b]*t
            hit = facing & (t > .03) & (t < depth) & (u >= lo1) & (u <= hi1) & (v >= lo2) & (v <= hi2)
            depth[hit], plane[hit] = t[hit], index
        depth[plane==0] = 0
        if not shade:
            return depth, plane
        points = origin + ray*depth[...,None]
        rgb = self.shade(points, plane, depth)
        return depth, plane, rgb

    def shade(self, points, plane, depth):
        palette = [(175,199,219), *(face.color for face in self.faces)]
        rgb = np.array(palette,dtype=np.float32)[plane]
        ground = plane==1
        x, z = points[ground][:,(0,2)].T
        sidewalk = np.zeros(len(x),bool)
        road = np.zeros(len(x),bool)
        for rect in self.plan["sidewalks_m"]:
            sidewalk |= inside_rect(x,z,rect)
        for rect in self.plan["roads_m"]:
            road |= inside_rect(x,z,rect)
        colors = rgb[ground]
        colors[sidewalk] = (187,181,167)
        colors[road] = (123,127,126)
        detail = np.clip((20-depth[ground])/13,0,1)
        variation,joint = masonry(x,z,.36,.25,.014)
        colors[road] += (detail*(24*variation-32*joint))[road,None]
        pavers = sidewalk & ~road
        variation,joint = masonry(x,z,.59,.41,.012)
        colors[pavers] += (detail*(20*variation-26*joint))[pavers,None]
        rgb[ground] = colors
        for index, face in enumerate(self.faces,1):
            if face.axis != 1:
                selected = plane==index
                rgb[selected] = facade(points[selected],face,depth[selected])
        normals = self.normal_lookup()[plane]
        lighting = np.clip(.91 + .13*(normals @ np.array([-.6, .68, -.5])),0,1.08)
        return np.rint(rgb*lighting[...,None]).clip(0,255).astype(np.uint8)


def camera_at(x, z, yaw, size=SIZE):
    pose = Pose(x/CELL_METERS,z/CELL_METERS,yaw)
    width, height = size
    f = width/(2*np.tan(np.radians(HORIZONTAL_FOV/2)))
    intrinsic = np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1]])
    return Camera(pose,intrinsic,width,height,pose.world_to_camera)

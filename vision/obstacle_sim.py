"""Small 3D renderer of the taped course with box obstacles, for obstacle tests.

The tape-only benchmark warps a flat picture through the calibration, which
cannot show anything that sticks up from the floor. This renderer uses a
pinhole camera at a known height instead, so boxes look like boxes: their
bottom edge sits on the floor and their sides rise toward the horizon, and
they shift against the floor texture as the robot moves (parallax).

World coordinates: x right, y forward at the start pose, z up, metres. The
robot pose is (x, y, yaw) with yaw positive to the left. Robot coordinates
match the planner: [left_m, forward_m] from the turn centre.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

SIZE = (640, 480)
TAPE_WIDTH_M = .048
HALF_LANE_M = .45


@dataclass(frozen=True)
class Camera:
    height_m: float = .12          # lens above the floor
    forward_m: float = .14         # lens ahead of the turn centre
    pitch_rad: float = math.radians(9)  # tilted down
    focal_px: float = 380.
    size: tuple = SIZE

    def robot_to_camera(self, points):
        """[left, forward, up] in robot coordinates -> camera x right, y down, z optical axis."""
        p = np.asarray(points, float).reshape(-1, 3)
        x = -p[:, 0]
        f = p[:, 1] - self.forward_m
        up = p[:, 2] - self.height_m
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        z = f * c - up * s
        y = -up * c - f * s
        return np.column_stack((x, y, z))

    def project(self, points):
        cam = self.robot_to_camera(points)
        w, h = self.size
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.focal_px * cam[:, 0] / cam[:, 2] + w / 2
            v = self.focal_px * cam[:, 1] / cam[:, 2] + h / 2
        return np.column_stack((u, v)), cam[:, 2]

    def pixel_rays_to_floor(self):
        """Robot-frame floor point [left, forward] seen by each pixel; NaN above the horizon."""
        w, h = self.size
        yy, xx = np.mgrid[:h, :w].astype(np.float64)
        dx = (xx - w / 2) / self.focal_px
        dy = (yy - h / 2) / self.focal_px
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        # Ray in robot axes for a unit optical-axis step.
        ray_left = -dx
        ray_forward = c - dy * s
        ray_up = -s - dy * c
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(ray_up < -1e-6, -self.height_m / ray_up, np.nan)
        return np.stack((t * ray_left, self.forward_m + t * ray_forward), -1)

    def calibration(self, path: Path):
        """Write a four-point calibration measured from this camera, like calibrate.py does."""
        ground = [(.30, 1.10), (-.30, 1.10), (-.30, .62), (.30, .62)]
        pixels, _ = self.project([(l, f, 0) for l, f in ground])
        data = {"version": 1, "source_size": list(self.size), "processed_size": list(self.size),
                "rotate": 0, "valid_image_quad_px": np.rint(pixels).astype(int).tolist(),
                "ground_quad_left_forward_m": [list(g) for g in ground],
                "camera_offset_left_forward_m": [0, 0]}
        path.write_text(json.dumps(data))
        return path


@dataclass(frozen=True)
class Box:
    x: float          # world centre, right
    y: float          # world centre, forward
    width: float      # along world x
    depth: float      # along world y
    height: float
    colour: tuple = (40, 90, 170)  # BGR cardboard brown


def world_to_robot(points, pose):
    """World [x right, y forward] -> robot [left, forward] for robot pose (x, y, yaw)."""
    p = np.asarray(points, float).reshape(-1, 2) - np.array(pose[:2])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    forward = p[:, 0] * -s + p[:, 1] * c
    right = p[:, 0] * c + p[:, 1] * s
    return np.column_stack((-right, forward))


def robot_to_world(points, pose):
    p = np.asarray(points, float).reshape(-1, 2)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    right, forward = -p[:, 0], p[:, 1]
    return np.column_stack((pose[0] + right * c - forward * s, pose[1] + right * s + forward * c))


class Scene:
    """A straight 90 cm lane along world +y, centred on x = 0, with boxes."""

    def __init__(self, boxes=(), camera=Camera(), seed=0, texture_m=.004, extent_m=8.):
        self.boxes, self.camera = tuple(boxes), camera
        rng = np.random.default_rng(seed)
        n = int(extent_m / texture_m)
        noise = sum(cv2.resize(rng.normal(0, 1, (n // k, n // k)).astype(np.float32), (n, n),
                               interpolation=cv2.INTER_CUBIC) * a for k, a in ((1, 6), (4, 10), (16, 8)))
        self.texture = np.clip(128 + noise, 60, 200).astype(np.float32)
        self.texture_m, self.extent_m = texture_m, extent_m
        self._rays = camera.pixel_rays_to_floor()

    def render(self, pose, rng=None):
        cam = self.camera
        w, h = cam.size
        rays = self._rays
        floor = np.isfinite(rays[..., 0])
        world = robot_to_world(np.nan_to_num(rays.reshape(-1, 2)), pose).reshape(h, w, 2)
        half = self.extent_m / 2
        map_x = ((world[..., 0] + half) / self.texture_m).astype(np.float32)
        map_y = ((world[..., 1] + 1) / self.texture_m).astype(np.float32)
        grey = cv2.remap(self.texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        image = np.repeat(grey[..., None], 3, -1) * np.array([1., 1.03, 1.01])
        across = np.abs(world[..., 0])
        tape = floor & (across >= HALF_LANE_M) & (across <= HALF_LANE_M + TAPE_WIDTH_M)
        image[tape] = (200, 120, 40)
        image[~floor] = (175, 180, 185)  # wall
        for box in sorted(self.boxes, key=lambda b: -np.hypot(*world_to_robot([(b.x, b.y)], pose)[0])):
            self._draw_box(image, box, pose)
        if rng is not None:
            image += rng.normal(0, 3, image.shape)
        image = np.clip(image, 0, 255).astype(np.uint8)
        _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)

    def _draw_box(self, image, box, pose):
        hx, hy = box.width / 2, box.depth / 2
        base = [(box.x - hx, box.y - hy), (box.x + hx, box.y - hy), (box.x + hx, box.y + hy), (box.x - hx, box.y + hy)]
        robot = world_to_robot(base, pose)
        corners = [(*p, 0.) for p in robot] + [(*p, box.height) for p in robot]
        faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
        shades = [1., .8, .65, .8, 1.15]
        pixels, depth = self.camera.project(corners)
        if (depth <= .02).any():
            return  # partly behind the lens: not drawn (out of view anyway)
        centre_cam = self.camera.robot_to_camera([(*robot.mean(0), box.height / 2)])[0]
        ordered = sorted(range(5), key=lambda i: -np.mean(depth[list(faces[i])]))
        for i in ordered:
            face = faces[i]
            pts = pixels[list(face)]
            # Back-face culling by comparing the face centre to the box centre seen from the lens.
            face_cam = self.camera.robot_to_camera([corners[k] for k in face]).mean(0)
            if np.dot(face_cam - centre_cam, face_cam) > 0:
                continue
            colour = np.clip(np.array(box.colour, float) * shades[i], 0, 255)
            cv2.fillConvexPoly(image, np.rint(pts).astype(np.int32), colour.tolist(), cv2.LINE_AA)

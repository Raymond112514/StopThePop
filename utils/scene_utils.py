import json
import os
import subprocess
from argparse import Namespace

import numpy as np
import torch

from gaussian_renderer import render
from scene.cameras import Camera
from utils.graphics_utils import focal2fov

PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)


def c2w_to_colmap(c2w):
    w2c = np.linalg.inv(c2w)
    return w2c[:3, :3].T, w2c[:3, 3]


def load_cameras(path):
    with open(path) as handle:
        raw = json.load(handle)
    cameras = []
    for entry in raw:
        rotation = np.array(entry["rotation"], dtype=np.float64)
        center = np.array(entry["position"], dtype=np.float64)
        c2w = np.eye(4)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = center
        cameras.append({
            "c2w": c2w,
            "width": int(entry["width"]),
            "height": int(entry["height"]),
            "fx": float(entry["fx"]),
            "fy": float(entry["fy"]),
            "name": str(entry.get("img_name", entry.get("id", len(cameras)))),
        })
    return cameras


def make_camera(c2w, src, width, height, uid):
    rotation, translation = c2w_to_colmap(c2w)
    fovx = focal2fov(src["fx"], src["width"])
    fovy = focal2fov(src["fy"], src["height"])
    image = torch.zeros(3, height, width)
    return Camera(uid, rotation, translation, fovx, fovy, image, None, src["name"], uid)


def resolve_scene(path):
    path = os.path.abspath(path)
    if os.path.isdir(path):
        root = path
        ply = os.path.join(root, "point_cloud", "iteration_30000", "point_cloud.ply")
    else:
        ply = path
        root = os.path.dirname(path)
        while not os.path.isfile(os.path.join(root, "cameras.json")):
            parent = os.path.dirname(root)
            if parent == root:
                raise RuntimeError("no cameras.json above %s" % path)
            root = parent
    for name in ("cameras.json", "cfg_args", "config.json"):
        if not os.path.isfile(os.path.join(root, name)):
            raise RuntimeError("scene is missing %s" % os.path.join(root, name))
    if not os.path.isfile(ply):
        raise RuntimeError("checkpoint ply not found: %s" % ply)
    return root, ply


def height_for(src, width):
    height = int(round(width * src["height"] / src["width"]))
    return height - height % 2


def camera_radius(cameras):
    centers = np.stack([cam["c2w"][:3, 3] for cam in cameras])
    return float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()) * 1.1


def render_image(cam, gaussians, bg, settings):
    image = render(cam, gaussians, PIPE, bg, splat_args=settings)["render"]
    return image.clamp(0, 1)


def find_ffmpeg():
    if subprocess.call(["which", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

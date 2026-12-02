# Render one camera as three panels and save an orbit around it.
# Left: vanilla sort on the pretrained scene.
# Middle: vanilla sort on the distilled scene.
# Right: StopThePop on the pretrained scene.

import argparse
import os
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from diff_gaussian_rasterization import ExtendedSettings
from scene.gaussian_model import GaussianModel
from utils.scene_utils import (
    find_ffmpeg,
    height_for,
    load_cameras,
    make_camera,
    render_image,
    resolve_scene,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDTH = 960
FRAMES = 48
YAW = 12.0
PITCH = 3.0
FPS = 12
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)


def axes(c2w):
    rotation = c2w[:3, :3]
    return rotation[:, 0], -rotation[:, 1], rotation[:, 2]


def rodrigues(v, axis, ang):
    k = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * np.dot(k, v) * (1 - np.cos(ang))


def look_c2w(eye, look, up):
    forward = look - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = eye
    return c2w


def subject_dist(xyz, c2w):
    _, _, forward = axes(c2w)
    rel = xyz - c2w[:3, 3]
    depth = rel @ forward
    lateral = np.linalg.norm(rel - depth[:, None] * forward, axis=1)
    mask = (depth > 0.15) & (lateral < depth * np.tan(np.deg2rad(18)))
    if int(mask.sum()) < 50:
        mask = depth > 0.15
    return float(np.quantile(depth[mask], 0.30))


def orbit(c2w, dist, n, yaw, yaw_bias=0.0):
    right, up, forward = axes(c2w)
    look = c2w[:3, 3] + forward * dist
    poses = []
    for i in range(n):
        t = 0.0 if n == 1 else i / (n - 1)
        s = t * t * t * (t * (t * 6 - 15) + 10)
        spin = np.deg2rad(yaw) * np.sin(2 * np.pi * s) + np.deg2rad(yaw_bias)
        offset = rodrigues(rodrigues(-forward * dist, up, spin), right, np.deg2rad(PITCH) * np.sin(2 * np.pi * s))
        poses.append(look_c2w(look + offset, look, up))
    return poses


def to_u8(image):
    if torch.is_tensor(image):
        image = image.detach().permute(1, 2, 0).float().cpu().numpy()
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def label(image, text):
    canvas = Image.new("RGB", (image.shape[1], image.shape[0] + 28), (0, 0, 0))
    canvas.paste(Image.fromarray(image), (0, 28))
    ImageDraw.Draw(canvas).text((8, 4), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(canvas)


class Stream:
    def __init__(self, path, width, height, fps, crf=18):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.proc = subprocess.Popen(
            [
                find_ffmpeg(), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "%dx%d" % (width, height), "-r", str(fps),
                "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", str(crf),
                path,
            ],
            stdin=subprocess.PIPE,
        )
        self.path = path
        self.n = 0

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.n += 1

    def close(self):
        self.proc.stdin.close()
        code = self.proc.wait()
        if code != 0:
            raise RuntimeError("ffmpeg failed for %s" % self.path)


def find_view(cameras, view):
    names = [cam["name"] for cam in cameras]
    if view in names:
        index = names.index(view)
        return index, cameras[index]
    if view.isdigit():
        index = int(view)
        if 0 <= index < len(cameras):
            return index, cameras[index]
    raise RuntimeError("no camera named or indexed %s" % view)


def output_paths(scene_name, view_name, output):
    if output is None:
        stem = os.path.join(ROOT, "output", "compare", scene_name, view_name)
    elif output.endswith(".mp4") or output.endswith(".png"):
        stem = os.path.splitext(output)[0]
    else:
        stem = os.path.join(output, view_name)
    return stem + ".mp4", stem + ".png"


def panel(cam, pretrained, distilled, bg, vanilla, stop, tag):
    return np.concatenate([
        label(to_u8(render_image(cam, pretrained, bg, vanilla)), "Vanilla 3DGS  ·  pretrained  ·  " + tag),
        label(to_u8(render_image(cam, distilled, bg, vanilla)), "Vanilla 3DGS  ·  distilled  ·  " + tag),
        label(to_u8(render_image(cam, pretrained, bg, stop)), "StopThePop  ·  pretrained  ·  " + tag),
    ], axis=1)


def main():
    parser = argparse.ArgumentParser(description="Compare pretrained vanilla, distilled vanilla, and StopThePop on one view.")
    parser.add_argument("--scene", required=True, help="Pretrained scene directory, or its point_cloud.ply")
    parser.add_argument("--view", required=True, help="Camera image name, or its index in cameras.json")
    parser.add_argument("--distilled", default=None, help="Distilled ply. Default: output/distill/<scene>/point_cloud.ply")
    parser.add_argument("--output", default=None, help="Output mp4 path or directory. A png of the camera itself is saved beside it.")
    args = parser.parse_args()

    root, ply = resolve_scene(args.scene)
    scene_name = os.path.basename(root.rstrip(os.sep))
    distilled_ply = args.distilled or os.path.join(ROOT, "output", "distill", scene_name, "point_cloud.ply")
    if not os.path.isfile(distilled_ply):
        raise RuntimeError("distilled checkpoint not found: %s" % distilled_ply)

    cameras = load_cameras(os.path.join(root, "cameras.json"))
    index, src = find_view(cameras, args.view)
    video_path, still_path = output_paths(scene_name, src["name"], args.output)
    white = "white_background=True" in open(os.path.join(root, "cfg_args")).read()
    bg = torch.tensor([1, 1, 1] if white else [0, 0, 0], dtype=torch.float32, device="cuda")
    vanilla = ExtendedSettings.from_json(os.path.join(ROOT, "configs", "vanilla.json"))
    stop = ExtendedSettings.from_json(os.path.join(root, "config.json"))

    pretrained = GaussianModel(3)
    pretrained.load_ply(ply)
    distilled = GaussianModel(3)
    distilled.load_ply(distilled_ply)
    height = height_for(src, WIDTH)
    dist = subject_dist(pretrained.get_xyz.detach().cpu().numpy(), src["c2w"])
    poses = orbit(src["c2w"], dist, FRAMES, YAW)
    cams = [make_camera(pose, src, WIDTH, height, i) for i, pose in enumerate(poses)]
    still_cam = make_camera(src["c2w"], src, WIDTH, height, 0)
    print("%s view %s idx %d  %dx%d  %d frames" % (scene_name, src["name"], index, WIDTH, height, FRAMES), flush=True)
    os.makedirs(os.path.dirname(still_path), exist_ok=True)

    with torch.no_grad():
        Image.fromarray(panel(still_cam, pretrained, distilled, bg, vanilla, stop, src["name"])).save(still_path)
        first = panel(cams[0], pretrained, distilled, bg, vanilla, stop, src["name"])
        video = Stream(video_path, first.shape[1], first.shape[0], FPS)
        video.write(first)
        for i, cam in enumerate(cams[1:], start=1):
            video.write(panel(cam, pretrained, distilled, bg, vanilla, stop, src["name"]))
            if i % 12 == 0:
                print("frame %d/%d" % (i, len(cams)), flush=True)
        video.close()
    print(still_path, flush=True)
    print(video_path, flush=True)


if __name__ == "__main__":
    main()

# Load a pretrained scene, render a sample of its cameras with StopThePop,
# and fit the vanilla rasterizer to those images with MSE.

import argparse
import json
import os
from argparse import Namespace

import numpy as np
import torch

from diff_gaussian_rasterization import ExtendedSettings
from scene.gaussian_model import GaussianModel
from utils.scene_utils import camera_radius, height_for, load_cameras, make_camera, render_image, resolve_scene

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDTH = 960
STEPS = 800
SEED = 0


def output_ply(path):
    path = os.path.abspath(path)
    if path.endswith(".ply"):
        return path
    return os.path.join(path, "point_cloud.ply")


def sample_views(cameras, n_views, seed):
    if n_views < 1:
        raise RuntimeError("need at least one camera view")
    if n_views > len(cameras):
        raise RuntimeError("asked for %d views but the scene has %d cameras" % (n_views, len(cameras)))
    order = sorted(range(len(cameras)), key=lambda i: cameras[i]["name"])
    rng = np.random.RandomState(seed)
    edges = np.linspace(0, len(order), n_views + 1).astype(int)
    return [order[int(rng.randint(a, b))] for a, b in zip(edges[:-1], edges[1:])]


def train(gaussians, bg, vanilla, cams, targets, extent, steps):
    gaussians.spatial_lr_scale = extent
    gaussians.training_setup(Namespace(
        percent_dense=0.01,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=steps,
        feature_lr=0.0025,
        opacity_lr=0.05,
        scaling_lr=0.005,
        rotation_lr=0.001,
    ))
    order = np.arange(len(cams))
    rng = np.random.RandomState(SEED)
    losses = []
    for step in range(1, steps + 1):
        if (step - 1) % len(cams) == 0:
            rng.shuffle(order)
        view = int(order[(step - 1) % len(cams)])
        gaussians.update_learning_rate(step)
        image = render_image(cams[view], gaussians, bg, vanilla)
        loss = torch.nn.functional.mse_loss(image, targets[view])
        loss.backward()
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step == 1 or step % 50 == 0:
            print("step %d view %d mse %.6f" % (step, view, losses[-1]), flush=True)
    del gaussians.optimizer
    return losses


def main():
    parser = argparse.ArgumentParser(description="Fit vanilla 3DGS to StopThePop renders of a pretrained scene.")
    parser.add_argument("--checkpoint", required=True, help="Pretrained scene directory, or its point_cloud.ply")
    parser.add_argument("--views", type=int, default=None, help="Number of camera views. Default: every camera pose in the scene.")
    parser.add_argument("--output", required=True, help="Output ply path, or a directory to write point_cloud.ply into")
    parser.add_argument("--steps", type=int, default=STEPS, help="Optimization steps. Default: %d." % STEPS)
    args = parser.parse_args()

    root, ply = resolve_scene(args.checkpoint)
    out_ply = output_ply(args.output)
    if os.path.abspath(out_ply) == os.path.abspath(ply):
        raise RuntimeError("refusing to overwrite the pretrained checkpoint: %s" % ply)

    cameras = load_cameras(os.path.join(root, "cameras.json"))
    white = "white_background=True" in open(os.path.join(root, "cfg_args")).read()
    bg = torch.tensor([1, 1, 1] if white else [0, 0, 0], dtype=torch.float32, device="cuda")
    vanilla = ExtendedSettings.from_json(os.path.join(ROOT, "configs", "vanilla.json"))
    stop = ExtendedSettings.from_json(os.path.join(root, "config.json"))
    gaussians = GaussianModel(3)
    gaussians.load_ply(ply)
    n_views = len(cameras) if args.views is None else args.views
    chosen = sample_views(cameras, n_views, SEED)
    src = cameras[chosen[0]]
    height = height_for(src, WIDTH)
    cams = [make_camera(cameras[i]["c2w"], cameras[i], WIDTH, height, k) for k, i in enumerate(chosen)]
    print("scene %s  %d gaussians  %d views  %dx%d" % (
        root, int(gaussians.get_xyz.shape[0]), n_views, WIDTH, height), flush=True)
    print("train", " ".join(cameras[i]["name"] for i in chosen), flush=True)

    stamp = os.stat(ply)
    count = int(gaussians.get_xyz.shape[0])
    with torch.no_grad():
        targets = [render_image(cam, gaussians, bg, stop).detach() for cam in cams]
    losses = train(gaussians, bg, vanilla, cams, targets, camera_radius(cameras), args.steps)
    after = os.stat(ply)
    if (stamp.st_mtime_ns, stamp.st_size, stamp.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
        raise RuntimeError("pretrained checkpoint changed")
    if int(gaussians.get_xyz.shape[0]) != count:
        raise RuntimeError("splat count changed")

    gaussians.save_ply(out_ply)
    record = {
        "checkpoint": ply,
        "scene": root,
        "views": [cameras[i]["name"] for i in chosen],
        "width": WIDTH,
        "height": height,
        "steps": args.steps,
        "final_mse": losses[-1],
        "output": out_ply,
    }
    record_path = os.path.splitext(out_ply)[0] + "_views.json"
    with open(record_path, "w") as handle:
        json.dump(record, handle, indent=2)
    print("saved %s" % out_ply, flush=True)
    print("views %s" % record_path, flush=True)


if __name__ == "__main__":
    main()

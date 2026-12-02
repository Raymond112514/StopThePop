# Fine-tune on two viewing directions, then render a smooth orbit around a
# held-out camera. The original ply is never opened for writing.

import json
import os
import sys

ROOT = "/home/raymond112514/StopThePop"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from vanilla_match_pop_video import SCENES, load_raft, render_scene
from vanilla_match_experiment import load_scene, make_sweep, render_np, train_copy
from popping_utils.flip import LDRFLIPLoss

OUT = os.path.join(ROOT, "pretrained", "vanilla_match_directions")
PER_DIRECTION = 8


def choose(cameras):
    order = sorted(range(len(cameras)), key=lambda i: cameras[i]["name"])
    n = len(order)
    train_ids = [order[n // 4], order[3 * n // 4]]
    c0 = cameras[train_ids[0]]["c2w"][:3, 3]
    c1 = cameras[train_ids[1]]["c2w"][:3, 3]
    best, held = -1.0, order[0]
    for i in order:
        if i in train_ids:
            continue
        dist = min(np.linalg.norm(cameras[i]["c2w"][:3, 3] - c0), np.linalg.norm(cameras[i]["c2w"][:3, 3] - c1))
        if dist > best:
            best, held = dist, i
    return train_ids, held


def run(name, model, flip_loss):
    scene = load_scene(name)
    train_ids, held = choose(scene["cameras"])
    cams, targets = [], []
    names = []
    with torch.no_grad():
        for cam_index in train_ids:
            src, dist, _, sweep = make_sweep(scene, cam_index, PER_DIRECTION, 0.0)
            rendered = [render_np(cam, scene["gaussians"], scene["bg"], scene["stop"]) for cam in sweep]
            cams.extend(sweep)
            targets.extend(rendered)
            names.append(src["name"])
            print("train direction %s dist %.3f" % (src["name"], dist), flush=True)
    held_name = scene["cameras"][held]["name"]
    print("held-out camera %s" % held_name, flush=True)
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    out_ply = os.path.join(out_dir, "point_cloud.ply")
    stamp = os.stat(scene["ply"])
    out_ply, losses = train_copy(scene, cams, targets, scene["ply"], out_ply=out_ply)
    after = os.stat(scene["ply"])
    if (stamp.st_mtime_ns, stamp.st_size, stamp.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
        raise RuntimeError("original ply changed")
    del scene
    torch.cuda.empty_cache()
    video = os.path.join(out_dir, "heldout.mp4")
    render_scene(model, flip_loss, name, held, ply=out_ply, yaw_bias=0.0, out_path=video)
    with open(os.path.join(out_dir, "split.json"), "w") as handle:
        json.dump({
            "train_images": names,
            "heldout_image": held_name,
            "frames_per_direction": PER_DIRECTION,
            "final_train_loss": losses[-1],
            "video": video,
        }, handle, indent=2)


def main():
    model = load_raft()
    flip_loss = LDRFLIPLoss()
    chosen = {name: index for name, index in SCENES}
    names = sys.argv[1:] or list(chosen)
    for name in names:
        run(name, model, flip_loss)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

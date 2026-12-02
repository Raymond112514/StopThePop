# Fine-tune a copy of one scene on a few views spread around the capture,
# then render a smooth path through those views and through the rest.
# The original ply is never opened for writing.

import json
import os
import subprocess
import sys
from argparse import Namespace

ROOT = "/home/raymond112514/StopThePop"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from gaussian_renderer import render
from render_video import quat_to_rotation, rotation_to_quat, slerp
from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss
from vanilla_match_experiment import (
    PIPE,
    WIDTH,
    find_ffmpeg,
    height_for,
    label,
    load_scene,
    make_camera,
    render_np,
    save_ply_copy,
    to_u8,
    train_copy,
)

OUT = os.path.join(ROOT, "pretrained", "vanilla_match_global")
SCENE = "train"
N_VIEWS = 8
SEED = 0
STEPS = 800
NEAR = 8
SUBSTEPS = 2
FPS = 12


def capture_order(cameras):
    return sorted(cameras, key=lambda cam: cam["name"])


def sample_stratified(n_cams, n_views, seed):
    # One random camera inside each equal slice of the capture.
    rng = np.random.RandomState(seed)
    edges = np.linspace(0, n_cams, n_views + 1).astype(int)
    return [int(rng.randint(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def build_path(cameras, substeps):
    path = []
    for i in range(len(cameras) - 1):
        a, b = cameras[i], cameras[i + 1]
        qa = rotation_to_quat(a["c2w"][:3, :3])
        qb = rotation_to_quat(b["c2w"][:3, :3])
        for s in range(substeps):
            t = s / float(substeps)
            c2w = np.eye(4)
            c2w[:3, :3] = quat_to_rotation(slerp(qa, qb, t))
            c2w[:3, 3] = (1.0 - t) * a["c2w"][:3, 3] + t * b["c2w"][:3, 3]
            path.append({"c2w": c2w, "src": a, "along": i + t})
    last = cameras[-1]
    path.append({"c2w": last["c2w"].copy(), "src": last, "along": float(len(cameras) - 1)})
    return path


def runs(mask):
    found = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            found.append((start, i))
            start = None
    if start is not None:
        found.append((start, len(mask)))
    return found


def top1(diff):
    flat = diff.reshape(-1)
    k = max(1, int(flat.numel()) // 100)
    return float(torch.topk(flat, k).values.mean())


def rgb_change(a, b):
    return torch.mean(torch.abs(a - b), dim=0)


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


def panel(original, updated, stop, tag):
    row = np.concatenate([
        label(to_u8(original), "Original vanilla  ·  " + tag),
        label(to_u8(updated), "Updated vanilla  ·  " + tag),
        label(to_u8(stop), "StopThePop  ·  " + tag),
    ], axis=1)
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    scene = load_scene(SCENE)
    original_ply = scene["ply"]
    stamp = os.stat(original_ply)
    ordered = capture_order(scene["cameras"])
    chosen = sample_stratified(len(ordered), N_VIEWS, SEED)
    names = [ordered[i]["name"] for i in chosen]
    print("scene %s cameras %d sampled %s" % (SCENE, len(ordered), " ".join(names)), flush=True)

    height = height_for(ordered[0])
    train_cams = [make_camera(ordered[i]["c2w"], ordered[i], WIDTH, height, k) for k, i in enumerate(chosen)]
    with torch.no_grad():
        targets = [render_np(cam, scene["gaussians"], scene["bg"], scene["stop"]) for cam in train_cams]
        before = [render_np(cam, scene["gaussians"], scene["bg"], scene["vanilla"]) for cam in train_cams]
    seen_l1_before = float(np.mean([l1_loss(a, b).item() for a, b in zip(before, targets)]))
    print("exact seen L1 before %.5f" % seen_l1_before, flush=True)

    out_dir = os.path.join(OUT, SCENE)
    out_ply = os.path.join(out_dir, "point_cloud.ply")
    out_ply, losses = train_copy(scene, train_cams, targets, original_ply, out_ply=out_ply)
    after_stat = os.stat(original_ply)
    if (stamp.st_mtime_ns, stamp.st_size, stamp.st_ino) != (after_stat.st_mtime_ns, after_stat.st_size, after_stat.st_ino):
        raise RuntimeError("original ply changed")

    tuned = GaussianModel(3)
    tuned.load_ply(out_ply)
    if int(tuned.get_xyz.shape[0]) != int(scene["gaussians"].get_xyz.shape[0]):
        raise RuntimeError("saved ply has a different splat count")
    original = GaussianModel(3)
    original.load_ply(original_ply)

    with torch.no_grad():
        tuned_seen = [render_np(cam, tuned, scene["bg"], scene["vanilla"]) for cam in train_cams]
    seen_l1_after = float(np.mean([l1_loss(a, b).item() for a, b in zip(tuned_seen, targets)]))
    per_view = []
    for name, a, b, c in zip(names, before, tuned_seen, targets):
        per_view.append({
            "image": name,
            "l1_before": float(l1_loss(a, c).item()),
            "l1_after": float(l1_loss(b, c).item()),
        })
    print("exact seen L1 after %.5f" % seen_l1_after, flush=True)
    del before, tuned_seen

    path = build_path(ordered, SUBSTEPS)
    train_idx = np.asarray(chosen, dtype=np.float64)
    nearest = []
    seen_mask = []
    for frame in path:
        dist = np.abs(train_idx - frame["along"])
        j = int(np.argmin(dist))
        nearest.append(names[j])
        seen_mask.append(bool(dist[j] <= NEAR))
    seen_runs = runs(seen_mask)
    unseen_runs = runs([not flag for flag in seen_mask])
    unseen_arc = max(unseen_runs, key=lambda span: span[1] - span[0])
    print("path frames %d seen runs %d unseen arc %d-%d" % (
        len(path), len(seen_runs), unseen_arc[0], unseen_arc[1]), flush=True)

    cams = [make_camera(frame["c2w"], frame["src"], WIDTH, height, i) for i, frame in enumerate(path)]
    sample = panel(
        render_np(cams[0], original, scene["bg"], scene["vanilla"]),
        render_np(cams[0], tuned, scene["bg"], scene["vanilla"]),
        render_np(cams[0], original, scene["bg"], scene["stop"]),
        "unseen",
    )
    full = Stream(os.path.join(out_dir, "full_path.mp4"), sample.shape[1], sample.shape[0], FPS)
    seen_video = Stream(os.path.join(out_dir, "seen_path.mp4"), sample.shape[1], sample.shape[0], FPS)
    unseen_video = Stream(os.path.join(out_dir, "unseen_path.mp4"), sample.shape[1], sample.shape[0], FPS)

    buckets = {
        "seen": {"l1_before": 0.0, "l1_after": 0.0, "n": 0, "pop_before": [], "pop_after": []},
        "unseen": {"l1_before": 0.0, "l1_after": 0.0, "n": 0, "pop_before": [], "pop_after": []},
    }
    prev = None
    with torch.no_grad():
        for i, cam in enumerate(cams):
            van = render_np(cam, original, scene["bg"], scene["vanilla"])
            upd = render_np(cam, tuned, scene["bg"], scene["vanilla"])
            stp = render_np(cam, original, scene["bg"], scene["stop"])
            region = "seen" if seen_mask[i] else "unseen"
            tag = ("%s  ·  %s" % (region, nearest[i])) if region == "seen" else "unseen"
            row = panel(van, upd, stp, tag)
            full.write(row)
            if region == "seen":
                seen_video.write(row)
            else:
                unseen_video.write(row)
            bucket = buckets[region]
            bucket["l1_before"] += float(l1_loss(van, stp).item())
            bucket["l1_after"] += float(l1_loss(upd, stp).item())
            bucket["n"] += 1
            if prev is not None and seen_mask[i] == seen_mask[i - 1]:
                pop_before = torch.clamp(rgb_change(van, prev[0]) - rgb_change(stp, prev[2]), min=0)
                pop_after = torch.clamp(rgb_change(upd, prev[1]) - rgb_change(stp, prev[2]), min=0)
                bucket["pop_before"].append(top1(pop_before))
                bucket["pop_after"].append(top1(pop_after))
            prev = (van, upd, stp)
            if i % 50 == 0:
                print("path %d/%d" % (i, len(cams)), flush=True)
    full.close()
    seen_video.close()
    unseen_video.close()

    def pack(bucket):
        n = max(bucket["n"], 1)
        return {
            "frames": bucket["n"],
            "l1_before": bucket["l1_before"] / n,
            "l1_after": bucket["l1_after"] / n,
            "pop_top1_mean_before": float(np.mean(bucket["pop_before"])) if bucket["pop_before"] else None,
            "pop_top1_mean_after": float(np.mean(bucket["pop_after"])) if bucket["pop_after"] else None,
            "pop_top1_max_before": float(np.max(bucket["pop_before"])) if bucket["pop_before"] else None,
            "pop_top1_max_after": float(np.max(bucket["pop_after"])) if bucket["pop_after"] else None,
        }

    metrics = {
        "scene": SCENE,
        "cameras": len(ordered),
        "sampled_images": names,
        "sampled_indices": chosen,
        "near_cameras": NEAR,
        "steps": STEPS,
        "splat_count": int(tuned.get_xyz.shape[0]),
        "original_ply": original_ply,
        "updated_ply": os.path.abspath(out_ply),
        "original_ply_unchanged": True,
        "exact_seen_l1_before": seen_l1_before,
        "exact_seen_l1_after": seen_l1_after,
        "per_view": per_view,
        "seen_path": pack(buckets["seen"]),
        "unseen_path": pack(buckets["unseen"]),
        "unseen_arc_frames": [unseen_arc[0], unseen_arc[1]],
        "final_train_loss": losses[-1],
        "loss_first": losses[0],
        "videos": {
            "full": os.path.join(out_dir, "full_path.mp4"),
            "seen": os.path.join(out_dir, "seen_path.mp4"),
            "unseen": os.path.join(out_dir, "unseen_path.mp4"),
        },
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps({
        "exact_seen_l1_before": seen_l1_before,
        "exact_seen_l1_after": seen_l1_after,
        "seen_path": metrics["seen_path"],
        "unseen_path": metrics["unseen_path"],
        "videos": metrics["videos"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

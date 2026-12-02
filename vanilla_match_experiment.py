# Fine-tune a copy of a Gaussian scene so vanilla 3DGS matches StopThePop
# frames on one camera sweep, then test a shifted sweep. The original ply is
# never opened for writing.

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
from PIL import Image, ImageDraw, ImageFont

from diff_gaussian_rasterization import ExtendedSettings
from gaussian_renderer import render
from render_video import find_ffmpeg, load_cameras, make_camera
from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss

OUT = os.path.join(ROOT, "pretrained", "vanilla_match")
WIDTH = 960
TRAIN_FRAMES = 16
TEST_FRAMES = 16
YAW = 12.0
PITCH = 3.0
STEPS = 800
YAW_BIAS = 4.0
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
CANDIDATES = (
    ("train", 188),
    ("playroom", 162),
    ("kitchen", None),
    ("truck", None),
    ("bicycle", None),
)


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


def camera_radius(cameras):
    centers = np.stack([c["c2w"][:3, 3] for c in cameras])
    center = centers.mean(axis=0)
    return float(np.linalg.norm(centers - center, axis=1).max()) * 1.1


def height_for(src, width=WIDTH):
    height = int(round(width * src["height"] / src["width"]))
    return height - height % 2


def render_np(cam, gaussians, bg, settings):
    image = render(cam, gaussians, PIPE, bg, splat_args=settings)["render"]
    return image.clamp(0, 1).detach()


def temporal_maps(frames):
    return [torch.mean(torch.abs(frames[i] - frames[i - 1]), dim=0) for i in range(1, len(frames))]


def pop_report(vanilla, stable):
    # Excess temporal change of vanilla over the stable renderer.
    excesses = []
    for van, stp in zip(temporal_maps(vanilla), temporal_maps(stable)):
        excess = torch.clamp(van - stp, min=0)
        flat = excess.reshape(-1)
        k = max(1, flat.numel() // 100)
        top = torch.topk(flat, k).values.mean()
        excesses.append((excess, float(top), float(torch.quantile(flat, 0.995))))
    peak = int(np.argmax([row[1] for row in excesses]))
    return excesses, peak


def to_u8(image):
    if torch.is_tensor(image):
        image = image.detach().permute(1, 2, 0).float().cpu().numpy()
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def label(image, text):
    canvas = Image.new("RGB", (image.shape[1], image.shape[0] + 28), (0, 0, 0))
    canvas.paste(Image.fromarray(image), (0, 28))
    ImageDraw.Draw(canvas).text((8, 4), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(canvas)


def sobel(image):
    gray = image.detach().float().mean(dim=0)
    gx = torch.mean(torch.abs(gray[:, 1:] - gray[:, :-1]))
    gy = torch.mean(torch.abs(gray[1:, :] - gray[:-1, :]))
    return float(gx + gy)


def save_ply_copy(gaussians, path, original):
    path = os.path.abspath(path)
    original = os.path.abspath(original)
    if path == original or os.path.dirname(path) == os.path.dirname(original):
        raise RuntimeError("refusing to write beside the original ply: %s" % path)
    if "iteration_30000" in path:
        raise RuntimeError("refusing to write into the original checkpoint: %s" % path)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    # save_ply writes only the path it is given.
    gaussians.save_ply(path)
    return path


def scene_paths(name):
    root = os.path.join(ROOT, "pretrained", name)
    ply = os.path.join(root, "point_cloud", "iteration_30000", "point_cloud.ply")
    return root, ply


def load_scene(name):
    root, ply = scene_paths(name)
    cameras = load_cameras(os.path.join(root, "cameras.json"))
    white = "white_background=True" in open(os.path.join(root, "cfg_args")).read()
    bg = torch.tensor([1, 1, 1] if white else [0, 0, 0], dtype=torch.float32, device="cuda")
    gaussians = GaussianModel(3)
    gaussians.load_ply(ply)
    vanilla = ExtendedSettings.from_json(os.path.join(ROOT, "configs", "vanilla.json"))
    stop = ExtendedSettings.from_json(os.path.join(root, "config.json"))
    return {
        "name": name,
        "root": root,
        "ply": os.path.abspath(ply),
        "cameras": cameras,
        "bg": bg,
        "gaussians": gaussians,
        "vanilla": vanilla,
        "stop": stop,
        "extent": camera_radius(cameras),
    }


def make_sweep(scene, index, n, yaw_bias, width=WIDTH):
    cameras = scene["cameras"]
    idx = len(cameras) // 2 if index is None else min(index, len(cameras) - 1)
    src = cameras[idx]
    dist = subject_dist(scene["gaussians"].get_xyz.detach().cpu().numpy(), src["c2w"])
    poses = orbit(src["c2w"], dist, n, YAW, yaw_bias=yaw_bias)
    height = height_for(src, width)
    cams = [make_camera(pose, src, width, height, i) for i, pose in enumerate(poses)]
    return src, dist, poses, cams


def render_sweep(scene, cams, settings):
    frames = []
    for cam in cams:
        frames.append(render_np(cam, scene["gaussians"], scene["bg"], settings))
    return frames


def scout():
    # Low-resolution pass over a few scenes. The score is the mean temporal
    # jump of vanilla above StopThePop, inside the worst 1% of pixels.
    best = None
    for name, index in CANDIDATES:
        scene = load_scene(name)
        _, _, _, cams = make_sweep(scene, index, 12, 0.0, width=640)
        # Scout at the same poses but the camera objects already use WIDTH.
        vanilla = render_sweep(scene, cams, scene["vanilla"])
        stable = render_sweep(scene, cams, scene["stop"])
        excesses, peak = pop_report(vanilla, stable)
        score = excesses[peak][1]
        print("scout %s peak frame %d top1 excess %.5f p99.5 %.5f" % (name, peak + 1, score, excesses[peak][2]), flush=True)
        if best is None or score > best[0]:
            best = (score, name, index, peak)
        del scene, vanilla, stable
        torch.cuda.empty_cache()
    print("scout chose %s" % best[1], flush=True)
    return best[1], best[2]


def train_copy(scene, cams, targets, original_ply, out_ply=None):
    gaussians = scene["gaussians"]
    count = int(gaussians.get_xyz.shape[0])
    gaussians.spatial_lr_scale = scene["extent"]
    opt = Namespace(
        percent_dense=0.01,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=STEPS,
        feature_lr=0.0025,
        opacity_lr=0.05,
        scaling_lr=0.005,
        rotation_lr=0.001,
    )
    gaussians.training_setup(opt)
    order = np.arange(len(cams))
    rng = np.random.RandomState(0)
    losses = []
    for step in range(1, STEPS + 1):
        if (step - 1) % len(cams) == 0:
            rng.shuffle(order)
        view = int(order[(step - 1) % len(cams)])
        gaussians.update_learning_rate(step)
        image = render(cams[view], gaussians, PIPE, scene["bg"], splat_args=scene["vanilla"])["render"]
        loss = l1_loss(image.clamp(0, 1), targets[view])
        loss.backward()
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == 1:
            print("step %d view %d l1 %.5f" % (step, view, losses[-1]), flush=True)
    if int(gaussians.get_xyz.shape[0]) != count:
        raise RuntimeError("splat count changed")
    if out_ply is None:
        out_ply = os.path.join(OUT, scene["name"], "point_cloud.ply")
    save_ply_copy(gaussians, out_ply, original_ply)
    return out_ply, losses


def crop_box(excess, size=192):
    height, width = excess.shape
    size = min(size, height, width)
    flat = excess.reshape(-1)
    k = max(1, flat.numel() // 100)
    index = torch.topk(flat, k).indices
    ys = (index // width).float()
    xs = (index % width).float()
    cy, cx = int(ys.mean()), int(xs.mean())
    y0 = min(max(cy - size // 2, 0), height - size)
    x0 = min(max(cx - size // 2, 0), width - size)
    return y0, x0, size


def write_video(frame_dir, path):
    subprocess.check_call([
        find_ffmpeg(), "-y", "-loglevel", "error",
        "-framerate", "12", "-i", os.path.join(frame_dir, "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path,
    ])


def main(name=None, index=None):
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    if name is None:
        name, index = scout()
    scene = load_scene(name)
    original_ply = scene["ply"]
    stamp = os.stat(original_ply)
    src, dist, train_poses, train_cams = make_sweep(scene, index, TRAIN_FRAMES, 0.0)
    print("train sweep %s %s dist %.3f %dx%d extent %.3f gaussians %d" % (
        name, src["name"], dist, WIDTH, height_for(src), scene["extent"], scene["gaussians"].get_xyz.shape[0]), flush=True)

    with torch.no_grad():
        train_van = render_sweep(scene, train_cams, scene["vanilla"])
        train_stp = render_sweep(scene, train_cams, scene["stop"])
    train_excess, train_peak = pop_report(train_van, train_stp)
    print("train pop at frame %d top1 %.5f" % (train_peak + 1, train_excess[train_peak][1]), flush=True)

    # Shift the same orbit until the original scene still pops there.
    test_pack = None
    for bias in (YAW_BIAS, -YAW_BIAS, 2.0 * YAW_BIAS, -2.0 * YAW_BIAS):
        _, _, poses, cams = make_sweep(scene, index, TEST_FRAMES, bias)
        with torch.no_grad():
            van = render_sweep(scene, cams, scene["vanilla"])
            stp = render_sweep(scene, cams, scene["stop"])
        excess, peak = pop_report(van, stp)
        score = excess[peak][1]
        print("test bias %+.1f pop at frame %d top1 %.5f" % (bias, peak + 1, score), flush=True)
        pack = {"bias": bias, "poses": poses, "cams": cams, "van": van, "stp": stp, "excess": excess, "peak": peak, "score": score}
        if test_pack is None or score > test_pack["score"]:
            test_pack = pack
        if score >= 0.5 * train_excess[train_peak][1]:
            test_pack = pack
            break
    test_bias = test_pack["bias"]
    test_poses = test_pack["poses"]
    test_cams = test_pack["cams"]
    test_van = test_pack["van"]
    test_stp = test_pack["stp"]
    test_excess = test_pack["excess"]
    test_peak = test_pack["peak"]
    print("using test yaw bias %+.1f" % test_bias, flush=True)

    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train_poses.json"), "w") as handle:
        json.dump([pose.tolist() for pose in train_poses], handle)
    with open(os.path.join(out_dir, "test_poses.json"), "w") as handle:
        json.dump([pose.tolist() for pose in test_poses], handle)
    target_dir = os.path.join(out_dir, "stopthepop_train")
    os.makedirs(target_dir, exist_ok=True)
    for i, frame in enumerate(train_stp):
        Image.fromarray(to_u8(frame)).save(os.path.join(target_dir, "%05d.png" % i))

    # Targets stay on GPU. Training renders vanilla against them.
    out_ply, losses = train_copy(scene, train_cams, train_stp, original_ply)
    after = os.stat(original_ply)
    if (stamp.st_mtime_ns, stamp.st_size, stamp.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
        raise RuntimeError("original ply changed")

    tuned = GaussianModel(3)
    tuned.load_ply(out_ply)
    if int(tuned.get_xyz.shape[0]) != int(scene["gaussians"].get_xyz.shape[0]):
        raise RuntimeError("saved ply has a different splat count")
    scene["gaussians"] = tuned
    with torch.no_grad():
        tuned_test = render_sweep(scene, test_cams, scene["vanilla"])
        tuned_train = render_sweep(scene, train_cams, scene["vanilla"])
    tuned_excess, _ = pop_report(tuned_test, test_stp)

    def mean_l1(preds, targets):
        return float(np.mean([l1_loss(a, b).item() for a, b in zip(preds, targets)]))

    y0, x0, size = crop_box(test_excess[test_peak][0], 192)
    box = (slice(y0, y0 + size), slice(x0, x0 + size))

    def crop_sharp(frames):
        return float(np.mean([sobel(frame[:, y0:y0 + size, x0:x0 + size]) for frame in frames]))

    metrics = {
        "scene": name,
        "image": src["name"],
        "camera_index": len(scene["cameras"]) // 2 if index is None else index,
        "width": WIDTH,
        "height": height_for(src),
        "subject_distance": dist,
        "train_frames": TRAIN_FRAMES,
        "test_frames": TEST_FRAMES,
        "test_yaw_bias_deg": test_bias,
        "steps": STEPS,
        "splat_count": int(tuned.get_xyz.shape[0]),
        "original_ply": original_ply,
        "updated_ply": os.path.abspath(out_ply),
        "original_ply_unchanged": True,
        "train_l1_before": mean_l1(train_van, train_stp),
        "train_l1_after": mean_l1(tuned_train, train_stp),
        "test_l1_before": mean_l1(test_van, test_stp),
        "test_l1_after": mean_l1(tuned_test, test_stp),
        "train_pop_top1": train_excess[train_peak][1],
        "test_pop_top1_before": test_excess[test_peak][1],
        "test_pop_top1_after": tuned_excess[test_peak][1],
        "test_pop_series_before": [row[1] for row in test_excess],
        "test_pop_series_after": [row[1] for row in tuned_excess],
        "test_stop_temporal_top1": [float(torch.topk(m.reshape(-1), max(1, m.numel() // 100)).values.mean()) for m in temporal_maps(test_stp)],
        "sharpness_before": crop_sharp(test_van),
        "sharpness_after": crop_sharp(tuned_test),
        "sharpness_stop": crop_sharp(test_stp),
        "pop_crop": [x0, y0, size],
        "final_train_loss": losses[-1],
        "loss_first": losses[0],
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as handle:
        json.dump(metrics, handle, indent=2)

    # Jump pair on the held-out sweep: the frame where the original pops most.
    jump = test_peak + 1
    panels = []
    for title, frames in (
        ("Original vanilla", test_van),
        ("Updated vanilla", tuned_test),
        ("StopThePop", test_stp),
    ):
        pair = np.concatenate([to_u8(frames[jump - 1]), to_u8(frames[jump])], axis=1)
        crop = np.concatenate([
            to_u8(frames[jump - 1])[y0:y0 + size, x0:x0 + size],
            to_u8(frames[jump])[y0:y0 + size, x0:x0 + size],
        ], axis=1)
        panels.append(label(pair, title + "  frame %d | %d" % (jump - 1, jump)))
        panels.append(label(crop, title + " crop"))
    Image.fromarray(np.concatenate(panels[0::2], axis=0)).save(os.path.join(out_dir, "heldout_jump.png"))
    Image.fromarray(np.concatenate(panels[1::2], axis=0)).save(os.path.join(out_dir, "heldout_jump_crop.png"))

    frame_dir = os.path.join(out_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    for i in range(TEST_FRAMES):
        row = np.concatenate([
            label(to_u8(test_van[i])[y0:y0 + size, x0:x0 + size], "Original vanilla"),
            label(to_u8(tuned_test[i])[y0:y0 + size, x0:x0 + size], "Updated vanilla"),
            label(to_u8(test_stp[i])[y0:y0 + size, x0:x0 + size], "StopThePop"),
        ], axis=1)
        Image.fromarray(row).save(os.path.join(frame_dir, "%05d.png" % i))
    write_video(frame_dir, os.path.join(out_dir, "heldout_crop.mp4"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    tt = np.arange(1, TEST_FRAMES)
    ax.plot(tt, metrics["test_pop_series_before"], color="#a33b3b", lw=2.0, label="Original vanilla")
    ax.plot(tt, metrics["test_pop_series_after"], color="#2f7d4a", lw=2.0, label="Updated vanilla")
    ax.plot(tt, metrics["test_stop_temporal_top1"], color="#3b6ea5", lw=2.0, label="StopThePop temporal change")
    ax.axvline(test_peak + 1, color="#888888", lw=1.0, ls="--")
    ax.set_xlabel("Frame on the shifted sweep")
    ax.set_ylabel("Mean temporal change in the worst 1% of pixels")
    ax.set_title("%s held-out orbit, yaw bias %+.0f°" % (name, test_bias))
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "heldout_jump_curve.png"), dpi=140)
    plt.close(fig)
    print(json.dumps({k: metrics[k] for k in (
        "scene", "updated_ply", "train_l1_before", "train_l1_after", "test_l1_before", "test_l1_after",
        "test_pop_top1_before", "test_pop_top1_after", "sharpness_before", "sharpness_after", "sharpness_stop",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        chosen = {scene_name: scene_index for scene_name, scene_index in CANDIDATES}
        for scene_name in sys.argv[1:]:
            main(scene_name, chosen[scene_name])
            torch.cuda.empty_cache()
    else:
        main()

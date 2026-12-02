# Full-frame sweep. The fourth panel is the StopThePop popping detector
# (RAFT warp, then FLIP) on the original vanilla frames. Shared error with
# StopThePop is subtracted, which is the paper's two-sequence setting.

import os
import sys

ROOT = "/home/raymond112514/StopThePop"
POP = os.path.join(ROOT, "popping_detection")
CORE = os.path.join(POP, "core")
sys.path.insert(0, POP)
sys.path.insert(0, CORE)

from raft import RAFT
from utils.utils import InputPadder
from popping_utils.flip import LDRFLIPLoss
from popping_utils.occlusion_utils import detect_occlusion

for name in list(sys.modules):
    if name == "utils" or name.startswith("utils.") or name in {"raft", "corr", "extractor", "update"}:
        del sys.modules[name]
sys.path = [path for path in sys.path if path not in (CORE, POP)]
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from argparse import Namespace

import cv2
import numpy as np
import torch

from scene.gaussian_model import GaussianModel
from vanilla_match_experiment import YAW_BIAS, label, load_scene, make_sweep, render_np, to_u8
from vanilla_match_global import FPS, Stream

MATCH = os.path.join(ROOT, "pretrained", "vanilla_match")
SCENES = (
    ("train", 188),
    ("playroom", 162),
    ("kitchen", None),
    ("truck", None),
    ("bicycle", None),
)
FRAMES = 72
WIDTH = 640
STEP = 7
BORDER = 20


def colormap_magma(x):
    c0 = np.array((-0.002136485053939582, -0.000749655052795221, -0.005386127855323933))
    c1 = np.array((0.2516605407371642, 0.6775232436837668, 2.494026599312351))
    c2 = np.array((8.353717279216625, -3.577719514958484, 0.3144679030132573))
    c3 = np.array((-27.66873308576866, 14.26473078096533, -13.64921318813922))
    c4 = np.array((52.17613981234068, -27.94360607168351, 12.94416944238394))
    c5 = np.array((-50.76852536473588, 29.04658282127291, 4.23415299384598))
    c6 = np.array((18.65570506591883, -11.48977351997711, -5.601961508734096))
    x = np.clip(x, 0, 1)
    color = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + c6 * x)))))
    return (np.clip(color, 0, 1) * 255).astype(np.uint8)


def load_raft():
    args = Namespace(small=False, mixed_precision=False)
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(os.path.join(ROOT, "models", "raft-sintel.pth"), map_location="cpu"))
    model.cuda().eval()
    return model.module


def compute_flow(model, image1, image2):
    image1_gt = torch.from_numpy(image1).permute(2, 0, 1).float()
    image2_gt = torch.from_numpy(image2).permute(2, 0, 1).float()
    padder = InputPadder(image1_gt.shape)
    image1_pad, image2_pad = padder.pad(image1_gt[None].cuda(), image2_gt[None].cuda())
    _, flow_up = model(image2_pad, image1_pad, iters=32, test_mode=True)
    flow = padder.unpad(flow_up[0]).permute(1, 2, 0).cpu().numpy()
    _, flow_up = model(image1_pad, image2_pad, iters=32, test_mode=True)
    flow_bw = padder.unpad(flow_up[0]).permute(1, 2, 0).cpu().numpy()
    occ = detect_occlusion(fw_flow=np.copy(flow), bw_flow=flow_bw)
    flow = torch.from_numpy(flow).permute(2, 0, 1).float()
    flow[0] += torch.arange(flow.shape[2])
    flow[1] += torch.arange(flow.shape[1])[:, None]
    return flow, occ, image1_gt / 255.0, image2_gt / 255.0


def warp_pair(model, image1, image2):
    flow, occ, image1_f, image2_f = compute_flow(model, image1, image2)
    rgba = np.concatenate([image1_f.permute(1, 2, 0).numpy(), np.ones(image1.shape[:2] + (1,), np.float32)], axis=-1)
    warped = cv2.remap(rgba, flow.permute(1, 2, 0).numpy(), None, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    return warped, occ, image2_f


def flip_map(flip_loss, warped, image2, occ):
    test = torch.from_numpy(warped[..., :3]).permute(2, 0, 1).cuda()[None]
    reference = image2[None].cuda()
    mask = torch.from_numpy(occ.astype(np.float32)).cuda()
    return flip_loss(test=test, reference=reference, mask=mask).detach()


def render_scene(model, flip_loss, name, index, ply=None, yaw_bias=YAW_BIAS, out_path=None):
    scene = load_scene(name)
    src, dist, _, cams = make_sweep(scene, index, FRAMES, yaw_bias, width=WIDTH)
    tuned = GaussianModel(3)
    tuned.load_ply(ply or os.path.join(MATCH, name, "point_cloud.ply"))
    height = to_u8(render_np(cams[0], scene["gaussians"], scene["bg"], scene["vanilla"])).shape[0]
    border = np.zeros((height, WIDTH), np.float32)
    border[BORDER:-BORDER, BORDER:-BORDER] = 1.0
    print("%s %s dist %.3f step %d" % (name, src["name"], dist, STEP), flush=True)

    if out_path is None:
        out_path = os.path.join(MATCH, name, "pop_detect.mp4")
    writer = None
    history = []
    means = []
    l1_before = []
    l1_after = []
    with torch.no_grad():
        for i, cam in enumerate(cams):
            original = to_u8(render_np(cam, scene["gaussians"], scene["bg"], scene["vanilla"]))
            updated = to_u8(render_np(cam, tuned, scene["bg"], scene["vanilla"]))
            stop = to_u8(render_np(cam, scene["gaussians"], scene["bg"], scene["stop"]))
            history.append((original, updated, stop))
            if len(history) > STEP + 1:
                history = history[-(STEP + 1):]
            if len(history) > STEP:
                prev = history[0]
                warped_v, occ_v, image_v = warp_pair(model, prev[0], original)
                warped_s, occ_s, image_s = warp_pair(model, prev[2], stop)
                occ = border * occ_v * warped_v[..., 3] * occ_s * warped_s[..., 3]
                flip_v = flip_map(flip_loss, warped_v, image_v, occ)
                flip_s = flip_map(flip_loss, warped_s, image_s, occ)
                residual = torch.clamp(flip_v - torch.minimum(flip_v, flip_s), min=0)
                means.append(float(residual.sum() / (occ.sum() + 1e-8)))
                l1_before.append(float(np.abs(original.astype(np.float32) - stop.astype(np.float32)).mean() / 255.0))
                l1_after.append(float(np.abs(updated.astype(np.float32) - stop.astype(np.float32)).mean() / 255.0))
                panel = colormap_magma(residual.cpu().numpy()[..., None])
                row = np.concatenate([
                    label(original, "Original vanilla"),
                    label(updated, "Updated vanilla"),
                    label(stop, "StopThePop"),
                    label(panel, "Popping FLIP"),
                ], axis=1)
                if writer is None:
                    writer = Stream(out_path, row.shape[1], row.shape[0], FPS, crf=28)
                writer.write(row)
            if i % 24 == 0:
                print("frame %d/%d" % (i, len(cams)), flush=True)
    writer.close()
    print("%s mean FLIP %.5f  heldout L1 %.4f -> %.4f  %s" % (
        name, float(np.mean(means)), float(np.mean(l1_before)), float(np.mean(l1_after)), out_path), flush=True)
    del scene, tuned
    torch.cuda.empty_cache()


def main():
    model = load_raft()
    flip_loss = LDRFLIPLoss()
    chosen = {name: index for name, index in SCENES}
    names = sys.argv[1:] or [name for name, _ in SCENES]
    for name in names:
        render_scene(model, flip_loss, name, chosen[name])


if __name__ == "__main__":
    main()

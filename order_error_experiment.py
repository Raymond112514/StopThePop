# Offline diagnostic: depth-order error vs color-aware adjacent score vs the
# RGB change from sorting the same vanilla per-pixel list.
#
# For every pixel the list is the splats vanilla actually composites, in the
# shared view-z order. D and S sum over the same adjacent inversions. E is the
# RGB change from sorting that list by per-ray depth and blending again.

import json
import math
import os
import sys

ROOT = "/home/raymond112514/StopThePop"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from diff_gaussian_rasterization import ExtendedSettings, SortMode

from gaussian_renderer import render
from render_video import find_ffmpeg, load_cameras, make_camera
from scene.gaussian_model import GaussianModel
from utils.general_utils import build_rotation
from utils.graphics_utils import focal2fov
from utils.sh_utils import eval_sh

OUT = os.path.join(ROOT, "pretrained", "order_error")
SCENE = "train"
CAMERA = 188
WIDTH = 960
FRAMES = 24
YAW = 12.0
PITCH = 3.0
MAX_RECORDS = 256
SIMILAR_COLOR = 0.02
TILE = 16
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)


import ctypes
import subprocess

class Kernels:
    def __init__(self):
        so = "/tmp/order_error_kernels.so"
        cu = os.path.join(ROOT, "order_error_kernels.cu")
        if (not os.path.exists(so)) or os.path.getmtime(so) < os.path.getmtime(cu):
            subprocess.check_call([
                "/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", "--shared",
                "-Xcompiler", "-fPIC", "-arch=sm_80", "-o", so, cu,
            ])
        self.lib = ctypes.CDLL(so)
        self.lib.fill_pairs.restype = ctypes.c_int
        self.lib.fill_pairs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.score_pixels.restype = ctypes.c_int
        self.lib.score_pixels.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 20

    def _ptr(self, tensor):
        return ctypes.c_void_p(tensor.data_ptr())

    def fill_pairs(self, rects, offsets, grid_x, tiles, gids):
        err = self.lib.fill_pairs(
            self._ptr(rects), self._ptr(offsets), ctypes.c_int(rects.shape[0]), ctypes.c_int(grid_x),
            self._ptr(tiles), self._ptr(gids))
        if err:
            raise RuntimeError("fill_pairs cuda error %d" % err)

    def score_pixels(self, W, H, grid_x, *tensors):
        args = [ctypes.c_int(W), ctypes.c_int(H), ctypes.c_int(grid_x)]
        args.extend(self._ptr(tensor) for tensor in tensors)
        err = self.lib.score_pixels(*args)
        if err:
            raise RuntimeError("score_pixels cuda error %d" % err)


def load_kernel():
    return Kernels()


def axes(c2w):
    rotation = c2w[:3, :3]
    return rotation[:, 0], -rotation[:, 1], rotation[:, 2]


def rodrigues(v, axis, ang):
    k = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * np.dot(k, v) * (1 - np.cos(ang))


def look_c2w(eye, look, up):
    forward = look - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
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


def orbit(c2w, dist, n, yaw):
    right, up, forward = axes(c2w)
    look = c2w[:3, 3] + forward * dist
    poses = []
    for i in range(n):
        t = i / (n - 1)
        s = t * t * t * (t * (t * 6 - 15) + 10)
        offset = rodrigues(rodrigues(-forward * dist, up, np.deg2rad(yaw) * np.sin(2 * np.pi * s)), right, np.deg2rad(PITCH) * np.sin(2 * np.pi * s))
        poses.append(look_c2w(look + offset, look, up))
    return poses


def precompute_static(g):
    means = g.get_xyz.detach()
    opacity = g.get_opacity.detach().reshape(-1)
    scales = g.get_scaling.detach().clamp(min=1e-3)
    rotation = build_rotation(g.get_rotation.detach())
    inv_s2 = 1.0 / (scales * scales)
    inv = (rotation * inv_s2[:, None, :]) @ rotation.transpose(1, 2)
    inv6 = torch.stack([inv[:, 0, 0], inv[:, 0, 1], inv[:, 0, 2], inv[:, 1, 1], inv[:, 1, 2], inv[:, 2, 2]], dim=1).contiguous()
    cov6 = g.get_covariance(1.0).detach()
    feats = g.get_features.detach().transpose(1, 2).contiguous()
    return means, opacity, inv, inv6, cov6, feats, int(g.active_sh_degree)


def project(cam, static, H, W):
    means, opacity, inv, inv6, cov6, feats, sh_degree = static
    tanfovx = math.tan(cam.FoVx * 0.5)
    tanfovy = math.tan(cam.FoVy * 0.5)
    fx = W / (2.0 * tanfovx)
    fy = H / (2.0 * tanfovy)
    ones = torch.ones(means.shape[0], 1, device=means.device, dtype=means.dtype)
    hom = torch.cat([means, ones], dim=1)
    view = hom @ cam.world_view_transform
    p_view = view[:, :3]
    clip = hom @ cam.full_proj_transform
    ndc = clip[:, :3] / (clip[:, 3:4] + 1e-7)
    mean2d = torch.stack([
        ((ndc[:, 0] + 1.0) * W - 1.0) * 0.5,
        ((ndc[:, 1] + 1.0) * H - 1.0) * 0.5,
    ], dim=1)

    tx = p_view[:, 0]
    ty = p_view[:, 1]
    tz = p_view[:, 2]
    limx = 1.3 * tanfovx
    limy = 1.3 * tanfovy
    tx = torch.clamp(tx / tz, min=-limx, max=limx) * tz
    ty = torch.clamp(ty / tz, min=-limy, max=limy) * tz
    J = torch.zeros(means.shape[0], 3, 3, device=means.device, dtype=means.dtype)
    J[:, 0, 0] = fx / tz
    J[:, 1, 1] = fy / tz
    J[:, 0, 2] = -(fx * tx) / (tz * tz)
    J[:, 1, 2] = -(fy * ty) / (tz * tz)
    sxx, sxy, sxz, syy, syz, szz = cov6.T
    sigma = torch.stack([
        torch.stack([sxx, sxy, sxz], dim=1),
        torch.stack([sxy, syy, syz], dim=1),
        torch.stack([sxz, syz, szz], dim=1),
    ], dim=1)
    r_w2c = cam.world_view_transform[:3, :3].T
    cov_cam = torch.einsum("ij,pjk,kl->pil", r_w2c, sigma, r_w2c.T)
    cov2d = torch.einsum("pij,pjk,plk->pil", J, cov_cam, J)
    c00 = cov2d[:, 0, 0] + 0.3
    c01 = cov2d[:, 0, 1]
    c11 = cov2d[:, 1, 1] + 0.3
    det = c00 * c11 - c01 * c01
    det_inv = torch.where(det > 1e-14, 1.0 / det, torch.zeros_like(det))
    conic = torch.stack([c11 * det_inv, -c01 * det_inv, c00 * det_inv, opacity], dim=1)

    in_front = p_view[:, 2] > 0.2
    opaque = opacity >= (1.0 / 255.0)
    finite = det > 1e-14
    power_thresh = torch.log(opacity.clamp(min=1.0 / 255.0) / (1.0 / 255.0))
    extent = torch.minimum(torch.full_like(power_thresh, 3.33), torch.sqrt(torch.clamp(2.0 * power_thresh, min=0)))
    mid = 0.5 * (c00 + c11)
    lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.01))
    radius = extent * torch.sqrt(torch.clamp(lam, min=0))
    ext_x = torch.minimum(extent * torch.sqrt(torch.clamp(c00, min=0)), radius)
    ext_y = torch.minimum(extent * torch.sqrt(torch.clamp(c11, min=0)), radius)
    keep = in_front & opaque & finite & (radius > 0) & torch.isfinite(conic).all(dim=1)

    grid_x = (W + TILE - 1) // TILE
    grid_y = (H + TILE - 1) // TILE
    tx0 = torch.floor((mean2d[:, 0] - ext_x) / TILE).int().clamp(0, grid_x)
    tx1 = torch.ceil((mean2d[:, 0] + ext_x) / TILE).int().clamp(0, grid_x)
    ty0 = torch.floor((mean2d[:, 1] - ext_y) / TILE).int().clamp(0, grid_y)
    ty1 = torch.ceil((mean2d[:, 1] + ext_y) / TILE).int().clamp(0, grid_y)
    keep = keep & (tx1 > tx0) & (ty1 > ty0)
    idx = torch.nonzero(keep, as_tuple=False).reshape(-1)

    campos = cam.camera_center
    dirs = torch.nn.functional.normalize(means - campos[None, :], dim=1)
    colors = torch.clamp_min(eval_sh(sh_degree, feats, dirs) + 0.5, 0.0)
    upper = torch.einsum("pij,pj->pi", inv, means - campos[None, :])

    packed = {
        "xy": mean2d[idx].contiguous(),
        "conic": conic[idx].contiguous(),
        "rgb": colors[idx].contiguous(),
        "inv6": inv6[idx].contiguous(),
        "upper": upper[idx].contiguous(),
        "viewz": p_view[idx, 2].contiguous(),
        "rect": torch.stack([tx0[idx], ty0[idx], tx1[idx], ty1[idx]], dim=1).contiguous().int(),
        "grid_x": grid_x,
        "grid_y": grid_y,
    }
    return packed


def view_directions(cam, H, W):
    ys, xs = torch.meshgrid(
        torch.arange(H, device="cuda", dtype=torch.float32),
        torch.arange(W, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    ndc_x = xs * (2.0 / W) - 1.0
    ndc_y = ys * (2.0 / H) - 1.0
    zeros = torch.zeros_like(ndc_x)
    ones = torch.ones_like(ndc_x)
    hom = torch.stack([ndc_x, ndc_y, zeros, ones], dim=-1).reshape(-1, 4)
    world = hom @ cam.full_proj_transform_inverse
    world = world[:, :3] / world[:, 3:4]
    direction = world - cam.camera_center[None, :]
    direction = torch.nn.functional.normalize(direction, dim=1)
    return direction.reshape(H, W, 3).contiguous()


def build_lists(kernel, packed):
    rect = packed["rect"]
    n = rect.shape[0]
    counts = (rect[:, 2] - rect[:, 0]).to(torch.int64) * (rect[:, 3] - rect[:, 1]).to(torch.int64)
    total = int(counts.sum().item())
    offsets = torch.cumsum(counts, 0) - counts
    tiles = torch.empty(total, dtype=torch.int32, device="cuda")
    gids = torch.empty(total, dtype=torch.int32, device="cuda")
    kernel.fill_pairs(rect, offsets, int(packed["grid_x"]), tiles, gids)
    # Unique key: 11-bit tile, 32-bit positive view-z, 21-bit gaussian. This
    # resolution has fewer than 2048 tiles, so one argsort matches the radix order.
    n_tiles = packed["grid_x"] * packed["grid_y"]
    if n_tiles >= 2048 or n >= (1 << 21):
        raise RuntimeError("sort key does not fit this frame")
    viewz = packed["viewz"]
    depth_bits = viewz[gids.long()].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = (tiles.to(torch.int64) << 53) | (depth_bits << 21) | gids.to(torch.int64)
    order = torch.argsort(key)
    tiles_s = tiles[order]
    gids_s = gids[order]
    n_tiles = packed["grid_x"] * packed["grid_y"]
    starts = torch.zeros(n_tiles, dtype=torch.int32, device="cuda")
    ends = torch.zeros(n_tiles, dtype=torch.int32, device="cuda")
    if total > 0:
        change = torch.empty(total, dtype=torch.bool, device="cuda")
        change[0] = True
        change[1:] = tiles_s[1:] != tiles_s[:-1]
        boundary = torch.nonzero(change, as_tuple=False).reshape(-1)
        tile_ids = tiles_s[boundary].long()
        end_b = torch.empty_like(boundary)
        end_b[:-1] = boundary[1:]
        end_b[-1] = total
        starts[tile_ids] = boundary.to(torch.int32)
        ends[tile_ids] = end_b.to(torch.int32)
    return starts, ends, gids_s.contiguous(), total


def score_frame(kernel, packed, viewdirs, bg):
    H, W = viewdirs.shape[:2]
    starts, ends, point_list, total = build_lists(kernel, packed)
    D = torch.zeros(H, W, device="cuda")
    S = torch.zeros(H, W, device="cuda")
    Dsim = torch.zeros(H, W, device="cuda")
    Cv = torch.zeros(H, W, 3, device="cuda")
    Cs = torch.zeros(H, W, 3, device="cuda")
    Cfull = torch.zeros(H, W, 3, device="cuda")
    n_comp = torch.zeros(H, W, dtype=torch.int32, device="cuda")
    n_full = torch.zeros(H, W, dtype=torch.int32, device="cuda")
    flags = torch.zeros(H, W, dtype=torch.int32, device="cuda")
    depth_w = torch.zeros(H, W, device="cuda")
    kernel.score_pixels(
        W, H, int(packed["grid_x"]),
        starts, ends, point_list,
        packed["xy"], packed["conic"], packed["rgb"], packed["inv6"], packed["upper"],
        viewdirs, bg,
        D, S, Dsim, Cv, Cs, Cfull, n_comp, n_full, flags, depth_w,
    )
    torch.cuda.synchronize()
    return {
        "D": D, "S": S, "Dsim": Dsim,
        "Cv": Cv, "Cs": Cs, "Cfull": Cfull,
        "n_comp": n_comp, "n_full": n_full, "flags": flags, "depth": depth_w,
        "pairs": total,
    }


def capture_curve(score, err2, qs):
    n = score.shape[0]
    order = np.argsort(score, kind="mergesort")[::-1]
    cume = np.cumsum(err2[order], dtype=np.float64)
    total = float(cume[-1]) if n else 0.0
    out = np.zeros(qs.shape, np.float64)
    if total <= 0:
        return out
    for i, q in enumerate(qs):
        k = int(round(float(q) * n))
        if k <= 0:
            out[i] = 0.0
        else:
            out[i] = cume[min(k, n) - 1] / total
    return out


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    if denom <= 0:
        return 0.0
    return float((ra * rb).sum() / denom)


def colorize(field, vmax):
    x = np.clip(field / max(vmax, 1e-12), 0, 1)
    # A short black-red-yellow ramp, enough to read the maps.
    stops = np.array([
        [0.05, 0.05, 0.08],
        [0.55, 0.12, 0.18],
        [0.95, 0.55, 0.15],
        [0.98, 0.95, 0.75],
    ], dtype=np.float32)
    pos = x * (len(stops) - 1)
    i = np.clip(np.floor(pos).astype(np.int32), 0, len(stops) - 2)
    f = (pos - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def to_u8(img):
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def label(image, text):
    canvas = Image.new("RGB", (image.shape[1], image.shape[0] + 28), (0, 0, 0))
    canvas.paste(Image.fromarray(image), (0, 28))
    ImageDraw.Draw(canvas).text((8, 4), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(canvas)


def window_mean(score, size):
    # Summed area table, then mean of size x size windows. Returns the top-left map.
    c = np.pad(score.astype(np.float64), ((1, 0), (1, 0)), constant_values=0)
    sat = c.cumsum(0).cumsum(1)
    h, w = score.shape
    y1 = np.arange(0, h - size + 1)
    x1 = np.arange(0, w - size + 1)
    # Build with slicing of the SAT. size is small enough to loop rows in chunks.
    out = np.empty((y1.size, x1.size), np.float64)
    for i, y in enumerate(y1):
        top = sat[y, x1]
        bot = sat[y + size, x1 + size]
        right = sat[y, x1 + size]
        left = sat[y + size, x1]
        out[i] = (bot - right - left + top) / (size * size)
    return out


def project_point(point, cam, W, H):
    hom = torch.tensor([point[0], point[1], point[2], 1.0], device="cuda", dtype=torch.float32)
    clip = hom @ cam.full_proj_transform
    ndc = clip[:3] / clip[3]
    pix_x = ((float(ndc[0]) + 1.0) * W - 1.0) * 0.5
    pix_y = ((float(ndc[1]) + 1.0) * H - 1.0) * 0.5
    return pix_x, pix_y


def unproject(cam, x, y, depth, H, W):
    ndc_x = x * (2.0 / W) - 1.0
    ndc_y = y * (2.0 / H) - 1.0
    hom = torch.tensor([ndc_x, ndc_y, 0.0, 1.0], device="cuda", dtype=torch.float32)
    world = hom @ cam.full_proj_transform_inverse
    world = world[:3] / world[3]
    direction = torch.nn.functional.normalize(world - cam.camera_center, dim=0)
    return (cam.camera_center + direction * float(depth)).detach().cpu().numpy()


def main():
    os.makedirs(OUT, exist_ok=True)
    print("compiling kernel", flush=True)
    kernel = load_kernel()
    root = os.path.join(ROOT, "pretrained", SCENE)
    cameras = load_cameras(os.path.join(root, "cameras.json"))
    src = cameras[CAMERA]
    g = GaussianModel(3)
    g.load_ply(os.path.join(root, "point_cloud", "iteration_30000", "point_cloud.ply"))
    static = precompute_static(g)
    dist = subject_dist(g.get_xyz.detach().cpu().numpy(), src["c2w"])
    poses = orbit(src["c2w"], dist, FRAMES, YAW)
    H = int(round(WIDTH * src["height"] / src["width"]))
    H -= H % 2
    cams = [make_camera(c2w, src, WIDTH, H, i) for i, c2w in enumerate(poses)]
    bg = torch.zeros(3, device="cuda")
    vanilla = ExtendedSettings.from_json(os.path.join(ROOT, "configs", "vanilla.json"))
    print(f"scene {SCENE} camera {CAMERA} {src['name']} {WIDTH}x{H} frames {FRAMES} subject {dist:.3f} gaussians {g.get_xyz.shape[0]}", flush=True)

    with torch.no_grad():
        packed0 = project(cams[0], static, H, WIDTH)
        dirs0 = view_directions(cams[0], H, WIDTH)
        scored0 = score_frame(kernel, packed0, dirs0, bg)
        reference = render(cams[0], g, type("P", (), {"convert_SHs_python": False, "compute_cov3D_python": False, "debug": False})(), bg, splat_args=vanilla)["render"]
        mine = scored0["Cv"].permute(2, 0, 1)
        err = (reference - mine).abs()
        print(f"vanilla match max {float(err.max()):.6f} mean {float(err.mean()):.8f} pairs {scored0['pairs']}", flush=True)
        if float(err.mean()) > 1e-3 or float(err.max()) > 0.05:
            ref_u8 = (reference.clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy())
            mine_u8 = (mine.clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy())
            Image.fromarray(np.concatenate([ref_u8, mine_u8], axis=1)).save(os.path.join(OUT, "match_debug.png"))
            print("kept", int(packed0["xy"].shape[0]), "mean ref", float(reference.mean()), "mean mine", float(mine.mean()), flush=True)
            raise SystemExit("software blend does not match the vanilla renderer")

        full_settings = ExtendedSettings.from_json(os.path.join(ROOT, "configs", "vanilla.json"))
        full_settings.sort_settings.sort_mode = SortMode.PPX_FULL
        reference_full = render(cams[0], g, type("P", (), {"convert_SHs_python": False, "compute_cov3D_python": False, "debug": False})(), bg, splat_args=full_settings)["render"]
        full_err = (reference_full - scored0["Cfull"].permute(2, 0, 1)).abs()
        print(f"full-sort match max {float(full_err.max()):.6f} mean {float(full_err.mean()):.8f}", flush=True)

        frames = []
        qs = np.linspace(0, 1, 101)
        curves = []
        summaries = []
        for i, cam in enumerate(cams):
            packed = packed0 if i == 0 else project(cam, static, H, WIDTH)
            dirs = dirs0 if i == 0 else view_directions(cam, H, WIDTH)
            scored = scored0 if i == 0 else score_frame(kernel, packed, dirs, bg)
            flags = scored["flags"]
            valid = (flags & 1) == 0
            Cv = scored["Cv"]
            Cs = scored["Cs"]
            Cfull = scored["Cfull"]
            residual = Cv - Cs
            E = torch.linalg.norm(residual, dim=-1)
            Efull = torch.linalg.norm(Cv - Cfull, dim=-1)
            err2 = (E ** 2)
            D = scored["D"]
            S = scored["S"]
            D_np = D.cpu().numpy()
            S_np = S.cpu().numpy()
            E_np = E.cpu().numpy()
            Efull_np = Efull.cpu().numpy()
            err2_np = err2.cpu().numpy()
            valid_np = valid.cpu().numpy()
            flat_valid = valid_np.reshape(-1)
            d = D_np.reshape(-1)[flat_valid]
            s = S_np.reshape(-1)[flat_valid]
            e = E_np.reshape(-1)[flat_valid]
            e2 = err2_np.reshape(-1)[flat_valid]
            curve_d = capture_curve(d, e2, qs)
            curve_s = capture_curve(s, e2, qs)
            curve_e = capture_curve(e, e2, qs)
            curves.append(np.stack([curve_d, curve_s, curve_e], 0))
            overflow = float((~valid_np).mean())
            d_sum = float(D_np[valid_np].sum())
            summary = {
                "frame": i,
                "pairs": int(scored["pairs"]),
                "overflow_frac": overflow,
                "mean_n_comp": float(scored["n_comp"][valid].float().mean()),
                "p95_n_comp": float(torch.quantile(scored["n_comp"][valid].float(), 0.95)),
                "max_n_comp": int(scored["n_comp"][valid].max()),
                "mean_E": float(E[valid].mean()),
                "mean_Efull": float(Efull[valid].mean()),
                "sum_E2": float(e2.sum()),
                "sum_D": d_sum,
                "sum_D_similar": float(scored["Dsim"].cpu().numpy()[valid_np].sum()),
                "spearman_D_E": spearman(d, e),
                "spearman_S_E": spearman(s, e),
                "capture_10": {"D": float(curve_d[10]), "S": float(curve_s[10]), "E": float(curve_e[10])},
                "capture_20": {"D": float(curve_d[20]), "S": float(curve_s[20]), "E": float(curve_e[20])},
                "capture_50": {"D": float(curve_d[50]), "S": float(curve_s[50]), "E": float(curve_e[50])},
            }
            summaries.append(summary)
            frames.append({
                "D": D_np.astype(np.float16),
                "S": S_np.astype(np.float16),
                "E": E_np.astype(np.float16),
                "Efull": Efull_np.astype(np.float16),
                "residual": residual.cpu().numpy().astype(np.float16),
                "Cv": Cv.cpu().numpy().astype(np.float16),
                "Cs": Cs.cpu().numpy().astype(np.float16),
                "depth": scored["depth"].cpu().numpy().astype(np.float16),
                "valid": valid_np,
            })
            print(
                f"frame {i:02d} pairs {scored['pairs']/1e6:.2f}M E {summary['mean_E']:.5f} "
                f"cap10 D {summary['capture_10']['D']:.3f} S {summary['capture_10']['S']:.3f} "
                f"oracle {summary['capture_10']['E']:.3f} overflow {overflow:.4f}",
                flush=True,
            )
            del packed, dirs, scored, D, S, E, Cv, Cs, Cfull
            torch.cuda.empty_cache()

    curves = np.stack(curves, 0)
    mean_curve = curves.mean(0)
    peak = int(np.argmax([row["mean_E"] for row in summaries]))
    np.savez_compressed(
        os.path.join(OUT, "curves.npz"),
        qs=qs, curves=curves.astype(np.float32), mean_curve=mean_curve.astype(np.float32), peak=peak,
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({
            "scene": SCENE,
            "camera": CAMERA,
            "image": src["name"],
            "width": WIDTH,
            "height": H,
            "frames": FRAMES,
            "yaw_deg": YAW,
            "pitch_deg": PITCH,
            "subject_distance": dist,
            "similar_color_l2": SIMILAR_COLOR,
            "max_records": MAX_RECORDS,
            "vanilla_match_mean": float(err.mean()),
            "vanilla_match_max": float(err.max()),
            "fullsort_match_mean": float(full_err.mean()),
            "fullsort_match_max": float(full_err.max()),
            "frames": summaries,
            "mean_capture_10": {
                "D": float(mean_curve[0, 10]),
                "S": float(mean_curve[1, 10]),
                "E": float(mean_curve[2, 10]),
            },
            "mean_capture_20": {
                "D": float(mean_curve[0, 20]),
                "S": float(mean_curve[1, 20]),
                "E": float(mean_curve[2, 20]),
            },
            "mean_similar_depth_fraction": float(
                np.sum([row["sum_D_similar"] for row in summaries]) / max(np.sum([row["sum_D"] for row in summaries]), 1e-12)
            ),
            "peak_frame": peak,
        }, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(qs * 100, mean_curve[0] * 100, color="#a33b3b", lw=2.0, label="Depth-order error D")
    ax.plot(qs * 100, mean_curve[1] * 100, color="#2f7d4a", lw=2.0, label="Color-aware score S")
    ax.plot(qs * 100, mean_curve[2] * 100, color="#3b6ea5", lw=2.0, label="Actual error E (best ranking)")
    ax.plot([0, 100], [0, 100], color="#888888", lw=1.0, ls="--", label="Random pixels")
    ax.set_xlabel("Top q% of pixels")
    ax.set_ylabel("Fraction of squared rendering error (%)")
    ax.set_title("Train orbit, image 00173 — error captured by each ranking")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "error_capture.png"), dpi=140)
    plt.close(fig)

    # Disagreement crop on the peak frame: high D, low S.
    peak_frame = frames[peak]
    D = peak_frame["D"].astype(np.float32)
    S = peak_frame["S"].astype(np.float32)
    E = peak_frame["E"].astype(np.float32)
    valid = peak_frame["valid"]
    s_med = np.median(S[valid])
    d_cut = np.quantile(D[valid], 0.90)
    mask = valid & (S <= s_med) & (D >= d_cut)
    if int(mask.sum()) < 10:
        mask = valid & (D >= d_cut)
    win = 96
    means = window_mean(np.where(mask, D, 0), win)
    coverage = window_mean(mask.astype(np.float32), win)
    score_win = np.where(coverage > 0.15, means, -1)
    loc = np.unravel_index(int(np.argmax(score_win)), score_win.shape)
    y0, x0 = int(loc[0]), int(loc[1])
    sl = (slice(y0, y0 + win), slice(x0, x0 + win))
    van = peak_frame["Cv"][sl].astype(np.float32)
    sor = peak_frame["Cs"][sl].astype(np.float32)
    resid = np.linalg.norm(peak_frame["residual"][sl].astype(np.float32), axis=-1)
    panel = np.concatenate([
        label(to_u8(van), "Vanilla"),
        label(to_u8(sor), "Sorted list"),
        label(colorize(resid, np.quantile(resid, 0.99) + 1e-8), "Rendering error E"),
        label(colorize(D[sl], np.quantile(D[sl], 0.99) + 1e-8), "Depth error D"),
        label(colorize(S[sl], np.quantile(S[sl], 0.99) + 1e-8), "Color-aware S"),
    ], axis=1)
    Image.fromarray(panel).save(os.path.join(OUT, "disagreement_crop.png"))

    # High-S crop for contrast, same size, highest mean S.
    s_win = window_mean(np.where(valid, S, 0), win)
    loc_s = np.unravel_index(int(np.argmax(s_win)), s_win.shape)
    ys, xs = int(loc_s[0]), int(loc_s[1])
    sls = (slice(ys, ys + win), slice(xs, xs + win))
    panel_s = np.concatenate([
        label(to_u8(peak_frame["Cv"][sls].astype(np.float32)), "Vanilla"),
        label(to_u8(peak_frame["Cs"][sls].astype(np.float32)), "Sorted list"),
        label(colorize(peak_frame["E"][sls].astype(np.float32), np.quantile(peak_frame["E"][sls].astype(np.float32), 0.99) + 1e-8), "Rendering error E"),
        label(colorize(D[sls], np.quantile(D[sls], 0.99) + 1e-8), "Depth error D"),
        label(colorize(S[sls], np.quantile(S[sls], 0.99) + 1e-8), "Color-aware S"),
    ], axis=1)
    Image.fromarray(panel_s).save(os.path.join(OUT, "high_score_crop.png"))

    # Track one scene point: the peak-frame pixel with the largest E.
    ey, ex = np.unravel_index(int(np.argmax(np.where(valid, E, 0))), E.shape)
    depth = float(peak_frame["depth"][ey, ex])
    point = unproject(cams[peak], float(ex), float(ey), depth, H, WIDTH)
    track = []
    half = 32
    strips = []
    for i, cam in enumerate(cams):
        px, py = project_point(point, cam, WIDTH, H)
        cx = int(round(px))
        cy = int(round(py))
        x1 = min(max(cx - half, 0), WIDTH - 2 * half)
        y1 = min(max(cy - half, 0), H - 2 * half)
        box = (slice(y1, y1 + 2 * half), slice(x1, x1 + 2 * half))
        res = frames[i]["residual"][box].astype(np.float32)
        ee = frames[i]["E"][box].astype(np.float32)
        track.append({
            "frame": i,
            "pixel": [cx, cy],
            "mean_residual_rgb": res.mean(axis=(0, 1)).tolist(),
            "mean_E": float(ee.mean()),
            "mean_abs_residual": float(np.abs(res).mean()),
        })
        van_i = to_u8(frames[i]["Cv"][box].astype(np.float32))
        sor_i = to_u8(frames[i]["Cs"][box].astype(np.float32))
        strips.append(np.concatenate([van_i, sor_i], axis=0))
    sheet = np.concatenate(strips, axis=1)
    Image.fromarray(sheet).save(os.path.join(OUT, "tracked_strip.png"))
    with open(os.path.join(OUT, "track.json"), "w") as f:
        json.dump({
            "peak_frame": peak,
            "pixel": [int(ex), int(ey)],
            "depth": depth,
            "point": point.tolist(),
            "disagreement_window": [x0, y0, win],
            "high_s_window": [xs, ys, win],
            "disagreement_mean_E": float(E[sl].mean()),
            "disagreement_mean_D": float(D[sl].mean()),
            "disagreement_mean_S": float(S[sl].mean()),
            "high_s_mean_E": float(peak_frame["E"][sls].astype(np.float32).mean()),
            "high_s_mean_D": float(D[sls].mean()),
            "high_s_mean_S": float(S[sls].mean()),
            "samples": track,
        }, f, indent=2)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    tt = np.arange(FRAMES)
    res_rgb = np.array([row["mean_residual_rgb"] for row in track])
    ax.plot(tt, res_rgb[:, 0], color="#a33b3b", label="Red residual")
    ax.plot(tt, res_rgb[:, 1], color="#2f7d4a", label="Green residual")
    ax.plot(tt, res_rgb[:, 2], color="#3b6ea5", label="Blue residual")
    ax.axvline(peak, color="#888888", lw=1.0, ls="--")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mean signed RGB residual in the tracked window")
    ax.set_title("Vanilla minus per-ray-sorted, same scene point")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "residual_track.png"), dpi=140)
    plt.close(fig)

    # Full-frame maps for the peak frame.
    emax = float(np.quantile(E[valid], 0.99))
    dmax = float(np.quantile(D[valid], 0.99))
    smax = float(np.quantile(S[valid], 0.99))
    maps = np.concatenate([
        label(to_u8(peak_frame["Cv"].astype(np.float32)), "Vanilla"),
        label(to_u8(peak_frame["Cs"].astype(np.float32)), "Sorted list"),
        label(colorize(E, emax), "Rendering error E"),
        label(colorize(D, dmax), "Depth-order error D"),
        label(colorize(S, smax), "Color-aware score S"),
    ], axis=1)
    # Downscale for a readable contact image.
    image = Image.fromarray(maps)
    image = image.resize((image.width // 2, image.height // 2), Image.Resampling.BOX)
    image.save(os.path.join(OUT, "peak_maps.png"))
    print(f"wrote {OUT} peak frame {peak}", flush=True)


if __name__ == "__main__":
    main()

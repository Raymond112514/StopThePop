#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

constexpr int CHUNK = 64;
constexpr int MAXR = 256;
constexpr float ALPHA_TH = 1.0f / 255.0f;
constexpr float T_TH = 0.0001f;
constexpr float SIMILAR = 0.02f;

__global__ void fill_pairs_kernel(
    int n, int grid_x,
    const int* __restrict__ rects,
    const int64_t* __restrict__ offsets,
    int* __restrict__ tiles,
    int* __restrict__ gids)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x0 = rects[i * 4 + 0];
    int y0 = rects[i * 4 + 1];
    int x1 = rects[i * 4 + 2];
    int y1 = rects[i * 4 + 3];
    int64_t o = offsets[i];
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            tiles[o] = y * grid_x + x;
            gids[o] = i;
            ++o;
        }
    }
}

__device__ void blend_sorted(
    const float* dpth, const float* alph, const float* cr, const float* cg, const float* cb,
    const int* ord, int n, const float* bg, float* out)
{
    float T = 1.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f;
    for (int k = 0; k < n; ++k) {
        int i = ord[k];
        float a = alph[i];
        float test = T * (1.f - a);
        if (test < T_TH) break;
        float w = a * T;
        c0 += cr[i] * w;
        c1 += cg[i] * w;
        c2 += cb[i] * w;
        T = test;
    }
    out[0] = c0 + T * bg[0];
    out[1] = c1 + T * bg[1];
    out[2] = c2 + T * bg[2];
}

__global__ void __launch_bounds__(256)
score_kernel(
    int W, int H, int grid_x,
    const int* __restrict__ starts,
    const int* __restrict__ ends,
    const int* __restrict__ point_list,
    const float* __restrict__ xy,
    const float* __restrict__ conic,
    const float* __restrict__ rgb,
    const float* __restrict__ inv6,
    const float* __restrict__ upper,
    const float* __restrict__ viewdirs,
    const float* __restrict__ bg,
    float* __restrict__ D_out,
    float* __restrict__ S_out,
    float* __restrict__ Dsim_out,
    float* __restrict__ Cv_out,
    float* __restrict__ Cs_out,
    float* __restrict__ Cfull_out,
    int* __restrict__ ncomp_out,
    int* __restrict__ nfull_out,
    int* __restrict__ flags_out,
    float* __restrict__ depth_out)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    bool inside = tx < W && ty < H;
    int pix = ty * W + tx;
    int tile = blockIdx.y * grid_x + blockIdx.x;
    int begin = starts[tile];
    int end = ends[tile];

    float dpth[MAXR];
    float alph[MAXR];
    float cr[MAXR];
    float cg[MAXR];
    float cb[MAXR];

    float T = 1.f;
    float cv0 = 0.f, cv1 = 0.f, cv2 = 0.f;
    float wdepth = 0.f, wsum = 0.f;
    int n_full = 0;
    int n_comp = 0;
    bool done = false;
    bool stop = false;
    int flags = 0;

    __shared__ float s_xy[CHUNK * 2];
    __shared__ float s_con[CHUNK * 4];
    __shared__ float s_rgb[CHUNK * 3];
    __shared__ float s_inv[CHUNK * 6];
    __shared__ float s_up[CHUNK * 3];

    float dirx = 0.f, diry = 0.f, dirz = 0.f;
    if (inside) {
        dirx = viewdirs[pix * 3 + 0];
        diry = viewdirs[pix * 3 + 1];
        dirz = viewdirs[pix * 3 + 2];
    }
    float pixx = (float)tx;
    float pixy = (float)ty;

    for (int base = begin; base < end; base += CHUNK) {
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        int count = end - base;
        if (count > CHUNK) count = CHUNK;
        if (tid < count) {
            int gid = point_list[base + tid];
            s_xy[tid * 2 + 0] = xy[gid * 2 + 0];
            s_xy[tid * 2 + 1] = xy[gid * 2 + 1];
            s_con[tid * 4 + 0] = conic[gid * 4 + 0];
            s_con[tid * 4 + 1] = conic[gid * 4 + 1];
            s_con[tid * 4 + 2] = conic[gid * 4 + 2];
            s_con[tid * 4 + 3] = conic[gid * 4 + 3];
            s_rgb[tid * 3 + 0] = rgb[gid * 3 + 0];
            s_rgb[tid * 3 + 1] = rgb[gid * 3 + 1];
            s_rgb[tid * 3 + 2] = rgb[gid * 3 + 2];
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_inv[tid * 6 + k] = inv6[gid * 6 + k];
            s_up[tid * 3 + 0] = upper[gid * 3 + 0];
            s_up[tid * 3 + 1] = upper[gid * 3 + 1];
            s_up[tid * 3 + 2] = upper[gid * 3 + 2];
        }
        __syncthreads();

        if (inside && !stop) {
            for (int j = 0; j < count; ++j) {
                float dx = s_xy[j * 2 + 0] - pixx;
                float dy = s_xy[j * 2 + 1] - pixy;
                float cxx = s_con[j * 4 + 0];
                float cxy = s_con[j * 4 + 1];
                float cyy = s_con[j * 4 + 2];
                float opac = s_con[j * 4 + 3];
                float power = -0.5f * (cxx * dx * dx + cyy * dy * dy) - cxy * dx * dy;
                if (power > 0.f) continue;
                float alpha = fminf(0.99f, opac * __expf(power));
                if (alpha < ALPHA_TH) continue;
                if (n_full >= MAXR) {
                    flags |= 2;
                    if (!done) flags |= 1;
                    stop = true;
                    break;
                }
                float a00 = s_inv[j * 6 + 0];
                float a01 = s_inv[j * 6 + 1];
                float a02 = s_inv[j * 6 + 2];
                float a11 = s_inv[j * 6 + 3];
                float a12 = s_inv[j * 6 + 4];
                float a22 = s_inv[j * 6 + 5];
                float ivx = a00 * dirx + a01 * diry + a02 * dirz;
                float ivy = a01 * dirx + a11 * diry + a12 * dirz;
                float ivz = a02 * dirx + a12 * diry + a22 * dirz;
                float den = ivx * dirx + ivy * diry + ivz * dirz;
                float num = s_up[j * 3 + 0] * dirx + s_up[j * 3 + 1] * diry + s_up[j * 3 + 2] * dirz;
                float depth = num / fmaxf(0.00001f, den);

                dpth[n_full] = depth;
                alph[n_full] = alpha;
                cr[n_full] = s_rgb[j * 3 + 0];
                cg[n_full] = s_rgb[j * 3 + 1];
                cb[n_full] = s_rgb[j * 3 + 2];
                n_full += 1;

                if (!done) {
                    float test = T * (1.f - alpha);
                    if (test < T_TH) {
                        done = true;
                    } else {
                        float w = alpha * T;
                        cv0 += s_rgb[j * 3 + 0] * w;
                        cv1 += s_rgb[j * 3 + 1] * w;
                        cv2 += s_rgb[j * 3 + 2] * w;
                        wdepth += depth * w;
                        wsum += w;
                        T = test;
                        n_comp += 1;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!inside) return;

    cv0 += T * bg[0];
    cv1 += T * bg[1];
    cv2 += T * bg[2];

    float D = 0.f, S = 0.f, Dsim = 0.f;
    float Tpair = 1.f;
    for (int i = 0; i + 1 < n_comp; ++i) {
        if (dpth[i] > dpth[i + 1]) {
            float dd = dpth[i] - dpth[i + 1];
            float ex = cr[i] - cr[i + 1];
            float ey = cg[i] - cg[i + 1];
            float ez = cb[i] - cb[i + 1];
            float mag = sqrtf(ex * ex + ey * ey + ez * ez);
            D += dd;
            S += Tpair * alph[i] * alph[i + 1] * mag;
            if (mag < SIMILAR) Dsim += dd;
        }
        Tpair *= (1.f - alph[i]);
    }

    int ord[MAXR];
    float cs[3];
    float cf[3];
    for (int i = 0; i < n_comp; ++i) ord[i] = i;
    for (int i = 1; i < n_comp; ++i) {
        int key = ord[i];
        float kd = dpth[key];
        int j = i - 1;
        while (j >= 0 && dpth[ord[j]] > kd) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = key;
    }
    blend_sorted(dpth, alph, cr, cg, cb, ord, n_comp, bg, cs);

    for (int i = 0; i < n_full; ++i) ord[i] = i;
    for (int i = 1; i < n_full; ++i) {
        int key = ord[i];
        float kd = dpth[key];
        int j = i - 1;
        while (j >= 0 && dpth[ord[j]] > kd) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = key;
    }
    blend_sorted(dpth, alph, cr, cg, cb, ord, n_full, bg, cf);

    D_out[pix] = D;
    S_out[pix] = S;
    Dsim_out[pix] = Dsim;
    Cv_out[pix * 3 + 0] = cv0;
    Cv_out[pix * 3 + 1] = cv1;
    Cv_out[pix * 3 + 2] = cv2;
    Cs_out[pix * 3 + 0] = cs[0];
    Cs_out[pix * 3 + 1] = cs[1];
    Cs_out[pix * 3 + 2] = cs[2];
    Cfull_out[pix * 3 + 0] = cf[0];
    Cfull_out[pix * 3 + 1] = cf[1];
    Cfull_out[pix * 3 + 2] = cf[2];
    ncomp_out[pix] = n_comp;
    nfull_out[pix] = n_full;
    flags_out[pix] = flags;
    depth_out[pix] = wsum > 0.f ? wdepth / wsum : 0.f;
}

static int check_cuda(const char* what) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA launch %s: %s\n", what, cudaGetErrorString(err));
        return (int)err;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA sync %s: %s\n", what, cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

extern "C" int fill_pairs(const int* rects, const int64_t* offsets, int n, int grid_x, int* tiles, int* gids) {
    if (n == 0) return 0;
    fill_pairs_kernel<<<(n + 255) / 256, 256>>>(n, grid_x, rects, offsets, tiles, gids);
    return check_cuda("fill_pairs");
}

extern "C" int score_pixels(
    int W, int H, int grid_x,
    const int* starts, const int* ends, const int* point_list,
    const float* xy, const float* conic, const float* rgb, const float* inv6, const float* upper,
    const float* viewdirs, const float* bg,
    float* D, float* S, float* Dsim,
    float* Cv, float* Cs, float* Cfull,
    int* n_comp, int* n_full, int* flags, float* depth_w)
{
    dim3 block(16, 16);
    dim3 grid(grid_x, (H + 15) / 16);
    score_kernel<<<grid, block>>>(
        W, H, grid_x, starts, ends, point_list, xy, conic, rgb, inv6, upper, viewdirs, bg,
        D, S, Dsim, Cv, Cs, Cfull, n_comp, n_full, flags, depth_w);
    return check_cuda("score_pixels");
}
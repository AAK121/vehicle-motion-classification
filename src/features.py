"""Image loading and the 54 features computed from consecutive frames."""

import glob
import os

import cv2
import numpy as np

from config import EPS


def load_sorted_frames(video_dir):
    """Return sorted list of image paths in video_dir."""
    exts = ("*.png", "*.jpg", "*.jpeg")
    seen = set()
    paths = []
    for ext in exts:
        for p in glob.glob(os.path.join(video_dir, ext)):
            key = os.path.normcase(p)
            if key not in seen:
                seen.add(key)
                paths.append(p)
    paths.sort(key=lambda p: os.path.basename(p))
    return paths


def load_gray_bgr(path):
    """Return (gray float32, bgr uint8). Raises on failure."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray, img


# ─── Core feature extraction ───────────────────────────────────────────────────
def compute_features(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g):
    """
    ft_g  / fp_g  : frame_t / frame_prev   grayscale float32
    ft_b  / fp_b  : frame_t / frame_prev   BGR uint8
    fl1_g / fl2_g : frame two / three steps back, grayscale float32
    Returns a list of feature values in FEATURE_COLS order.
    """
    h, w = ft_g.shape

    # ── Group A — Frame Difference Magnitude ─────────────────────────────────
    diff = np.abs(ft_g - fp_g)                          # float32 [0, 255]

    diff_mean      = float(diff.mean())
    diff_std       = float(diff.std())
    diff_p75       = float(np.percentile(diff, 75))
    diff_p90       = float(np.percentile(diff, 90))
    diff_active_10 = float((diff > 10).mean())
    diff_active_20 = float((diff > 20).mean())
    diff_max       = float(diff.max())

    diff_lag1 = np.abs(fp_g  - fl1_g)                  # t-1  vs  t-2
    diff_lag2 = np.abs(fl1_g - fl2_g)                  # t-2  vs  t-3
    diff_mean_lag1 = float(diff_lag1.mean())
    diff_mean_lag2 = float(diff_lag2.mean())

    # ── Group B — Directional Asymmetry ──────────────────────────────────────
    left_half  = diff[:, : w // 2]
    right_half = diff[:, w // 2 :]
    top_half   = diff[: h // 2, :]
    bot_half   = diff[h // 2 :, :]

    cy1, cy2 = h // 4, 3 * h // 4          # inner 50% vertically
    cx1, cx2 = w // 4, 3 * w // 4          # inner 50% horizontally
    centre_region = diff[cy1:cy2, cx1:cx2]

    periph_mask = np.ones_like(diff, dtype=bool)
    periph_mask[cy1:cy2, cx1:cx2] = False
    periph_vals = diff[periph_mask]

    dl = float(left_half.mean())
    dr = float(right_half.mean())
    dt = float(top_half.mean())
    db = float(bot_half.mean())
    dc = float(centre_region.mean())
    dp = float(periph_vals.mean())

    lr_asymmetry = (dr - dl) / (dr + dl + EPS)
    tb_asymmetry = (db - dt) / (db + dt + EPS)
    cp_asymmetry = (dc - dp) / (dc + dp + EPS)

    # ── Group C — Edge Centre of Mass Shift ──────────────────────────────────
    canny_t = cv2.Canny(ft_g.astype(np.uint8), 50, 150)
    canny_p = cv2.Canny(fp_g.astype(np.uint8), 50, 150)

    ys_t, xs_t = np.where(canny_t > 0)
    ys_p, xs_p = np.where(canny_p > 0)

    edge_cx_t    = float(xs_t.mean()) if len(xs_t) > 0 else float(w / 2)
    edge_cy_t    = float(ys_t.mean()) if len(ys_t) > 0 else float(h / 2)
    edge_cx_p    = float(xs_p.mean()) if len(xs_p) > 0 else float(w / 2)
    edge_cy_p    = float(ys_p.mean()) if len(ys_p) > 0 else float(h / 2)

    edge_density_t     = float((canny_t > 0).mean())
    edge_density_p     = float((canny_p > 0).mean())
    edge_cx_shift      = edge_cx_t - edge_cx_p
    edge_cy_shift      = edge_cy_t - edge_cy_p
    edge_density_delta = edge_density_t - edge_density_p

    # ── Group D — Sobel Gradient Direction ───────────────────────────────────
    sob_x = cv2.Sobel(ft_g, cv2.CV_32F, 1, 0, ksize=3)
    sob_y = cv2.Sobel(ft_g, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sob_x ** 2 + sob_y ** 2)

    grad_mag_mean = float(grad_mag.mean())
    grad_mag_std  = float(grad_mag.std())
    mean_gx       = float(np.abs(sob_x).mean())
    mean_gy       = float(np.abs(sob_y).mean())
    gx_gy_ratio   = (mean_gx - mean_gy) / (mean_gx + mean_gy + EPS)

    # Sobel on diff map
    d32 = diff
    dsob_x = cv2.Sobel(d32, cv2.CV_32F, 1, 0, ksize=3)
    dsob_y = cv2.Sobel(d32, cv2.CV_32F, 0, 1, ksize=3)
    diff_grad_x        = float(np.abs(dsob_x).mean())
    diff_grad_y        = float(np.abs(dsob_y).mean())
    diff_grad_xy_ratio = (diff_grad_x - diff_grad_y) / (diff_grad_x + diff_grad_y + EPS)

    # 8-bin orientation histogram weighted by gradient magnitude
    angles     = np.arctan2(sob_y, sob_x)              # [-pi, pi]
    angles_pos = angles % (2.0 * np.pi)                # [0, 2pi)
    bin_idx    = np.clip((angles_pos * 8.0 / (2.0 * np.pi)).astype(int), 0, 7)
    total_mag  = grad_mag.ravel().sum() + EPS
    hist = np.bincount(bin_idx.ravel(), weights=grad_mag.ravel(), minlength=8) / total_mag

    # ── Group E — Laplacian Sharpness ────────────────────────────────────────
    # Laplacian needs a uint8 source when the output is CV_64F
    sharpness_t    = float(cv2.Laplacian(ft_g.astype(np.uint8), cv2.CV_64F).var())
    sharpness_prev = float(cv2.Laplacian(fp_g.astype(np.uint8), cv2.CV_64F).var())
    sharpness_delta = sharpness_t - sharpness_prev

    # ── Group F — 3×3 Grid Motion Pattern ────────────────────────────────────
    grid = []
    for gr in range(3):
        for gc in range(3):
            r1, r2 = gr * h // 3, (gr + 1) * h // 3
            c1, c2 = gc * w // 3, (gc + 1) * w // 3
            grid.append(float(diff[r1:r2, c1:c2].mean()))

    # ── Group G — Colour Channel Shift ───────────────────────────────────────
    cdiff        = np.abs(ft_b.astype(np.float32) - fp_b.astype(np.float32))
    color_B_diff = float(cdiff[:, :, 0].mean())
    color_G_diff = float(cdiff[:, :, 1].mean())
    color_R_diff = float(cdiff[:, :, 2].mean())

    return [
        # A
        diff_mean, diff_std, diff_p75, diff_p90,
        diff_active_10, diff_active_20,
        diff_mean_lag1, diff_mean_lag2, diff_max,
        # B
        dl, dr, dt, db, dc, dp,
        lr_asymmetry, tb_asymmetry, cp_asymmetry,
        # C
        edge_cx_t, edge_cx_shift, edge_cy_shift,
        edge_density_t, edge_density_delta,
        # D
        grad_mag_mean, grad_mag_std, mean_gx, mean_gy, gx_gy_ratio,
        diff_grad_x, diff_grad_y, diff_grad_xy_ratio,
        hist[0], hist[1], hist[2], hist[3],
        hist[4], hist[5], hist[6], hist[7],
        # E
        sharpness_t, sharpness_prev, sharpness_delta,
        # F
        grid[0], grid[1], grid[2],
        grid[3], grid[4], grid[5],
        grid[6], grid[7], grid[8],
        # G
        color_B_diff, color_G_diff, color_R_diff,
    ]

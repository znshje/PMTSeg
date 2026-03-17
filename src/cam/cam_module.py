#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CAM (Camera Alignment Module) - end-to-end runnable script (ALL-TEETH via JSON labels > 0)

Your vertex labels are stored in a JSON file (not .npy/.npz). This script:
  - Loads per-vertex labels from JSON
  - Filters mesh vertices with label > 0 as "tooth" points
  - Extracts 2D contour points from intraoral image using mask + Canny
  - Optimizes camera parameters (K, R, t) by soft Chamfer alignment
  - Writes debug images + best_cam.json

Inputs:
  --image            intraoral image (png/jpg)
  --mask             binary tooth mask image (png). >0 means tooth region
  --mesh             IOS mesh (.obj/.ply/.stl)
  --labels-json      JSON file containing per-vertex labels (length must equal #vertices)
                     Supported JSON shapes:
                        {"labels":[...]}
                        {"vertex_labels":[...]}
                        {"data":{"labels":[...]}}
                        or any dict where one of the keys matches:
                          labels, vertex_labels, vertexLabels, y, seg, segmentation

Filter rule:
  tooth = (label > 0)

Outputs (in --out directory):
  debug_masked_gray.png
  debug_edges.png
  debug_contour_and_cusps.png
  debug_projected_points.png
  debug_overlay.png
  best_cam.json

Dependencies:
  pip install opencv-python trimesh torch numpy
"""

from __future__ import annotations

import os
import json
import argparse
from typing import Optional, Tuple, Dict, Any, Union

import numpy as np
import cv2
import trimesh
import torch
from scipy.spatial.transform import Rotation as R_scipy

mode = "global"      # or "focal_only"


def motion_blur(image, degree=60, angle=45):
    image = np.array(image)

    # 这里生成任意角度的运动模糊kernel的矩阵， degree越大，模糊程度越高
    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    motion_blur_kernel = np.diag(np.ones(degree))
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M, (degree, degree))

    motion_blur_kernel = motion_blur_kernel / degree

    blurred = cv2.filter2D(image, -1, motion_blur_kernel)

    # convert to uint8
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    return blurred


def resize_image_to_match_mask(image_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """
    Resize image to exactly match mask size.
    Assumes image and mask are isotropically (same aspect ratio) scaled.

    image_bgr: (H_img, W_img, 3)
    mask_u8  : (H_m, W_m)

    return:
      resized image: (H_m, W_m, 3)
    """
    Hm, Wm = mask_u8.shape[:2]
    Hi, Wi = image_bgr.shape[:2]

    if (Hi, Wi) == (Hm, Wm):
        return image_bgr

    # scale factors (should be identical or very close)
    sx = Wm / Wi
    sy = Hm / Hi
    if abs(sx - sy) > 1e-3:
        print(
            f"[WARN] image/mask aspect ratio slightly differs: "
            f"sx={sx:.6f}, sy={sy:.6f}. Still resizing directly."
        )

    resized = cv2.resize(
        image_bgr,
        (Wm, Hm),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized

# -----------------------------------------------------------------------------
# SO(3) exponential map: axis-angle -> rotation matrix
# -----------------------------------------------------------------------------
def so3_exp_map(w: torch.Tensor) -> torch.Tensor:
    if w.ndim != 1 or w.numel() != 3:
        raise ValueError("w must be a 3-vector")
    theta = torch.linalg.norm(w) + 1e-12
    k = w / theta
    K = torch.tensor(
        [[0.0, -k[2], k[1]],
         [k[2], 0.0, -k[0]],
         [-k[1], k[0], 0.0]],
        dtype=w.dtype,
        device=w.device,
    )
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    R = I + torch.sin(theta) * K + (1.0 - torch.cos(theta)) * (K @ K)
    return R


# -----------------------------------------------------------------------------
# Convert K, R, t to pose [Rx, Ry, Rz, Tx, Ty, Tz, Scale]
# Format compatible with fusion_dataset / point_proj / revras:
#   Rx, Ry, Rz: Euler angles in degrees (XYZ order)
#   Tx, Ty, Tz: translation in mm
#   Scale: zoom factor for orthographic projection
# -----------------------------------------------------------------------------
def cam_params_to_pose(
    K: Union[np.ndarray, torch.Tensor],
    R: Union[np.ndarray, torch.Tensor],
    t: Union[np.ndarray, torch.Tensor],
    image_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Convert camera parameters (K, R, t) to pose [Rx, Ry, Rz, Tx, Ty, Tz, Scale].

    The output format matches point_proj and fusion_dataset:
    - Rx, Ry, Rz: Euler angles in degrees (XYZ order, used as R_x @ R_y @ R_z)
    - Tx, Ty, Tz: translation
    - Scale: zoom factor for orthographic projection
    """
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)

    # R is world-to-camera. point_proj expects (R_x @ R_y @ R_z)^T = R, so R^T = R_x @ R_y @ R_z
    # Extract Euler XYZ from R^T
    R_euler = R_scipy.from_matrix(R.T)
    rx, ry, rz = R_euler.as_euler("xyz", degrees=True)

    # Translation
    Tx, Ty, Tz = float(t[0]), float(t[1]), float(t[2])

    # Scale: heuristic from focal length. point_proj uses ortho(-w/2/z, ...), z~10-15 typical
    f = 0.5 * (K[0, 0] + K[1, 1])
    if image_hw is not None:
        H, W = image_hw
        scale = f / min(H, W) * 10.0  # ~10-15 for typical f
    else:
        scale = f / 80.0
    scale = float(np.clip(scale, 5.0, 50.0))

    return np.array([rx, ry, rz, Tx, Ty, Tz, scale], dtype=np.float32)


# -----------------------------------------------------------------------------
# Perspective projection
# -----------------------------------------------------------------------------
def project_points(
    K: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    Pw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Pc = (R @ Pw.T).T + t[None, :]  # (N,3)
    z = Pc[:, 2].clamp(min=1e-6)
    x = Pc[:, 0] / z
    y = Pc[:, 1] / z
    uv_h = torch.stack([x, y, torch.ones_like(x)], dim=1)  # (N,3)
    uv = (K @ uv_h.T).T[:, :2]  # (N,2)
    return uv, z


# -----------------------------------------------------------------------------
# 2D: extract contour points + cusp-like corners
# -----------------------------------------------------------------------------
def extract_contour_and_cusps(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    canny1: int = 50,
    canny2: int = 150,
    max_corners: int = 200,
    suppress_mirror_cut: bool = True,   # ✅ 加这一项
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.uint8) * 255)
    else:
        mask_u8 = mask.copy()
        if mask_u8.max() == 1:
            mask_u8 *= 255

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=mask_u8)

    # --- 1) 对比度增强（mask 内）+ 轻微平滑 ---
    # 让牙尖突起、亮暗变化更明显
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(masked_gray)

    # 平滑去噪，保边用 bilateral；更快可用 Gaussian
    enh = cv2.bilateralFilter(enh, d=5, sigmaColor=50, sigmaSpace=50)

    # --- 2) 自适应 Canny 阈值（比固定 50/150 更稳） ---
    vals = enh[mask_u8 > 0]
    if vals.size == 0:
        edges_img = np.zeros_like(enh, dtype=np.uint8)
    else:
        med = np.median(vals)
        # 经验：牙科图一般需要更低阈值才能抓到牙尖/沟裂
        low = int(max(0, 0.33 * med))
        high = int(min(255, 1.33 * med))
        # 保底避免 low==high 导致结果异常
        if high <= low:
            low = max(0, int(med) - 20)
            high = min(255, int(med) + 40)

        edges_img = cv2.Canny(enh, low, high)

    # --- 3) mask 边界：不依赖纹理、对“牙列不完整”更鲁棒 ---
    # 用形态学梯度或 findContours 都行，这里用梯度更简单
    kernel = np.ones((3, 3), np.uint8)
    mask_edge = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, kernel)

    # --- 4) 合并两类边缘 ---
    # edges = cv2.bitwise_or(edges_img, mask_edge)
    #
    # # --- 5) 连接断裂边缘：用 CLOSE / 轻微 DILATE，不要 OPEN ---
    # # CLOSE: dilate->erode，倾向于“连起来”，不会像 OPEN 那样消边
    # edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    #
    # # 可选：再轻微膨胀，让轮廓更连续（别太大，否则会糊）
    # edges = cv2.dilate(edges, kernel, iterations=1)
    # --- Canny + mask 边界 已经算好 ---
    # edges_img: 由 Canny 得到
    # mask_edge: mask 的边界

    edges = cv2.bitwise_or(edges_img, mask_edge)

    # 只做“连接”，不做“删除”
    kernel = np.ones((3, 3), np.uint8)

    # 连接断裂边缘（适合不完整牙列）
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 可选：轻微膨胀，让轮廓更连续（推荐）
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Optional: suppress long near-horizontal mirror-cut line
    if suppress_mirror_cut:
        H, W = edges.shape[:2]
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180.0,
            threshold=80,
            minLineLength=int(0.5 * W),
            maxLineGap=10
        )
        if lines is not None:
            rm = np.zeros_like(edges, dtype=np.uint8)
            for x1, y1, x2, y2 in lines[:, 0]:
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if dx > 0.5 * W and dy < 0.05 * H:
                    y = int(round(0.5 * (y1 + y2)))
                    cv2.rectangle(rm, (0, max(0, y - 8)), (W - 1, min(H - 1, y + 8)), 255, -1)
            edges[rm > 0] = 0

    ys, xs = np.where(edges > 0)
    contour = np.stack([xs, ys], axis=1).astype(np.float32)

    corners = cv2.goodFeaturesToTrack(
        masked_gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=3,
        mask=edges,
    )
    if corners is None:
        cusps = np.zeros((0, 2), dtype=np.float32)
    else:
        cusps = corners.reshape(-1, 2).astype(np.float32)

    return masked_gray, edges, contour, cusps


# -----------------------------------------------------------------------------
# 3D: load mesh + select tooth points by labels > 0
# -----------------------------------------------------------------------------
def load_tooth_points_from_labels_gt0(
    mesh_path: str,
    vertex_labels: np.ndarray,
    sample_n: int = 6000,
) -> Tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    mesh = trimesh.load(mesh_path, process=False)
    V = np.asarray(mesh.vertices, dtype=np.float32)

    vertex_labels = np.asarray(vertex_labels).reshape(-1)
    if len(vertex_labels) != len(V):
        raise ValueError(
            f"vertex_labels length ({len(vertex_labels)}) != mesh.vertices ({len(V)}). "
            "Ensure labels correspond to the same mesh vertex order."
        )

    keep = vertex_labels > 0
    idx_all = np.where(keep)[0]
    if idx_all.size == 0:
        uniq = np.unique(vertex_labels)
        preview = uniq[:80]
        raise ValueError(
            "No vertices matched labels > 0.\n"
            f"Available unique labels: {preview}{' ...' if uniq.size > 80 else ''}"
        )

    pts_all = V[idx_all]

    if pts_all.shape[0] > sample_n:
        sel = np.random.choice(pts_all.shape[0], size=sample_n, replace=False)
        idx = idx_all[sel]
        pts = pts_all[sel]
    else:
        idx = idx_all
        pts = pts_all

    return mesh, pts.astype(np.float32), idx.astype(np.int64)


# -----------------------------------------------------------------------------
# Differentiable-ish soft Chamfer loss
# -----------------------------------------------------------------------------
def soft_chamfer_loss(P: torch.Tensor, C: torch.Tensor, tau: float = 10.0) -> torch.Tensor:
    if P.numel() == 0 or C.numel() == 0:
        return torch.tensor(1e6, device=P.device, dtype=P.dtype)

    d2 = torch.cdist(P, C) ** 2  # (Np,Nc)

    w_pc = torch.softmax(-tau * d2, dim=1)
    term1 = (w_pc * d2).sum(dim=1).mean()

    w_cp = torch.softmax(-tau * d2, dim=0)
    term2 = (w_cp * d2).sum(dim=0).mean()

    return term1 + term2


def trimmed_one_sided_chamfer(P: torch.Tensor, C: torch.Tensor, trim: float = 0.7):
    """
    Robust loss for incomplete dentition / mirror truncation.
    Only penalizes P -> C (projection to contour), and trims far outliers.
    """
    if P.numel() == 0 or C.numel() == 0:
        return (P.sum() * 0.0) + torch.as_tensor(1e6, device=P.device, dtype=P.dtype)

    d = torch.cdist(P, C)          # (Np, Nc)
    dmin = d.min(dim=1).values     # (Np,)
    d2 = dmin * dmin

    k = max(1, int(trim * d2.numel()))
    d2_small = torch.topk(d2, k=k, largest=False).values
    return d2_small.mean()

def chamfer_cd_mm_from_projection(
    tooth_points_xyz: np.ndarray,
    contour_xy: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    image_hw: Tuple[int, int],
    sample_n: int = 12000,
) -> Dict[str, float]:
    """
    Compute symmetric Chamfer Distance between projected 3D tooth points and 2D contour points,
    converted to mm using approx scale: mm_per_px ≈ z / f (model unit = 1mm).

    Returns:
      p2c_mean_mm: mean distance from projected points to contour (mm)
      c2p_mean_mm: mean distance from contour to projected points (mm) using mean depth scale
      cd_mean_mm : 0.5*(p2c+c2p)
    """
    H, W = image_hw
    if tooth_points_xyz.shape[0] == 0 or contour_xy.shape[0] == 0:
        return {"p2c_mean_mm": float("nan"), "c2p_mean_mm": float("nan"), "cd_mean_mm": float("nan")}

    pts = tooth_points_xyz
    if pts.shape[0] > sample_n:
        sel = np.random.choice(pts.shape[0], size=sample_n, replace=False)
        pts = pts[sel]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Pw = torch.tensor(pts, dtype=torch.float32, device=device)
    Ct = torch.tensor(contour_xy.astype(np.float32), dtype=torch.float32, device=device)

    Kt = torch.tensor(K, dtype=torch.float32, device=device)
    Rt = torch.tensor(R, dtype=torch.float32, device=device)
    tt = torch.tensor(t, dtype=torch.float32, device=device)

    uv, z = project_points(Kt, Rt, tt, Pw)
    inside = (
        (uv[:, 0] >= 0) & (uv[:, 0] < W) &
        (uv[:, 1] >= 0) & (uv[:, 1] < H) &
        (z > 1e-3)
    )
    uv = uv[inside]
    z = z[inside]
    if uv.shape[0] < 10:
        return {"p2c_mean_mm": float("nan"), "c2p_mean_mm": float("nan"), "cd_mean_mm": float("nan")}

    # px distances
    d = torch.cdist(uv, Ct)  # (Np, Nc)
    dmin_p = d.min(dim=1).values  # (Np,) px
    dmin_c = d.min(dim=0).values  # (Nc,) px

    # px -> mm scale
    f = 0.5 * (Kt[0, 0] + Kt[1, 1])  # pixels
    mm_per_px_p = z / f
    p2c = float((dmin_p * mm_per_px_p).mean().detach().cpu().item())

    z_mean = z.mean()
    mm_per_px_c = z_mean / f
    c2p = float((dmin_c * mm_per_px_c).mean().detach().cpu().item())

    cd = 0.5 * (p2c + c2p)
    return {"p2c_mean_mm": p2c, "c2p_mean_mm": c2p, "cd_mean_mm": cd}

# -----------------------------------------------------------------------------
# CAM optimization: optimize K, R, t
# -----------------------------------------------------------------------------
def optimize_cam(
    image_bgr: np.ndarray,
    contour_xy: np.ndarray,
    tooth_points_xyz: np.ndarray,
    out_dir: str,
    iters: int = 300,
    lr: float = 5e-2,
    init_f: Optional[float] = None,
    init_tz: Optional[float] = None,
    mask_u8: np.ndarray = None
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    H, W = image_bgr.shape[:2]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Pw = torch.tensor(tooth_points_xyz, dtype=torch.float32, device=device)
    C = torch.tensor(contour_xy, dtype=torch.float32, device=device)

    if init_f is None:
        init_f = 0.9 * max(H, W)

    if init_tz is None:
        bbox = np.ptp(tooth_points_xyz, axis=0)
        scale = float(np.max(bbox)) if bbox.size else 1.0
        init_tz = 500.0 if scale > 10.0 else 4.0

    # --- intrinsics: learn fx/fy, fix cx/cy at image center ---
    fx = torch.tensor(float(init_f), device=device, requires_grad=True)
    fy = torch.tensor(float(init_f), device=device, requires_grad=True)
    cx = torch.tensor(float(W) / 2.0, device=device, requires_grad=True)  # ✅ fix
    cy = torch.tensor(float(H) / 2.0, device=device, requires_grad=True)  # ✅ fix

    # --- pose ---
    w = torch.zeros(3, device=device, requires_grad=True)
    t = torch.tensor([0.0, 0.0, float(init_tz)], device=device, requires_grad=True)

    def build_K() -> torch.Tensor:
        _fx = fx.clamp(50.0, 5000.0)
        _fy = fy.clamp(50.0, 5000.0)
        z0 = torch.tensor(0.0, device=device)
        z1 = torch.tensor(1.0, device=device)
        return torch.stack([
            torch.stack([_fx, z0, cx]),
            torch.stack([z0, _fy, cy]),
            torch.stack([z0, z0, z1]),
        ])
    # ------------------ adaptive multi-mode schedule ------------------
    max_iters = int(iters)
    window = 150
    rel_eps = 0.01
    abs_eps = 5.0

    # 你要的“不是只有 3 个阶段”：用 mode list 循环跑，直到都 plateau
    # global_refine 可以出现多次（通过切换触发），所以我们用 while+index
    modes = ["global", "focal_only", "global_refine", "focal_only"]
    mode_i = 0
    mode = modes[mode_i]

    def set_mode(mode_name: str):
        # 每个 mode 的可训练参数集合
        if mode_name in ("global", "global_refine"):
            w.requires_grad_(True)
            t.requires_grad_(True)
            fx.requires_grad_(True)
            fy.requires_grad_(True)
            _lr = lr if mode_name == "global" else lr * 0.3
            return torch.optim.Adam([fx, fy, w, t], lr=_lr)
        elif mode_name == "focal_only":
            w.requires_grad_(False)
            t.requires_grad_(False)
            fx.requires_grad_(True)
            fy.requires_grad_(True)
            return torch.optim.Adam([fx, fy], lr=lr * 0.5)
        else:
            raise ValueError(mode_name)

    def forward_loss(trim: float = 0.7):
        K = build_K()
        R = so3_exp_map(w)
        uv, z = project_points(K, R, t, Pw)

        inside = (
            (uv[:, 0] >= 0) & (uv[:, 0] < W) &
            (uv[:, 1] >= 0) & (uv[:, 1] < H) &
            (z > 1e-3)
        )
        uv_in = uv[inside]

        ui = uv_in[:, 0].round().long().clamp(0, W-1)
        vi = uv_in[:, 1].round().long().clamp(0, H-1)
        mask_t = torch.tensor((mask_u8 > 0).astype(np.uint8), device=device)
        keep = mask_t[vi, ui] > 0
        uv_keep = uv_in[keep]

        # fallback：万一全被过滤掉，别断图
        if uv_keep.shape[0] < 50:
            uv_keep = uv_in

        if uv_in.shape[0] < 50:
            # 保持可导（不要 return 常量）
            loss = (t[2] - float(init_tz)).abs() + (uv_in.sum() * 0.0) + 1.0
        else:
            if mode == 'global' or mode == "global_refine":
                loss = soft_chamfer_loss(uv_in, C, tau=30.0)
            else:
                # 1) 强：投影点贴轮廓（允许缺牙/截断，用trim抛异常点）
                loss_pc = trimmed_one_sided_chamfer(uv_keep, C, trim=trim)   # P -> C

                # 2) 弱：轮廓被解释（但权重小，避免截断边界/噪声把你拉歪）
                loss_cp = trimmed_one_sided_chamfer(C, uv_keep, trim=0.9)    # C -> P（尽量不trim太多）

                loss = 1.0 * loss_pc + 0.5 * loss_cp

        return loss, uv_in, K, R

    optim = set_mode(mode)

    best = {"loss": float("inf"), "K": None, "R": None, "t": None}
    history = []

    for it in range(max_iters):
        optim.zero_grad(set_to_none=True)

        loss, uv_in, K, R = forward_loss(trim=0.7)

        # focal 正则只在 focal_only / global_refine 里开一点点（防止焦距乱跑）
        if mode in ("focal_only", "global_refine"):
            f0 = float(init_f)
            f_prior = ((fx - f0) / f0).pow(2) + ((fy - f0) / f0).pow(2)
            coef = 0.01 if mode == "focal_only" else 0.005
            loss = loss + coef * f_prior

        loss.backward()
        optim.step()

        l = float(loss.detach().cpu().item())
        history.append(l)

        if l < best["loss"]:
            best["loss"] = l
            best["K"] = K.detach().cpu().numpy()
            best["R"] = R.detach().cpu().numpy()
            best["t"] = t.detach().cpu().numpy()

        # ---- 自适应早停：window 内不再明显下降 -> 切换 mode / 结束 ----
        if len(history) >= window:
            prev = history[-window]
            curr = history[-1]
            rel_improve = (prev - curr) / max(1.0, abs(prev))
            abs_improve = abs(prev - curr)
            lr = lr * 0.5

            # if (rel_improve < rel_eps) and (abs_improve < abs_eps):
            print(f"[auto-stop] mode={mode} it={it+1} loss={l:.2f} (Δrel={rel_improve:.4f}, Δabs={abs_improve:.2f})")
            mode_i += 1
            if mode_i >= len(modes):
                break
            mode = modes[mode_i]
            optim = set_mode(mode)
            history.clear()
            continue

        if (it + 1) % 50 == 0:
            print(f"[iter {it+1:4d}/{max_iters}] mode={mode} loss={l:.3f} visible={int(uv_in.shape[0])}")

    # ------------------ debug projected points (ONCE, after loop) ------------------
    Kb = torch.tensor(best["K"], dtype=torch.float32, device=device)
    Rb = torch.tensor(best["R"], dtype=torch.float32, device=device)
    tb = torch.tensor(best["t"], dtype=torch.float32, device=device)
    uv_best, _ = project_points(Kb, Rb, tb, Pw)
    uv_best = uv_best.detach().cpu().numpy()

    proj = image_bgr.copy()
    step = max(1, len(uv_best) // 4000)
    for (u, v) in uv_best[::step]:
        ui, vi = int(round(float(u))), int(round(float(v)))
        if 0 <= ui < W and 0 <= vi < H:
            cv2.circle(proj, (ui, vi), 1, (0, 255, 255), -1)
    cv2.imwrite(os.path.join(out_dir, "debug_projected_points.png"), proj)

    return best


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------
def load_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def load_mask_u8(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return (m > 0).astype(np.uint8) * 255


def _find_labels_in_json(obj: Any) -> Optional[np.ndarray]:
    """
    Recursively search for a labels array in a JSON object.
    """
    if isinstance(obj, list):
        # assume this is the labels list itself
        try:
            return np.asarray(obj, dtype=np.int32)
        except Exception:
            return None

    if isinstance(obj, dict):
        # direct keys first
        for k in ["labels", "vertex_labels", "vertexLabels", "y", "seg", "segmentation"]:
            if k in obj:
                return _find_labels_in_json(obj[k])
        # otherwise search nested
        for v in obj.values():
            arr = _find_labels_in_json(v)
            if arr is not None:
                return arr
    return None


def read_vertex_labels_from_json(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    arr = _find_labels_in_json(obj)
    if arr is None:
        raise ValueError(
            "Could not find labels array in JSON. Expected keys like "
            "'labels' or 'vertex_labels' (possibly nested)."
        )
    return arr


# -----------------------------------------------------------------------------
# End-to-end runner
# -----------------------------------------------------------------------------
def run_cam_all_teeth(
    image_bgr: np.ndarray,
    mask_u8: np.ndarray,
    mesh_path: str,
    vertex_labels: np.ndarray,
    out_dir: str,
    sample_n: int = 6000,
    iters: int = 300,
    lr: float = 5e-2,
    init_f: Optional[float] = None,
    init_tz: Optional[float] = None,
    out_pose_dir: Optional[str] = None,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)

    masked_gray, edges, contour, cusps = extract_contour_and_cusps(
        image_bgr, mask_u8, suppress_mirror_cut=True
    )
    # ys, xs = np.where(mask_u8 > 0)
    # x0, x1 = xs.min(), xs.max()
    # y0, y1 = ys.min(), ys.max()
    # mask_w = max(1.0, float(x1 - x0))
    # mask_h = max(1.0, float(y1 - y0))

    # Debug 2D
    cv2.imwrite(os.path.join(out_dir, "debug_masked_gray.png"), masked_gray)
    cv2.imwrite(os.path.join(out_dir, "debug_edges.png"), edges)

    contour_vis = cv2.cvtColor(masked_gray, cv2.COLOR_GRAY2BGR)
    step_c = max(1, len(contour) // 4000) if len(contour) else 1
    for (u, v) in contour[::step_c]:
        cv2.circle(contour_vis, (int(u), int(v)), 1, (0, 255, 0), -1)
    for (u, v) in cusps:
        cv2.circle(contour_vis, (int(u), int(v)), 3, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(out_dir, "debug_contour_and_cusps.png"), contour_vis)

    # 3D tooth points from labels>0
    _, tooth_pts, _ = load_tooth_points_from_labels_gt0(
        mesh_path=mesh_path,
        vertex_labels=vertex_labels,
        sample_n=sample_n,
    )

    # Optimize
    best = optimize_cam(
        image_bgr=image_bgr,
        contour_xy=contour,
        tooth_points_xyz=tooth_pts,
        out_dir=out_dir,
        iters=iters,
        lr=lr,
        init_f=init_f,
        init_tz=init_tz,
        mask_u8=mask_u8
    )

    # Overlay (blue points)
    H, W = image_bgr.shape[:2]
    overlay = image_bgr.copy()
    K = best["K"]
    R = best["R"]
    t = best["t"]

    Pc = (R @ tooth_pts.T).T + t[None, :]
    z = Pc[:, 2:3] + 1e-6
    xy = Pc[:, :2] / z
    uv_h = np.concatenate([xy, np.ones((xy.shape[0], 1), dtype=np.float32)], axis=1)
    uv = (K @ uv_h.T).T[:, :2]

    step_p = max(1, len(uv) // 4000)
    for (u, v) in uv[::step_p]:
        ui, vi = int(round(float(u))), int(round(float(v)))
        if 0 <= ui < W and 0 <= vi < H:
            cv2.circle(overlay, (ui, vi), 1, (255, 0, 0), -1)
    cv2.imwrite(os.path.join(out_dir, "debug_overlay.png"), overlay)

    mask_vis = image_bgr.copy()
    mask_vis[mask_u8 > 0] = (0.5 * mask_vis[mask_u8 > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "debug_mask_overlay.png"), mask_vis)

    # Convert to pose [Rx, Ry, Rz, Tx, Ty, Tz, Scale] for fusion_dataset / data_collect
    pose = cam_params_to_pose(best["K"], best["R"], best["t"], image_hw=(H, W))
    best["pose"] = pose.tolist()

    # Save params (including pose)
    with open(os.path.join(out_dir, "best_cam.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "loss": float(best["loss"]),
                "K": best["K"].tolist(),
                "R": best["R"].tolist(),
                "t": best["t"].tolist(),
                "pose": best["pose"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    # ---- CD(mm) metric ----
    # 用全量 tooth 点（labels>0），别用采样后的 tooth_pts（否则指标不稳定）
    mesh = trimesh.load(mesh_path, process=False)
    V = np.asarray(mesh.vertices, dtype=np.float32)
    tooth_all = V[(np.asarray(vertex_labels).reshape(-1) > 0)]
    if tooth_all.shape[0] == 0:
        metrics = {"p2c_mean_mm": float("nan"), "c2p_mean_mm": float("nan"), "cd_mean_mm": float("nan")}
    else:
        metrics = chamfer_cd_mm_from_projection(
            tooth_points_xyz=tooth_all,
            contour_xy=contour,              # 2D contour points in pixels
            K=best["K"],
            R=best["R"],
            t=best["t"],
            image_hw=(H, W),
            sample_n=12000,
        )

    with open(os.path.join(out_dir, "registration_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Write pose to image dir for data_collect to read (enables full pipeline)
    if out_pose_dir is not None:
        case_name = os.path.splitext(os.path.basename(mesh_path))[0]
        os.makedirs(out_pose_dir, exist_ok=True)
        pose_path = os.path.join(out_pose_dir, f"{case_name}_pose.txt")
        np.savetxt(pose_path, pose.reshape(1, -1), fmt="%.10f")
        print(f"Saved pose [Rx,Ry,Rz,Tx,Ty,Tz,Scale] to {pose_path}")

    print(f"CD mean (mm): {metrics['cd_mean_mm']}")

    return best


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("CAM alignment module (ALL teeth via labels>0 from JSON)")
    p.add_argument("--image", required=True, help="Path to intraoral image (png/jpg)")
    p.add_argument("--mask", required=True, help="Path to tooth mask (png). >0 means tooth.")
    p.add_argument("--mesh", required=True, help="Path to IOS mesh (obj/ply/stl)")
    p.add_argument("--labels-json", required=True, help="Path to JSON file containing per-vertex labels")
    p.add_argument("--out", required=True, help="Output directory for debug images + params")
    p.add_argument(
        "--out-pose-dir",
        type=str,
        default=None,
        help="If set, write pose [Rx,Ry,Rz,Tx,Ty,Tz,Scale] to {dir}/{case}_pose.txt for data_collect",
    )

    p.add_argument("--sample-n", type=int, default=6000, help="Max 3D points to sample")
    p.add_argument("--iters", type=int, default=400, help="Optimization iterations")
    p.add_argument("--lr", type=float, default=5, help="Adam learning rate")

    p.add_argument("--init-f", type=float, default=None, help="Initial focal length (pixels). Default: 0.9*max(H,W)")
    p.add_argument("--init-tz", type=float, default=None, help="Initial camera tz. Default: heuristic based on mesh scale")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    image_bgr = load_image_bgr(args.image)
    mask_u8 = load_mask_u8(args.mask)
    image_bgr = motion_blur(image_bgr)
    image_bgr = resize_image_to_match_mask(image_bgr, mask_u8)
    vertex_labels = read_vertex_labels_from_json(args.labels_json)

    import time
    start_time = time.time()

    best = run_cam_all_teeth(
        image_bgr=image_bgr,
        mask_u8=mask_u8,
        mesh_path=args.mesh,
        vertex_labels=vertex_labels,
        out_dir=args.out,
        sample_n=args.sample_n,
        iters=args.iters,
        lr=args.lr,
        init_f=args.init_f,
        init_tz=args.init_tz,
        out_pose_dir=args.out_pose_dir,
    )

    print(time.time() - start_time)

    print("Done.")
    print(f"Best loss: {best['loss']:.6f}")
    print(f"Saved params: {os.path.join(args.out, 'best_cam.json')}")
    print(f"Debug images: {args.out}")


if __name__ == "__main__":
    main()

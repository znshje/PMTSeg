# -*-coding:utf-8 -*-
"""
# File       : point_proj.py
# Time       : 2025/7/9 15:04
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import os.path

import torch
from torch.utils.data import DataLoader


def ortho(left, right, bottom, top, near, far):
    # return torch.tensor([
    #     [2.0 / (right - left), 0, 0, -(right + left) / (right - left)],
    #     [0, 2.0 / (top - bottom), 0, -(top + bottom) / (top - bottom)],
    #     [0, 0, -2.0 / (far - near), -(far + near) / (far - near)],
    #     [0, 0, 0, 1]
    # ])
    m = torch.eye(4, dtype=left.dtype, device=left.device).unsqueeze(0).repeat(left.shape[0], 1, 1)
    m[:, 0, 0] = 2.0 / (right - left)
    m[:, 1, 1] = 2.0 / (top - bottom)
    m[:, 2, 2] = -2.0 / (far - near)
    m[:, 0, 3] = -(right + left) / (right - left)
    m[:, 1, 3] = -(top + bottom) / (top - bottom)
    m[:, 2, 3] = -(far + near) / (far - near)
    return m


def rotation_matrix_x(angle):
    # c, s = np.cos(angle), np.sin(angle)
    # return np.array([
    #     [1, 0, 0, 0],
    #     [0, c, -s, 0],
    #     [0, s,  c, 0],
    #     [0, 0, 0, 1]
    # ], dtype=np.float32)
    c, s = torch.cos(angle), torch.sin(angle)
    m = torch.eye(4, dtype=angle.dtype, device=angle.device).unsqueeze(0).repeat(angle.shape[0], 1, 1)
    m[:, 1, 1] = c
    m[:, 1, 2] = -s
    m[:, 2, 1] = s
    m[:, 2, 2] = c
    return m

def rotation_matrix_y(angle):
    # c, s = np.cos(angle), np.sin(angle)
    # return np.array([
    #     [ c, 0, s, 0],
    #     [ 0, 1, 0, 0],
    #     [-s, 0, c, 0],
    #     [ 0, 0, 0, 1]
    # ], dtype=np.float32)
    c, s = torch.cos(angle), torch.sin(angle)
    m = torch.eye(4, dtype=angle.dtype, device=angle.device).unsqueeze(0).repeat(angle.shape[0], 1, 1)
    m[:, 0, 0] = c
    m[:, 2, 0] = -s
    m[:, 0, 2] = s
    m[:, 2, 2] = c
    return m

def rotation_matrix_z(angle):
    # c, s = np.cos(angle), np.sin(angle)
    # return np.array([
    #     [c, -s, 0, 0],
    #     [s,  c, 0, 0],
    #     [0,  0, 1, 0],
    #     [0,  0, 0, 1]
    # ], dtype=np.float32)
    c, s = torch.cos(angle), torch.sin(angle)
    m = torch.eye(4, dtype=angle.dtype, device=angle.device).unsqueeze(0).repeat(angle.shape[0], 1, 1)
    m[:, 0, 0] = c
    m[:, 0, 1] = -s
    m[:, 1, 0] = s
    m[:, 1, 1] = c
    return m


def project_points(points, img_feats, id_map, cam_pose, m, c, w=1280, h=800, mask=None, fill=None, propagate_features=True, render_mask=None):
    """
    Project points to 2D image surface

    :param mask: [B, L, N]
    :param m: [B,]
    :param c: [B, 3]
    :param points: [B, C, N]
    :param img_feats: [B, L, Ci, H, W]
    :param cam_pose: [B, L, 7] camera pose
    :param w: render width
    :param h: render height
    :return: projected points [B, L, N, C], if propagate_features is False,
            else (out, projected, id_mask),
            out \in [B, L, Ci, N], projected \in [B, L, N, 3], id_mask \in [B, L, N]
            The id_mask is used to determine whether a point is dropped during projection
    """
    if len(points.shape) == 3:
        points = points.unsqueeze(1)
    B, Lp, C, N = points.shape
    _, L, Ci, _, _ = img_feats.shape
    points_z = torch.ones((B, Lp, 1, N), device=points.device, dtype=points.dtype)
    points_xyz = torch.cat([
        points[:, :, :3, :] * m[:, None, None, None] + c[:, None, :, None], points_z
    ], dim=-2)

    cam_pose = cam_pose.view(B * L, -1)
    r = cam_pose[:, :3]
    t = cam_pose[:, 3:6]
    z = cam_pose[:, 6]
    cw, ch = img_feats.shape[-1], img_feats.shape[-2]

    rot_mat = torch.eye(4).to(dtype=points.dtype, device=points.device).unsqueeze(0).repeat(B * L, 1, 1)
    rot_mat = torch.bmm(rot_mat, rotation_matrix_x(torch.deg2rad(r[:, 0])))
    rot_mat = torch.bmm(rot_mat, rotation_matrix_y(torch.deg2rad(r[:, 1])))
    rot_mat = torch.bmm(rot_mat, rotation_matrix_z(torch.deg2rad(r[:, 2])))
    rot_mat = rot_mat.transpose(2, 1)
    # rot_mat = rot_mat @ rotation_matrix_x(torch.deg2rad(r[:, 0]))
    # rot_mat = rot_mat @ rotation_matrix_y(torch.deg2rad(r[:, 1]))
    # rot_mat = rot_mat @ rotation_matrix_z(torch.deg2rad(r[:, 2]))
    # rot_mat = rot_mat.T

    t_mat = torch.eye(4).to(dtype=points.dtype, device=points.device).unsqueeze(0).repeat(B * L, 1, 1)
    t_mat[:, :3, 3] = -t
    t_mat = torch.bmm(rot_mat, t_mat)
    proj = ortho(-w / 2 / z, w / 2 / z, -h / 2 / z, h / 2 / z, 0.0001, 10000)

    if Lp == 1:
        projected = torch.bmm(proj, t_mat).bmm(points_xyz.repeat(1, L, 1, 1).view(B * L, -1, N))
    else:
        projected = torch.bmm(proj, t_mat).bmm(points_xyz.view(B * L, -1, N))
    projected = projected[:, :3, :].permute(0, 2, 1).view(B, L, N, -1).contiguous()

    if not propagate_features:
        return projected

    out = []
    if fill is not None:
        out = torch.ones((B, L, Ci, N), dtype=points.dtype, device=points.device, requires_grad=True) * fill

    clip_mask = (projected[:, :, :, 0] >= -1) * (projected[:, :, :, 0] <= 1) * (projected[:, :, :, 1] >= -1) * (projected[:, :, :, 1] <= 1)
    id_mask = torch.clone(clip_mask)
    for bi in range(B):
        out_b = []
        for li in range(L):
            if render_mask is not None:
                id_mask[bi, li] = render_mask[bi, li]
            elif id_map is not None:
                mask = torch.unique(id_map[bi, li])
                mask = mask[mask > -1]

                id_mask[bi, li] = False
                id_mask[bi, li, mask] = True
                id_mask[bi, li] *= clip_mask[bi, li]

            # mask = mask[clip_mask[bi, li, mask]]
            masked = projected[bi, li, id_mask[bi, li], :]
            masked_x = (masked[:, 0] + 1) * cw / 2
            masked_x = torch.round(masked_x).long().clip(0, cw - 1)
            masked_y = (masked[:, 1] + 1) * ch / 2
            masked_y = torch.round(masked_y).long().clip(0, ch - 1)
            masked_y = ch - masked_y - 1

            feats = img_feats[bi, li, :, masked_y, masked_x]

            if fill is None:
                out_b.append(feats)
            else:
                out[bi, li, :, torch.argwhere(id_mask[bi, li]).squeeze(-1)] = feats
        if fill is None:
            out.append(out_b)

    return out, projected, id_mask


if __name__ == '__main__':
    import numpy as np

    from data.fusion_dataset import FusionDataset
    OUT = '/tmp/teeth3ds/'

    ds = FusionDataset('/run/media/zsj/DATA/Data/Teeth3DS/work3_front_h5/', 16, mode='test', use_curvature=True)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, drop_last=False)

    batch_data = iter(dl).__next__()
    points, labels, img, img_mask, id_map, pose = batch_data['points'], batch_data['labels'], batch_data['img'], batch_data['img_mask'], batch_data['id_map'], batch_data['pose']
    c, m = batch_data['c'], batch_data['m']
    cent_dist_3d = batch_data['cent_dist_3d']

    img *= 255
    print(batch_data['name'])

    points = points.float().permute(0, 2, 1).contiguous()
    img = img.permute(0, 1, 4, 2, 3).float()[:, :, :3, :, :]
    f, p, m = project_points(points, img, id_map, pose, m, c, fill=0, propagate_features=True)
    p = torch.cat([p, f.permute(0, 1, 3, 2)], dim=-1)
    # f = torch.cat([points, f], dim=2)
    for bi in range(f.shape[0]):
        for li in range(f.shape[1]):
            np.savetxt(os.path.join(OUT, f'{bi}_{li}.txt'), p[bi, li].data.cpu().numpy())

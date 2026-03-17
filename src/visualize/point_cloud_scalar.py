# -*-coding:utf-8 -*-
"""
# File       : point_cloud_scalar.py
# Time       : 2025/6/16 09:01
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import numpy as np
import trimesh


def visualize_points_scalar(points, scalar):
    start_color = np.array([71, 71, 255, 255])
    end_color = np.array([255, 71, 71, 255])

    # normalize
    smax = np.max(scalar)
    smin = np.min(scalar)
    v = (scalar - smin) / (smax - smin + 1e-5)

    colors = (end_color - start_color)[None, :] * v[:, None] + start_color[None, :]
    return trimesh.PointCloud(points[:, :3], colors=colors.astype(np.uint8))

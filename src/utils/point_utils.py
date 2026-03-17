# -*-coding:utf-8 -*-
"""
# File       : point_utils.py
# Time       : 2025/7/8 10:52
# Author     : Zsj
# version    : 1.0
# Description:
"""
import numpy as np
from sklearn.neighbors import KDTree


def model_curvature(verts):
    tree = KDTree(verts[:, 0:3])
    neighbours = tree.query(verts[:, 0:3], 20, return_distance=False)
    norms = verts[neighbours][:, :, 3:]
    norms /= (np.sqrt(np.sum(norms ** 2, axis=-1, keepdims=True)) + 1e-6)
    mean_norm = np.mean(norms, axis=1, keepdims=True)
    curv = np.einsum('ijk,ikn->ijn', norms, mean_norm.transpose([0, 2, 1])).squeeze()
    curv = np.mean(np.arccos(np.clip(curv, -1, 1)), axis=-1)
    return curv


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc, centroid, m

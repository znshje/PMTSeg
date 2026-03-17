# -*-coding:utf-8 -*-
"""
# File       : prediction_visualizer.py
# Time       : 2025/1/9 23:32
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import numpy as np
import torch
import trimesh
from sklearn.manifold import TSNE

from src.utils.fdi_utils import continuous_to_fdi
from .anatomy_colors import AnatomyColors
from PIL import Image

anatomy_colors = AnatomyColors()


def generate_color_points_mesh(points, labels, fdi_labels=False):
    if not fdi_labels:
        labels = continuous_to_fdi(labels)
    colors = np.zeros((points.shape[0], 3))
    for i in np.unique(labels):
        mask = labels == i
        colors[mask] = anatomy_colors.get_tooth_district_color(i, norm=True)

    mesh = trimesh.Trimesh(vertices=points[:, :3], vertex_normals=points[:, 3:6] if points.shape[1] >= 6 else None)
    mesh.visual.vertex_colors = colors
    return mesh


def generate_color_mesh(mesh, labels, fdi_labels=False):
    if not fdi_labels:
        labels = continuous_to_fdi(labels)
    colors = np.zeros((mesh.vertices.shape[0], 3))
    for i in np.unique(labels):
        mask = labels == i
        colors[mask] = anatomy_colors.get_tooth_district_color(i, norm=True)

    mesh.visual.vertex_colors = colors
    return mesh


def generate_color_image(img, labels, fdi_labels=False):
    if not fdi_labels:
        labels = continuous_to_fdi(labels)
    colors = np.zeros((img.shape[0], img.shape[1], 3))
    for i in np.unique(labels):
        mask = labels == i
        colors[mask, :] = anatomy_colors.get_tooth_district_color(i)
    img_alpha = np.ones((img.shape[0], img.shape[1], 1), dtype=np.float32) * 0.5
    img_alpha[labels == 0] = 1
    out = img * img_alpha + colors * (1 - img_alpha)
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def generate_centroid_mask(mesh, mask_logits, cols=None):
    v = np.asarray(mesh.vertices)
    color_0 = anatomy_colors.get_tooth_district_color(0, norm=True)[None, :].repeat(len(v), 0)
    color_1 = np.array([[1, 0, 0]], dtype=np.float32).repeat(len(v), 0)
    scene = trimesh.Scene()
    d = np.max(v, 0) - np.min(v, 0)
    dx = np.array([[d[0], 0, 0]])
    dy = np.array([[0, -d[1], 0]])
    if cols is None:
        cols = mask_logits.shape[0]
    for i in range(mask_logits.shape[0]):
        row = i // cols
        col = i % cols
        centroid_mask = color_1 * mask_logits[i][:, None] + color_0 * (1 - mask_logits[i])[:, None]
        mesh_i = trimesh.Trimesh(mesh.vertices + col * dx + row * dy, mesh.faces, vertex_colors=centroid_mask)
        fdi = continuous_to_fdi(np.array([i]))[0]
        scene.add_geometry(mesh_i, geom_name=f'cent_{fdi}')
    return scene


def log_embedding_to_tensorboard(embedding, label, writer, tag="Embedding2D", step=0, max_points=1000):
    # embedding: [B, N, D], label: [B, N]
    B, N, D = embedding.shape
    embedding_np = embedding.detach().cpu().view(-1, D).numpy()
    label_np = label.detach().cpu().view(-1).numpy()

    if embedding_np.shape[0] > max_points:
        idx = np.random.choice(embedding_np.shape[0], max_points, replace=False)
        embedding_np = embedding_np[idx]
        label_np = label_np[idx]

    tsne = TSNE(n_components=2, perplexity=30, init='pca', random_state=42)
    embedding_2d = tsne.fit_transform(embedding_np)

    writer.add_embedding(
        torch.tensor(embedding_2d),
        metadata=[str(l) for l in label_np],
        global_step=step,
        tag=tag
    )
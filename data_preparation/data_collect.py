# -*-coding:utf-8 -*-
"""
# File       : data_collect.py
# Time       ：2024/12/26 15:54
# Author     ：Zsj
# version    ：1.0
# Description：Collect the constructed data, including the image and 3D models
"""
import json
import argparse

import h5py
import numpy as np
import os

import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from tqdm import tqdm

from data_preparation.mesh_distmap import mesh_dist_map
from data_preparation.pointnet2_utils import furthest_point_sample
from revras import ReversibleRasterizer


def pc_normalize(pc):
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc, centroid, m


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', '-d', type=str, default='/run/media/zsj/DATA/Data/Teeth3DS/')
    parser.add_argument('--out-path', '-o', type=str, default='work3_front_h5')
    parser.add_argument('--img-dir', '-i', default=['work3_render_2d2', 'work3_render_2d_front'], nargs='+')
    parser.add_argument('--cam-pose-dir', type=str, default=None,
                        help='If set, read pose from {cam_pose_dir}/{img_dir_basename}/{case}_pose.txt when not in img dir')
    parser.add_argument('--split-dir', '-s', type=str, default='Teeth3DS_train_test_split')
    parser.add_argument('-n', type=int, default=32000)
    parser.add_argument('--height', type=int, default=448)
    parser.add_argument('--width', type=int, default=600)
    args = parser.parse_args()

    DATA_DIR = args.data_path
    OUT_DIR = args.out_path
    IMG_DIR = args.img_dir
    CAM_POSE_DIR = args.cam_pose_dir
    SPLIT_DIR = args.split_dir
    N = args.n
    H, W = args.height, args.width

    OUT_DIR = os.path.join(DATA_DIR, OUT_DIR)
    IMG_DIR = [os.path.join(DATA_DIR, x) for x in IMG_DIR]
    SPLIT_DIR = os.path.join(DATA_DIR, SPLIT_DIR)
    if CAM_POSE_DIR is not None and not os.path.isabs(CAM_POSE_DIR):
        CAM_POSE_DIR = os.path.join(DATA_DIR, CAM_POSE_DIR)

    rr = ReversibleRasterizer()
    for t in ['testing', 'training']:
        cases = []
        for ul in ['lower', 'upper']:
            with open(os.path.join(SPLIT_DIR, f'{t}_{ul}.txt'), 'r') as f:
                cases += [x.strip() for x in f.readlines() if x.strip() != '']

        h5f = h5py.File(os.path.join(OUT_DIR, f'{t}.h5'), 'w')
        dlen = len(cases)
        d_points = h5f.create_dataset('points', shape=(dlen, N, 6), dtype='float32', chunks=(1, N, 6))
        d_labels = h5f.create_dataset('points_label', shape=(dlen, N), dtype='int8', chunks=(1, N))
        d_fps = h5f.create_dataset('fps', shape=(dlen, N), dtype='int32', chunks=(1, N))
        d_c = h5f.create_dataset('c', shape=(dlen, 3), dtype='float32')
        d_m = h5f.create_dataset('m', shape=(dlen,), dtype='float32')
        d_name = h5f.create_dataset('name', shape=dlen, dtype=h5py.string_dtype())
        d_img = h5f.create_dataset('image', shape=(dlen, len(IMG_DIR), H, W, 3), dtype='uint8', chunks=(1, len(IMG_DIR), H, W, 3))
        d_img_mask = h5f.create_dataset('image_label', shape=(dlen, len(IMG_DIR), H, W), dtype='uint8', chunks=(1, len(IMG_DIR), H, W))
        d_id_map = h5f.create_dataset('id_map', shape=(dlen, len(IMG_DIR), H, W, 3), dtype='int32', chunks=(1, len(IMG_DIR), H, W, 3))
        d_normal_map = h5f.create_dataset('img_normal_map', shape=(dlen, len(IMG_DIR), H, W, 3), dtype='uint8', chunks=(1, len(IMG_DIR), H, W, 3))
        d_depth_map = h5f.create_dataset('img_depth_map', shape=(dlen, len(IMG_DIR), H, W, 3), dtype='uint8', chunks=(1, len(IMG_DIR), H, W, 3))
        d_pose = h5f.create_dataset('pose', shape=(dlen, len(IMG_DIR), 7), dtype='float32')
        d_cent_dist_3d = h5f.create_dataset('cent_dist_3d', shape=(dlen, N, 32), dtype='float32', chunks=(1, N, 32))

        for idx, case in enumerate(tqdm(cases)):
            mesh = trimesh.load(os.path.join(DATA_DIR, 'obj', f'{case.split("_")[0]}', f'{case}.obj'), process=False)
            labels_json = os.path.join(DATA_DIR, 'obj', f'{case.split("_")[0]}', f'{case}.json')
            with open(labels_json, 'r') as f:
                labels = np.array(json.load(f)['labels'])

            verts = np.array(mesh.vertices)
            normals = np.array(mesh.vertex_normals)
            faces = np.array(mesh.faces)

            data_tensor = torch.Tensor(verts[None, :, 0:3]).cuda()
            fps_indices = furthest_point_sample(data_tensor, N)[0].detach().cpu().numpy()

            selected_map = np.ones(len(verts)) * -1
            selected_map[fps_indices] = 1
            rev_selected_map = np.ones(len(verts), dtype=np.int32) * -1
            rev_selected_map[fps_indices] = np.arange(len(fps_indices))

            cent_dist_3d = mesh_dist_map(mesh, labels)
            cent_dist_3d = cent_dist_3d[fps_indices]

            ori_img_list = []
            mask_im_list = []
            id_map_list = []
            normal_map_list = []
            depth_map_list = []
            pose_list = []
            cent_dist_2d_list = []
            for SUB_IMG_DIR in IMG_DIR[::-1]:
                ori_img = Image.open(os.path.join(SUB_IMG_DIR, f'{case}.png'))
                ori_img = np.array(ori_img)[..., :3]
                ori_img = np.pad(ori_img, ((1, 1), (1, 1), (0, 0)), mode='constant', constant_values=255)
                # ori_img = ori_img[img_compress_h_idx, img_compress_w_idx, :]
                ori_img = torch.from_numpy(ori_img / 255.).permute(2, 0, 1).contiguous().unsqueeze(0)
                ori_img = F.interpolate(ori_img, size=(H, W), mode='bilinear', align_corners=True).permute(0, 2, 3, 1).numpy()[0]
                ori_img = (ori_img * 255).astype(np.uint8)

                mask_im = Image.open(os.path.join(SUB_IMG_DIR, f'{case}_mask.png'))
                mask_im = np.array(mask_im)[:, :, 0]
                mask_im[mask_im > 0x48] = 0
                mask_im[mask_im > 0] = (mask_im[mask_im > 0] // 16) * 10 + mask_im[mask_im > 0] % 16
                mask_im[mask_im % 10 > 8] = 0
                mask_im[mask_im % 10 == 0] = 0
                # mask_im = np.pad(mask_im, ((1, 1), (1, 1)), mode='constant', constant_values=0)
                mask_im = torch.from_numpy(mask_im[None, None, :, :])
                mask_im = F.interpolate(mask_im, size=(H, W), mode='nearest').numpy()[0][0]

                ori_img_list.append(ori_img)
                mask_im_list.append(mask_im)

                pose_path = os.path.join(SUB_IMG_DIR, f'{case}_pose.txt')
                if not os.path.exists(pose_path) and CAM_POSE_DIR is not None:
                    img_dir_basename = os.path.basename(os.path.normpath(SUB_IMG_DIR))
                    for alt in [
                        os.path.join(CAM_POSE_DIR, img_dir_basename, f'{case}_pose.txt'),
                        os.path.join(CAM_POSE_DIR, img_dir_basename, case, 'best_cam.json'),
                        os.path.join(CAM_POSE_DIR, f'{case}_pose.txt'),
                        os.path.join(CAM_POSE_DIR, case, 'best_cam.json'),
                    ]:
                        if os.path.exists(alt):
                            pose_path = alt
                            break
                if not os.path.exists(pose_path):
                    cam_pose_data = np.array([-8.428378835009243, 0.6499701799917779, 2.400878313047228, 1.7015814557303426, 21.984535530826733, 148.37043107723093, 13.0])
                else:
                    if pose_path.endswith('.json'):
                        with open(pose_path, 'r') as f:
                            cam_json = json.load(f)
                        cam_pose_data = np.array(cam_json['pose'], dtype=np.float32)
                    else:
                        cam_pose_data = np.loadtxt(pose_path)

                id_map = (rr.set_camera(1280, 800, cam_pose_data[0:3],
                                      cam_pose_data[3:6], cam_pose_data[6]).set_mesh(verts, normals, faces).render().result())

                id_map_2d = np.ones((800 * 1280, 3), dtype=np.int32) * -1

                id_map = id_map.reshape(-1) - 1
                id_map_2d[id_map > -1] = faces[id_map[id_map > -1]] * selected_map[faces[id_map[id_map > -1]]]
                id_map_2d[id_map_2d < 0] = -1
                id_map_2d[id_map_2d > 0] = rev_selected_map[id_map_2d[id_map_2d > 0]]
                id_map_2d = id_map_2d.reshape(800, 1280, 3)
                id_map_2d = np.sort(id_map_2d, axis=-1)[..., ::-1]

                id_map_2d = torch.from_numpy(id_map_2d[None, ...] + 1).permute(0, 3, 1, 2).contiguous().float() / 1e5
                id_map_2d = (F.interpolate(id_map_2d, size=(H, W), mode='nearest').permute(0, 2, 3, 1).numpy()[0] * 1e5).astype(np.int32) - 1

                id_map_list.append(id_map_2d)

                normal_map = rr.render_normal()
                normal_map = np.asarray(Image.fromarray(normal_map).resize((W, H)), dtype=np.uint8)

                depth_map = rr.render_depth()
                depth_map = np.asarray(Image.fromarray(depth_map).resize((W, H)), dtype=np.uint8)

                pose_list.append(cam_pose_data)
                normal_map_list.append(normal_map)
                depth_map_list.append(depth_map)

            ori_img_list = np.array(ori_img_list)
            mask_im_list = np.array(mask_im_list)
            id_map_list = np.array(id_map_list)
            normal_map_list = np.array(normal_map_list)
            depth_map_list = np.array(depth_map_list)
            pose_list = np.array(pose_list)

            if len(verts) < N:
                print('warning: len(vertices) < N', case)
                fps_indices[len(verts):] = np.random.choice(range(len(verts)), N - len(verts))

            points_d = np.concatenate((verts, normals), axis=1)[fps_indices]
            points_d[:, :3], c, m = pc_normalize(points_d[:, :3])

            d_points[idx] = points_d
            d_labels[idx] = labels[fps_indices]
            d_fps[idx] = fps_indices
            d_name[idx] = case
            d_c[idx] = c
            d_m[idx] = m
            d_img[idx] = ori_img_list
            d_img_mask[idx] = mask_im_list
            d_id_map[idx] = id_map_list
            d_normal_map[idx] = normal_map_list
            d_depth_map[idx] = depth_map_list
            d_pose[idx] = pose_list
            d_cent_dist_3d[idx] = cent_dist_3d

        h5f.close()

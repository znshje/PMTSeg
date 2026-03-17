# -*-coding:utf-8 -*-
"""
# File       : fusion_dataset.py
# Time       : 2024/12/26 15:54
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import os.path

import h5py
import numpy as np
import torch
from torch.utils import data

from src.utils.point_utils import model_curvature


class FusionDataset(data.Dataset):
    def __init__(self, data_path, classes, mode='train', use_curvature=False, case_list=None):
        self.case_list = case_list
        self.data_path = data_path
        self.classes = classes
        self.mode = mode
        self.use_curvature = use_curvature
        self.h5f = h5py.File(os.path.join(self.data_path, 'training.h5' if mode == 'train' else 'testing.h5'), 'r')
        self.d_points = self.h5f['points']        # (dlen, N, 6)
        self.d_labels = self.h5f['points_label']        # (dlen, N)
        self.d_fps = self.h5f['fps']              # (dlen, N)
        self.d_c = self.h5f['c']                  # (dlen, 3)
        self.d_m = self.h5f['m']                  # (dlen,)
        self.d_name = self.h5f['name']            # (dlen,)
        self.d_img = self.h5f['image']              # (dlen, H, W, 3)
        self.d_img_mask = self.h5f['image_label']    # (dlen, H, W)
        self.d_id_map = self.h5f['id_map']        # (dlen, H, W, 3)
        self.d_cam_pose = None
        self.d_cent_dist_3d = None
        if 'pose' in self.h5f.keys():
            self.d_cam_pose = self.h5f['pose']      # (dlen, L, 7) L=num_views, pose=[Rx,Ry,Rz,Tx,Ty,Tz,Scale]
        if 'cent_dist_3d' in self.h5f.keys():
            self.d_cent_dist_3d = self.h5f['cent_dist_3d']

        if case_list is not None:
            self.case_name = [self.d_name[i].decode('utf-8') for i in range(len(self.d_name))]

    def __getitem__(self, index):
        if self.case_list is not None:
            index = self.case_name.index(self.case_list[index])

        point_labels = self.d_labels[index]
        img_mask = self.d_img_mask[index]
        if self.classes == 16:
            point_labels[point_labels > 30] -= 20
            point_labels[point_labels > 0] = (point_labels[point_labels > 0] // 10 - 1) * 8 + point_labels[point_labels > 0] % 10
            img_mask[img_mask > 30] -= 20
            img_mask[img_mask > 0] = (img_mask[img_mask > 0] // 10 - 1) * 8 + img_mask[img_mask > 0] % 10
        elif self.classes == 8:
            point_labels = point_labels % 10
            img_mask = img_mask % 10

        img = np.array(self.d_img[index]) / 255.

        cent_dist_3d = np.ones((len(point_labels), self.classes + 1)) * 1e5
        if self.d_cent_dist_3d is not None:
            _cent_dist_3d = self.d_cent_dist_3d[index]
            if self.classes == 16:
                cent_dist_3d[:, 1:] = _cent_dist_3d[:, :16]
                cent_dist_3d[:, 1:] += _cent_dist_3d[:, 16:32]
            elif self.classes == 8:
                cent_dist_3d[:, 1:] = _cent_dist_3d[:, :8]
                cent_dist_3d[:, 1:] += _cent_dist_3d[:, 8:16]
                cent_dist_3d[:, 1:] += _cent_dist_3d[:, 16:24]
                cent_dist_3d[:, 1:] += _cent_dist_3d[:, 24:32]
            cent_dist_3d[:, 0] = (point_labels > 0) * 1e5
        cent_dist_lim = 5
        cent_dist_3d = np.clip(cent_dist_3d, 0, cent_dist_lim)
        cent_dist_3d = (cent_dist_lim - cent_dist_3d) / cent_dist_lim

        points = np.array(self.d_points[index])
        if self.use_curvature:
            curv = model_curvature(points)
            points = np.concatenate([points, curv[:, None]], -1)

        c, m = self.d_c[index], self.d_m[index]
        original_points = points[:, :3] * m + c
        bbox_min = np.min(original_points, 0)
        bbox_max = np.max(original_points, 0)
        bbox_center = (bbox_min + bbox_max) / 2
        if self.d_cam_pose is not None:
            cam_pose = self.d_cam_pose[index]
            cam_pose[:, 3:6] += bbox_center
        else:
            cam_pose = 0

        if self.mode == 'train':
            ret = {
                'points': torch.from_numpy(points).float(),
                'labels': torch.from_numpy(np.array(point_labels)).long(),
                'fps': self.d_fps[index],
                'c': c,
                'm': m,
                'name': self.d_name[index],
                'img': torch.from_numpy(img).float(),
                'img_mask': torch.from_numpy(np.array(img_mask)).long(),
                'id_map': torch.from_numpy(np.array(self.d_id_map[index])).int(),
                'cent_dist_3d': torch.from_numpy(cent_dist_3d),
                'pose': cam_pose
            }
        else:
            ret = {
                'points': torch.from_numpy(points).float(),
                'labels': torch.from_numpy(np.array(point_labels)).long(),
                'fps': self.d_fps[index],
                'c': c,
                'm': m,
                'name': self.d_name[index],
                'img': torch.from_numpy(img).float(),
                'img_mask': torch.from_numpy(np.array(img_mask)).long(),
                'id_map': torch.from_numpy(np.array(self.d_id_map[index])).int(),
                'cent_dist_3d': torch.from_numpy(cent_dist_3d),
                'pose': cam_pose
            }

        return ret

    def __len__(self):
        if self.case_list is not None:
            return len(self.case_list)
        return len(self.d_points)

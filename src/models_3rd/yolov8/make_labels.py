# -*-coding:utf-8 -*-
"""
# File       : make_labels.py
# Time       : 2025/10/20 16:09
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import json

from ultralytics import YOLO
from PIL import Image
import sys
import os
import numpy as np

from utils.fdi_utils import continuous_to_fdi

if __name__ == '__main__':

    model = YOLO('./tooth_seg.pt')

    for img_folder_path in os.listdir('/run/media/zsj/DATA/口扫口内照融合数据-分类/'):

        img_folder_path = os.path.join('/run/media/zsj/DATA/口扫口内照融合数据-分类/', img_folder_path)

        output = {}

        for img_name in ['front.jpg', 'up.jpg', 'low.jpg']:

            img_path = os.path.join(img_folder_path, img_name)
            results = model(img_path)

            # YOLO返回的是一个列表，取第一个结果
            result = results[0]

            if result.masks is None:
                print(f"No mask found for {img_name}")
                continue

            # 获取掩码数据 (N, H, W)
            masks = result.masks.data.cpu().numpy()

            # 获取每个mask对应的类别id
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            cls_ids = continuous_to_fdi(cls_ids)

            # 创建一张全0的标签图
            h, w = masks.shape[1:]
            label_img = np.zeros((h, w), dtype=np.uint8)

            # 把每个mask叠加进标签图，像素取该mask的类别id
            for mask, cls_id in zip(masks, cls_ids):
                label_img[mask > 0.5] = cls_id

            # 保存为PNG格式的逐像素标签图
            out_path = os.path.join(img_folder_path, f"{os.path.splitext(img_name)[0]}.label.png")
            Image.fromarray(label_img).save(out_path)
            print(f"Saved label map to {out_path}")

            output[os.path.basename(img_name)] = label_img.tolist()

        with open(os.path.join(img_folder_path, 'img_label.json'), 'w') as f:
            json.dump(output, f, indent=4)

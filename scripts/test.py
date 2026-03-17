# -*-coding:utf-8 -*-
"""
# File       : test.py
# Time       : 2024/12/25 20:59
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import importlib
import json
import os
import sys
import time

import pandas as pd
import tqdm
import trimesh

import argparse
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

from evaluation.evaluation import calculate_metrics
from utils.fdi_utils import continuous_to_fdi
from visualize.prediction_visualizer import generate_color_image, generate_color_mesh


def init_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=False)
    parser.add_argument('--experiment-name', type=str)
    parser.add_argument('--run-name', type=str)
    parser.add_argument('--data-path', '-d', type=str)
    parser.add_argument('--model-name', '-m', type=str, default='mock_backbone')
    parser.add_argument('--log-dir', '-l', type=str, default='./logs')
    parser.add_argument('--classes', type=int, default=16)
    parser.add_argument('--gpu', '-g', type=str, default='0')
    parser.add_argument('--seed', '-s', type=int, default=1337)
    parser.add_argument('--out-dir', '-o', type=str, default='visualize')
    return parser


def query_config():
    from termcolor import colored
    prompt = colored('Select a valid config file: ', 'red')
    cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../configs')
    cfg_files = sorted([x for x in os.listdir(cfg_dir) if os.path.isfile(x)])
    opts = []
    for i in range(len(cfg_files)):
        opts.append(f'{i + 1}. {cfg_files[i]}')
    opts = colored('\t'.join(opts), 'green')
    idx = None
    while type(idx) != int:
        print(opts)
        idx = input(prompt)
        try:
            idx = int(idx)
            if idx < 1 or idx > len(cfg_files):
                idx = None
        except:
            idx = None
    return os.path.join(cfg_dir, cfg_files[idx - 1])


def find_config_yaml(log_dir):
    fn = None
    t = 0
    for f in os.listdir(log_dir):
        if f.endswith('.yaml'):
            _t = int(f.split('.')[1])
            if _t > t:
                t = _t
                fn = f
    if fn is None:
        return None
    return os.path.join(log_dir, fn)


def point_logits_interpolation(points, points_down, logits):
    import torch
    from models_3rd.pointnet2 import pointnet2_utils

    points = torch.from_numpy(points)
    points_down = torch.from_numpy(points_down)

    points = points.unsqueeze(0).to('cuda', dtype=torch.float32)
    points_down = points_down.unsqueeze(0).to('cuda', dtype=torch.float32)
    logits = logits.cuda().float()

    dist, idx = pointnet2_utils.three_nn(points.contiguous(), points_down.contiguous())
    dist_recip = 1.0 / (dist + 1e-8)
    norm = torch.sum(dist_recip, dim=2, keepdim=True)
    weight = dist_recip / norm

    interpolated_feats = pointnet2_utils.three_interpolate(logits, idx, weight)
    return interpolated_feats



if __name__ == '__main__':
    sys.path.append(os.path.abspath('../'))
    sys.path.append(os.path.abspath('../src'))
    parser = init_arg_parser()
    args = parser.parse_args()
    if args.cfg is not None:
        with open(args.cfg, 'r') as f:
            default_args = yaml.safe_load(f.read())
        parser.set_defaults(**default_args)
        args = parser.parse_args()
    elif len(sys.argv) < 2:
        f_path = query_config()
        with open(f_path, 'r') as f:
            default_args = yaml.safe_load(f.read())
        parser.set_defaults(**default_args)
        args = parser.parse_args()

    def get_original_mesh(case_name):
        case, jaw = case_name.split('_')
        return trimesh.load(os.path.join(args.data_path, '../obj', case, f'{case}_{jaw}.obj'), process=False)

    def get_original_label(case_name):
        import json
        case, jaw = case_name.split('_')
        with open(os.path.join(args.data_path, '../obj', case, f'{case}_{jaw}.json'), 'r') as fp:
            return np.array(json.load(fp)['labels'])

    # Run dir
    log_dir = str(os.path.join(args.log_dir, args.model_name + '_' + args.run_name))
    visualize_dir = os.path.join(log_dir, args.out_dir)
    os.makedirs(visualize_dir, exist_ok=True)

    # Set device
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # Prepare network
    module = importlib.import_module("models." + args.model_name)
    model = module.get_model(
        use_img_id=args.use_img_id,
        use_img_normal=args.use_img_normal,
        use_img_depth=args.use_img_depth
    )
    model = torch.nn.DataParallel(model)
    state_dict = torch.load(os.path.join(log_dir, 'best_1.ckpt'), map_location='cpu', weights_only=False)
    try:
        model.load_state_dict(state_dict['model'])
    except:
        model.module.load_state_dict(state_dict['model'])
    model_fn = module.model_fn

    print(f'checkpoint loaded, epoch={state_dict["epoch"]}, best_acc={state_dict["best_acc"]}')

    model = model.cuda()

    # Prepare dataset
    dataset = module.get_dataset(args.data_path, args.classes, 'test',
        use_img_normal=args.use_img_normal,
        use_img_depth=args.use_img_depth)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Run
    record = []

    model.eval()
    with tqdm.tqdm(total=len(data_loader)) as t:
        all_loss = []
        all_acc_0 = []
        all_acc_1 = []
        all_acc_tsa = []
        all_acc_tla = []
        all_acc_tir = []
        with torch.no_grad():
            for batch_i, batch_data in enumerate(data_loader):
                case_name = batch_data['name'][0].decode('utf-8')

                t.set_description(case_name)

                pred, loss, acc = model_fn(model, batch_data, batch_i, use_img_id=args.use_img_id)

                all_loss.append(loss.item())
                all_acc_0.append(acc[0])
                all_acc_1.append(acc[1])

                # Save prediction
                raw_2d = batch_data['img'][0].data.cpu().numpy()

                if args.use_img_id is not None and args.use_img_id.strip() != '':
                    use_img_id = np.array([int(x) for x in args.use_img_id.split(',')])
                    raw_2d = raw_2d[use_img_id]

                raw_3d = batch_data['points'][0]
                raw_3d[:, :3] = raw_3d[:, :3] * batch_data['m'][0] + batch_data['c'][0]
                raw_3d = raw_3d.data.cpu().numpy()

                omesh = get_original_mesh(case_name)
                verts_o = np.asarray(omesh.vertices)
                verts_normal_o = np.asarray(omesh.vertex_normals)
                faces_o = np.asarray(omesh.faces)
                logits_3d = point_logits_interpolation(verts_o, raw_3d[:, :3], pred[1])
                pred_3d = torch.argmax(logits_3d, 1)[0].data.cpu().numpy()

                gt_3d = get_original_label(case_name)
                if args.classes == 16:
                    gt_3d[gt_3d > 30] -= 20
                    gt_3d[gt_3d > 0] = (gt_3d[gt_3d > 0] // 10 - 1) * 8 + gt_3d[gt_3d > 0] % 10
                elif args.classes == 8:
                    gt_3d = gt_3d % 10

                original_labels = {
                    'labels': gt_3d,
                    'instances': gt_3d,
                    'mesh_vertices': verts_o
                }

                pred_label_dict = {
                    "labels": pred_3d,
                    "instances": pred_3d,
                    'mesh_vertices': verts_o
                }
                try:
                    TLA, TSA, TIR = calculate_metrics(original_labels, pred_label_dict)
                    TLA = np.exp(-TLA)
                except:
                    TLA, TSA, TIR = 0, 0, 0
                all_acc_tir.append(TIR)
                all_acc_tsa.append(TSA)
                all_acc_tla.append(TLA)
                record.append([case_name, acc[0], acc[1], TLA, TSA, TIR])

                generate_color_mesh(omesh, pred_3d, False).export(os.path.join(visualize_dir, f'{case_name}.ply'))

                _, jaw = case_name.split('_')
                if jaw == 'lower':
                    pred_3d[pred_3d > 0] += 16
                with open(os.path.join(visualize_dir, f'{case_name}.json'), 'w') as fp:
                    json.dump({'labels': continuous_to_fdi(pred_3d).tolist()}, fp)

                if len(raw_2d.shape) == 3:
                    raw_2d = raw_2d[None, ...]
                for img_i in range(raw_2d.shape[0]):
                    pred_2d = torch.argmax(pred[0], 1)[img_i].data.cpu().numpy()
                    generate_color_image(raw_2d[img_i][..., :3] * 255, pred_2d, False).save(os.path.join(visualize_dir, f'{case_name}.{img_i}.jpg'))

                t.set_postfix(acc_2d='%.3f/%.3f' % (acc[0], np.mean(all_acc_0)),
                              acc_3d='%.3f/%.3f' % (acc[1], np.mean(all_acc_1)),
                              TLA='%.3f/%.3f' % (TLA, np.mean(all_acc_tla)),
                              TSA='%.3f/%.3f' % (TSA, np.mean(all_acc_tsa)),
                              TIR='%.3f/%.3f' % (TIR, np.mean(all_acc_tir)))

                t.update()

    record.append(['Average', np.mean(all_acc_0), np.mean(all_acc_1), np.mean(all_acc_tla), np.mean(all_acc_tsa), np.mean(all_acc_tir)])
    record.append(['Std', np.std(all_acc_0), np.std(all_acc_1), np.std(all_acc_tla), np.std(all_acc_tsa), np.std(all_acc_tir)])
    df = pd.DataFrame(data=record, columns=['case_name', 'Acc-2D', 'Acc-3D', 'TLA', 'TSA', 'TIR'])
    df.to_csv(os.path.join(log_dir, 'test_report.csv'), header=True, index=False)
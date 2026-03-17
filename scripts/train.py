# -*-coding:utf-8 -*-
"""
# File       : template.py
# Time       : 2024/12/25 20:59
# Author     : Zsj
# version    : 1.0
# Description: 
"""
import importlib
import os
import sys
import time
import tqdm

from tensorboardX import SummaryWriter

import argparse
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader, SubsetRandomSampler


def init_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=False)
    parser.add_argument('--experiment-name', type=str)
    parser.add_argument('--run-name', type=str)
    parser.add_argument('--data-path', '-d', type=str)
    parser.add_argument('--from-scratch', action='store_true')
    parser.add_argument('--model-name', '-m', type=str, default='model_pmtseg')
    parser.add_argument('--log-dir', '-l', type=str, default='./logs')
    parser.add_argument('--classes', type=int, default=16)
    parser.add_argument('--batch-size', '-b', type=int, default=4)
    parser.add_argument('--epochs', '-n', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gpu', '-g', type=str, default='0')
    parser.add_argument('--seed', '-s', type=int, default=1337)
    parser.add_argument('--desc', type=str, default='')
    parser.add_argument('--folds', '-k', type=int, default=5)
    parser.add_argument('--warmup-epochs', '-w', type=int, default=50)
    parser.add_argument('--num-workers', '-j', type=int, default=4)
    parser.add_argument('--use-modal-fusion', type=bool, default=True)
    return parser


def save_model(model_file, epoch, model, optimizer, scheduler, best_acc):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_acc": best_acc,
        'scheduler': scheduler.state_dict(),
        "epoch": epoch,
    }, model_file)

if __name__ == '__main__':
    sys.path.append(os.path.abspath('../'))
    sys.path.append(os.path.abspath('../src'))
    parser = init_arg_parser()
    args = parser.parse_args()
    if args.cfg is not None:
        with open(args.cfg, 'r') as f:
            cfg_args = yaml.safe_load(f.read())
        parser.set_defaults(**cfg_args)
        args = parser.parse_args(sys.argv[1:])

    # Run dir
    log_dir = str(os.path.join(args.log_dir, args.model_name + '_' + args.run_name))
    os.makedirs(log_dir, exist_ok=True)
    # Save args
    with open(os.path.join(log_dir, f'args.{str(time.time()).split(".")[0]}.yaml'), 'w') as f:
        yaml.dump(args.__dict__, f)

    # Set device
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # Prepare network
    module = importlib.import_module("models." + args.model_name)
    model = module.get_model()
    model_fn = module.model_fn

    if len(str(args.gpu).split(',')) > 1:
        model = torch.nn.DataParallel(model).cuda()
    else:
        model = model.cuda()

    # Prepare dataset
    dataset = module.get_dataset(args.data_path, args.classes, 'train',
        cache_dir=os.path.join(log_dir, 'data_cache'))
    data_loaders = []
    num_samples = len(dataset)
    fold_size = num_samples // args.folds
    if args.folds < 2:
        fold_size = int(num_samples * 0.8)
    for fold in range(max(2, args.folds)):
        start_idx = fold * fold_size
        end_idx = start_idx + fold_size

        indices = list(range(start_idx, min(end_idx, num_samples)))
        sampler = SubsetRandomSampler(indices)

        data_loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, pin_memory=True, num_workers=args.num_workers)
        data_loaders.append(data_loader)

    # Prepare optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, 1e-5)

    # Load checkpoint
    start_epoch = 0
    best_acc = [0, 0]
    if not args.from_scratch:
        if os.path.exists(os.path.join(log_dir, 'checkpoint.ckpt')):
            ckpt = torch.load(os.path.join(log_dir, 'checkpoint.ckpt'), map_location='cpu')
            if 'module' in dir(model):
                model.load_state_dict(ckpt['model'])
            else:
                model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt['epoch'] + 1
            best_acc = ckpt['best_acc']

    # Run
    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text('args', str(args))
    for epoch in range(start_epoch, args.epochs):
        fold = epoch % max(args.folds, 1)
        train_loaders = data_loaders[:fold] + data_loaders[fold + 1:]
        valid_loaders = data_loaders[fold:fold + 1]

        model.train()
        dataloader_len = sum([len(x) for x in train_loaders])
        with tqdm.tqdm(total=dataloader_len) as t:
            if epoch < args.warmup_epochs:
                t.set_description(f'Epoch {epoch} [training: warmup]')
            else:
                t.set_description(f'Epoch {epoch} [training]')

            all_loss = []
            all_acc_0 = []
            all_acc_1 = []
            for train_loader in train_loaders:
                for batch_i, batch_data in enumerate(train_loader):
                    optimizer.zero_grad()
                    pred, loss, acc = model_fn(model, batch_data, batch_i, epoch=epoch, warmup=epoch < args.warmup_epochs, writer=writer)

                    loss.backward()
                    optimizer.step()
                    t.update()

                    all_loss.append(loss.item())
                    all_acc_0.append(acc[0])
                    all_acc_1.append(acc[1])

                    t.set_postfix(loss='%.3f/%.3f' % (loss.item(), np.mean(all_loss)), acc_2d='%.3f/%.3f' % (acc[0], np.mean(all_acc_0)), acc_3d='%.3f/%.3f' % (acc[1], np.mean(all_acc_1)))

            scheduler.step()
            writer.add_scalar('train/loss', np.mean(all_loss), epoch)
            writer.add_scalar('train/acc_0', np.mean(all_acc_0), epoch)
            writer.add_scalar('train/acc_1', np.mean(all_acc_1), epoch)

        model.eval()
        dataloader_len = sum([len(x) for x in valid_loaders])
        with tqdm.tqdm(total=dataloader_len) as t:
            if epoch < args.warmup_epochs:
                t.set_description(f'Epoch {epoch} [validating: warmup]')
            else:
                t.set_description(f'Epoch {epoch} [validating]')

            all_loss = []
            all_acc_0 = []
            all_acc_1 = []
            with torch.no_grad():
                for valid_loader in valid_loaders:
                    for batch_i, batch_data in enumerate(valid_loader):
                        pred, loss, acc = model_fn(model, batch_data, batch_i, epoch=epoch, writer=writer)
                        t.update()

                        all_loss.append(loss.item())
                        all_acc_0.append(acc[0])
                        all_acc_1.append(acc[1])

                        t.set_postfix(loss='%.3f/%.3f' % (loss.item(), np.mean(all_loss)), acc_2d='%.3f/%.3f' % (acc[0], np.mean(all_acc_0)), acc_3d='%.3f/%.3f' % (acc[1], np.mean(all_acc_1)))

                all_loss = np.mean(all_loss)
                all_acc_0 = np.mean(all_acc_0)
                all_acc_1 = np.mean(all_acc_1)
                writer.add_scalar('test/loss', all_loss, epoch)
                writer.add_scalar('test/acc_0', all_acc_0, epoch)
                writer.add_scalar('test/acc_1', all_acc_1, epoch)

        save_model(os.path.join(log_dir, 'checkpoint.ckpt'), epoch, model, optimizer, scheduler, best_acc)

        if np.mean(all_acc_0) > best_acc[0]:
            best_acc[0] = all_acc_0
            save_name = 'best_0.ckpt'
            save_model(os.path.join(log_dir, save_name), epoch, model, optimizer, scheduler, best_acc)
        if np.mean(all_acc_1) > best_acc[1]:
            best_acc[1] = all_acc_1
            save_name = 'best_1.ckpt'
            save_model(os.path.join(log_dir, save_name), epoch, model, optimizer, scheduler, best_acc)

    writer.close()

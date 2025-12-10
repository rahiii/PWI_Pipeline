from __future__ import print_function, division
import sys
sys.path.append('core')

import argparse
import os
import time
import numpy as np
import yaml

import torch
import torch.nn as nn
import torch.optim as optim

from raft import RAFT
import datasets
from utils.utils import InputPadder

from torch.utils.tensorboard import SummaryWriter


try:
    from torch.cuda.amp import GradScaler, autocast
except:
    # dummy GradScaler for PyTorch < 1.6
    class GradScaler:
        def __init__(self, enabled=False):
            pass
        def scale(self, loss):
            return loss
        def unscale_(self, optimizer):
            pass
        def step(self, optimizer):
            optimizer.step()
        def update(self):
            pass

    from contextlib import contextmanager
    @contextmanager
    def autocast(enabled=False):
        yield


# exclude extremly large displacements
MAX_FLOW = 400
SUM_FREQ = 100
VAL_FREQ = 5000


def sequence_loss(flow_preds, flow_gt, valid, gamma=0.8, max_flow=MAX_FLOW):
    """ Loss function defined over sequence of flow predictions """

    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()
    valid = (valid >= 0.5) & (mag < max_flow)

    for i in range(n_predictions):
        i_weight = gamma**(n_predictions - i - 1)
        i_loss = (flow_preds[i] - flow_gt).abs()
        flow_loss += i_weight * (valid[:, None] * i_loss).mean()

    epe = torch.sum((flow_preds[-1] - flow_gt)**2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }

    return flow_loss, metrics


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fetch_optimizer(args, model):
    """ Create the optimizer and learning rate scheduler """
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.wdecay,
        eps=args.epsilon
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        args.lr,
        args.num_steps + 100,
        pct_start=0.05,
        cycle_momentum=False,
        anneal_strategy='linear'
    )

    return optimizer, scheduler


class Logger:
    def __init__(self, model, scheduler):
        self.model = model
        self.scheduler = scheduler
        self.total_steps = 0
        self.running_loss = {}
        self.writer = None

    def _print_training_status(self):
        metrics_data = [self.running_loss[k] / SUM_FREQ
                        for k in sorted(self.running_loss.keys())]

        training_str = "[{:6d}, {:10.7f}] ".format(
            self.total_steps + 1,
            self.scheduler.get_last_lr()[0]
        )

        metrics_str = ("{:10.4f}, " * len(metrics_data)).format(*metrics_data)

        # print the training status
        print(training_str + metrics_str)

        if self.writer is None:
            self.writer = SummaryWriter()

        for k in self.running_loss:
            self.writer.add_scalar(
                k, self.running_loss[k] / SUM_FREQ, self.total_steps
            )
            self.running_loss[k] = 0.0

    def push(self, metrics):
        self.total_steps += 1

        for key in metrics:
            if key not in self.running_loss:
                self.running_loss[key] = 0.0
            self.running_loss[key] += metrics[key]

        if self.total_steps % SUM_FREQ == SUM_FREQ - 1:
            self._print_training_status()
            self.running_loss = {}

    def write_dict(self, results):
        if self.writer is None:
            self.writer = SummaryWriter()

        for key in results:
            self.writer.add_scalar(key, results[key], self.total_steps)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def train(args):

    model = nn.DataParallel(RAFT(args), device_ids=args.gpus)
    print("Parameter Count: %d" % count_parameters(model))

    if args.restore_ckpt is not None:
        model.load_state_dict(
            torch.load(args.restore_ckpt, map_location='cpu'),
            strict=False
        )

    # fallback to CPU if CUDA is not available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train()

    if args.stage != 'chairs':
        model.module.freeze_bn()

    train_loader = datasets.fetch_dataloader(args)
    optimizer, scheduler = fetch_optimizer(args, model)

    total_steps = 0
    scaler = GradScaler(enabled=args.mixed_precision)
    logger = Logger(model, scheduler)

    should_keep_training = True
    while should_keep_training:

        for data_blob in train_loader:
            optimizer.zero_grad()

            image1, image2, flow, valid = [x.to(device) for x in data_blob]

            padder = InputPadder(image1.shape)
            image1, image2, flow, valid = padder.pad(
                image1, image2, flow, valid
            )

            if args.add_noise:
                stdv = np.random.uniform(0.0, 5.0)
                image1 = (image1 + stdv * torch.randn_like(image1)).clamp(0.0, 255.0)
                image2 = (image2 + stdv * torch.randn_like(image2)).clamp(0.0, 255.0)

            with autocast(enabled=args.mixed_precision):
                flow_predictions = model(image1, image2, iters=args.iters)
                loss, metrics = sequence_loss(
                    flow_predictions, flow, valid, args.gamma
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)

            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

            logger.push(metrics)

            total_steps += 1
            if total_steps > args.num_steps:
                should_keep_training = False
                break

    logger.close()

    # Get checkpoint directory from config or use default
    checkpoint_dir = 'checkpoints'
    if hasattr(args, 'config'):
        checkpoint_dir = args.config.get('runtime', {}).get('checkpoint_dir', 'checkpoints')
    
    if not os.path.isdir(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)

    PATH = os.path.join(checkpoint_dir, '%s.pth' % args.name)
    torch.save(model.state_dict(), PATH)
    print(f"Saved checkpoint to {PATH}")

    return PATH


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml', help='path to config.yaml file')
    parser.add_argument('--name', default=None, help="name your experiment")
    parser.add_argument('--stage', default=None, help="determines which dataset to use for training")
    parser.add_argument('--restore_ckpt', help="restore checkpoint")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--validation', type=str, nargs='+')

    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--num_steps', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--image_size', type=int, nargs='+', default=None)
    parser.add_argument('--gpus', type=int, nargs='+', default=None)
    parser.add_argument('--mixed_precision', action='store_true')

    parser.add_argument('--iters', type=int, default=None)
    parser.add_argument('--wdecay', type=float, default=None)
    parser.add_argument('--epsilon', type=float, default=None)
    parser.add_argument('--clip', type=float, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--gamma', type=float, default=None)
    parser.add_argument('--add_noise', action='store_true')
    parser.add_argument('--alternate_corr', action='store_true')

    args = parser.parse_args()

    # Load config.yaml
    config_path = args.config
    if not os.path.isabs(config_path):
        # If relative path, resolve it relative to current working directory
        # (train.sh runs from root, then cd RAFT, so ../config.yaml resolves correctly)
        config_path = os.path.normpath(os.path.join(os.getcwd(), config_path))
    
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")
    else:
        print(f"Warning: Config file {config_path} not found, using defaults")

    # Merge config with command-line args (CLI args take precedence)
    model_type = config.get('model', 'raft').lower()
    
    # Set defaults from config if not provided via CLI
    if args.name is None:
        args.name = config.get('output', {}).get('name', 'raft-ultrasound')
    
    if args.stage is None:
        args.stage = 'ultrasound'
    
    # Model settings
    if model_type == 'raft':
        raft_config = config.get('models', {}).get('raft', {}).get('model_settings', {})
        
        if not hasattr(args, 'small') or not args.small:
            args.small = raft_config.get('small', False)
        
        if args.iters is None:
            args.iters = raft_config.get('iters', 12)
        
        if args.dropout is None:
            args.dropout = raft_config.get('dropout', 0.0)
        
        if not args.alternate_corr:
            args.alternate_corr = raft_config.get('alternate_corr', False)
        
        # Pretrained checkpoint
        pretrained = raft_config.get('pretrained', {})
        if args.restore_ckpt is None and pretrained.get('use', False) and pretrained.get('path'):
            args.restore_ckpt = pretrained['path']
    
    # Training settings
    if model_type == 'raft':
        train_config = config.get('training', {}).get('raft', {})
        
        if args.batch_size is None:
            args.batch_size = train_config.get('batch_size', 1)
        
        if args.lr is None:
            args.lr = train_config.get('lr', 1e-4)
        
        if args.num_steps is None:
            args.num_steps = train_config.get('num_steps', 10000)
        
        if args.wdecay is None:
            args.wdecay = train_config.get('weight_decay', 5e-5)
        
        if args.epsilon is None:
            args.epsilon = train_config.get('epsilon', 1e-8)
        
        if args.clip is None:
            args.clip = train_config.get('clip', 1.0)
        
        if args.gamma is None:
            args.gamma = train_config.get('gamma', 0.8)
        
        if not args.mixed_precision:
            args.mixed_precision = train_config.get('mixed_precision', False)
        
        if not args.add_noise:
            args.add_noise = train_config.get('add_noise', False)
    
    # Input settings
    input_config = config.get('input', {})
    data_input = input_config.get('data_input', {})
    image_resize = data_input.get('image_resize', {})
    if args.image_size is None:
        width = image_resize.get('width', 900)
        height = image_resize.get('height', 900)
        args.image_size = [width, height]
    
    # Runtime settings
    runtime_config = config.get('runtime', {})
    if args.gpus is None:
        gpus = runtime_config.get('gpu', [0])
        if isinstance(gpus, list):
            args.gpus = gpus
        else:
            args.gpus = [gpus]
    
    # Store config in args for use in datasets
    args.config = config
    args.config_path = config_path

    torch.manual_seed(1234)
    np.random.seed(1234)

    train(args)

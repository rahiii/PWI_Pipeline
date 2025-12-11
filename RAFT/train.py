from __future__ import print_function, division
import sys
sys.path.append('core')

import argparse
import os
import time
import numpy as np
import yaml
import scipy.io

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


def mse_loss(flow_preds, flow_gt, valid, gamma=0.8, max_flow=MAX_FLOW):
    """ MSE (L2) loss function defined over sequence of flow predictions """

    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # exclude invalid pixels and extremely large displacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()
    valid = (valid >= 0.5) & (mag < max_flow)

    for i in range(n_predictions):
        i_weight = gamma**(n_predictions - i - 1)
        # MSE loss: squared difference instead of absolute difference
        i_loss = (flow_preds[i] - flow_gt) ** 2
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


def ncc_loss(flow_preds, flow_gt, valid, gamma=0.8, max_flow=MAX_FLOW):
    """ Normalized Cross-Correlation (NCC) loss function over sequence of flow predictions """
    
    n_predictions = len(flow_preds)
    flow_loss = 0.0
    
    # exclude invalid pixels and extremely large displacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()
    valid = (valid >= 0.5) & (mag < max_flow)
    
    for i in range(n_predictions):
        i_weight = gamma**(n_predictions - i - 1)
        
        # Flatten flow predictions and ground truth for NCC computation
        pred_flat = flow_preds[i].permute(0, 2, 3, 1).contiguous()
        gt_flat = flow_gt.permute(0, 2, 3, 1).contiguous()
        valid_flat = valid.unsqueeze(-1)  # [B, H, W, 1]
        
        # Apply valid mask
        pred_masked = pred_flat * valid_flat
        gt_masked = gt_flat * valid_flat
        
        # Compute mean for each sample
        num_valid = valid_flat.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
        pred_mean = pred_masked.sum(dim=(1, 2, 3), keepdim=True) / num_valid
        gt_mean = gt_masked.sum(dim=(1, 2, 3), keepdim=True) / num_valid
        
        # Center the data
        pred_centered = pred_masked - pred_mean
        gt_centered = gt_masked - gt_mean
        
        # Compute NCC: sum((pred - pred_mean) * (gt - gt_mean)) / (std(pred) * std(gt))
        numerator = (pred_centered * gt_centered).sum(dim=(1, 2, 3))
        
        pred_std = torch.sqrt((pred_centered ** 2).sum(dim=(1, 2, 3)).clamp(min=1e-8))
        gt_std = torch.sqrt((gt_centered ** 2).sum(dim=(1, 2, 3)).clamp(min=1e-8))
        
        ncc = numerator / (pred_std * gt_std + 1e-8)
        
        # NCC ranges from -1 to 1, convert to loss (1 - NCC) so higher correlation = lower loss
        # Average over batch and flow components
        i_loss = (1.0 - ncc).mean()
        
        flow_loss += i_weight * i_loss
    
    epe = torch.sum((flow_preds[-1] - flow_gt)**2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]
    
    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }
    
    return flow_loss, metrics


# Loss function registry
LOSS_REGISTRY = {
    'sequence_loss': sequence_loss,
    'mse_loss': mse_loss,
    'ncc_loss': ncc_loss,
    # Add other loss functions here as you create them
    # Example:
    # 'charbonnier_loss': charbonnier_loss,
}


def get_loss_function(loss_type, loss_config=None):
    """
    Get loss function from registry based on type.
    
    Args:
        loss_type: String name of the loss function (e.g., 'sequence_loss')
        loss_config: Dictionary with loss-specific configuration parameters
    
    Returns:
        Loss function callable
    """
    if loss_type not in LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss type: {loss_type}. "
            f"Available losses: {list(LOSS_REGISTRY.keys())}"
        )
    
    loss_fn = LOSS_REGISTRY[loss_type]
    
    # Return a wrapper that applies loss_config if provided
    if loss_config is not None:
        def loss_wrapper(flow_preds, flow_gt, valid, **kwargs):
            # Merge loss_config with kwargs (kwargs take precedence)
            merged_config = {**loss_config, **kwargs}
            return loss_fn(flow_preds, flow_gt, valid, **merged_config)
        return loss_wrapper
    
    return loss_fn


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extract_displacement_components(flow_pred):
    """
    Extract x and y displacement components from flow prediction.
    
    Args:
        flow_pred: Flow prediction tensor [B, 2, H, W] or [2, H, W]
    
    Returns:
        displacement_x, displacement_y: 2D numpy arrays [H, W]
    """
    # Convert to numpy if tensor
    if torch.is_tensor(flow_pred):
        # Handle both [B, 2, H, W] and [2, H, W] shapes
        if flow_pred.dim() == 4:
            # Take first batch item if batch dimension exists
            flow_np = flow_pred[0].permute(1, 2, 0).cpu().numpy()  # [H, W, 2]
        else:
            flow_np = flow_pred.permute(1, 2, 0).cpu().numpy()  # [H, W, 2]
    else:
        flow_np = flow_pred
    
    # Extract x and y components
    # flow_np shape is [H, W, 2]
    displacement_x = flow_np[:, :, 0]  # x-component
    displacement_y = flow_np[:, :, 1]  # y-component
    
    return displacement_x, displacement_y


def save_displacement_fields(flow_pred, output_config, step=None, batch_idx=None):
    """
    Save displacement field x and y components as .mat files.
    
    Args:
        flow_pred: Flow prediction tensor [B, 2, H, W] or [2, H, W]
        output_config: Dictionary with output configuration (from config.yaml)
        step: Training step number (optional, for naming files)
        batch_idx: Batch index (optional, for naming files)
    """
    save_x = output_config.get('save_displacemntx', False)
    save_y = output_config.get('save_displacemnty', False)
    displacement_path = output_config.get('displacement_path', 'output/displacement_field')
    
    if not (save_x or save_y):
        return
    
    # Ensure displacement_path exists
    os.makedirs(displacement_path, exist_ok=True)
    
    # Extract components
    displacement_x, displacement_y = extract_displacement_components(flow_pred)
    
    # Create filename suffix
    suffix = ''
    if step is not None:
        suffix = f'_step_{step}'
    if batch_idx is not None:
        suffix = f'_batch_{batch_idx}'
    
    # Save x component
    if save_x:
        filename_x = os.path.join(displacement_path, f'displacement_field_x{suffix}.mat')
        scipy.io.savemat(filename_x, {'displacement_field_x': displacement_x})
        print(f"Saved displacement field x component to {filename_x}")
    
    # Save y component
    if save_y:
        filename_y = os.path.join(displacement_path, f'displacement_field_y{suffix}.mat')
        scipy.io.savemat(filename_y, {'displacement_field_y': displacement_y})
        print(f"Saved displacement field y component to {filename_y}")


def save_all_displacement_fields(displacement_list_x, displacement_list_y, output_config):
    """
    Save all accumulated displacement fields as 3D arrays [H, W, D] where D is number of frames.
    
    Args:
        displacement_list_x: List of x-component arrays, each [H, W]
        displacement_list_y: List of y-component arrays, each [H, W]
        output_config: Dictionary with output configuration (from config.yaml)
    """
    save_x = output_config.get('save_displacemntx', False)
    save_y = output_config.get('save_displacemnty', False)
    displacement_path = output_config.get('displacement_path', 'output/displacement_field')
    
    if not (save_x or save_y) or (len(displacement_list_x) == 0 and len(displacement_list_y) == 0):
        return
    
    # Ensure displacement_path exists
    os.makedirs(displacement_path, exist_ok=True)
    
    # Stack all displacement fields into 3D arrays [H, W, D]
    if save_x and len(displacement_list_x) > 0:
        displacement_x_all = np.stack(displacement_list_x, axis=2)  # [H, W, D]
        filename_x = os.path.join(displacement_path, 'displacement_field_x_all.mat')
        scipy.io.savemat(filename_x, {'displacement_field_x': displacement_x_all})
        print(f"Saved all displacement field x components to {filename_x} (shape: {displacement_x_all.shape})")
    
    if save_y and len(displacement_list_y) > 0:
        displacement_y_all = np.stack(displacement_list_y, axis=2)  # [H, W, D]
        filename_y = os.path.join(displacement_path, 'displacement_field_y_all.mat')
        scipy.io.savemat(filename_y, {'displacement_field_y': displacement_y_all})
        print(f"Saved all displacement field y components to {filename_y} (shape: {displacement_y_all.shape})")


# Optimizer registry
def create_adamw_optimizer(model, lr=1e-4, weight_decay=5e-5, epsilon=1e-8, **kwargs):
    """Create AdamW optimizer"""
    return optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        eps=epsilon
    )


def create_adam_optimizer(model, lr=1e-4, weight_decay=5e-5, epsilon=1e-8, **kwargs):
    """Create Adam optimizer"""
    return optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        eps=epsilon
    )


def create_sgd_optimizer(model, lr=1e-4, weight_decay=5e-5, momentum=0.9, **kwargs):
    """Create SGD optimizer"""
    return optim.SGD(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum
    )


OPTIMIZER_REGISTRY = {
    'adamw': create_adamw_optimizer,
    'adam': create_adam_optimizer,
    'sgd': create_sgd_optimizer,
    # Add other optimizers here as you create them
}


def get_optimizer(optimizer_type, model, optimizer_config=None):
    """
    Get optimizer from registry based on type.
    
    Args:
        optimizer_type: String name of the optimizer (e.g., 'adamw')
        model: The model to optimize
        optimizer_config: Dictionary with optimizer-specific configuration parameters
    
    Returns:
        Optimizer instance
    """
    if optimizer_type not in OPTIMIZER_REGISTRY:
        raise ValueError(
            f"Unknown optimizer type: {optimizer_type}. "
            f"Available optimizers: {list(OPTIMIZER_REGISTRY.keys())}"
        )
    
    optimizer_fn = OPTIMIZER_REGISTRY[optimizer_type]
    
    # Use optimizer_config if provided, otherwise use defaults
    if optimizer_config is None:
        optimizer_config = {}
    
    return optimizer_fn(model, **optimizer_config)


def fetch_optimizer(args, model):
    """ Create the optimizer and learning rate scheduler """
    # Get optimizer type and config from args
    optimizer_type = getattr(args, 'optimizer_type', 'adamw')
    optimizer_config = getattr(args, 'optimizer_config', {})
    
    # If optimizer_config is empty, use legacy args for backward compatibility
    if not optimizer_config:
        optimizer_config = {
            'lr': args.lr,
            'weight_decay': args.wdecay,
            'epsilon': args.epsilon
        }
    
    optimizer = get_optimizer(optimizer_type, model, optimizer_config)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        optimizer_config.get('lr', args.lr),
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
    
    # Get optimizer from config
    optimizer, scheduler = fetch_optimizer(args, model)
    optimizer_type = getattr(args, 'optimizer_type', 'adamw')
    print(f"Using optimizer: {optimizer_type}")

    # Get loss function from config
    loss_fn = get_loss_function(args.loss_type, args.loss_config)
    print(f"Using loss function: {args.loss_type}")
    
    # Get output configuration for saving displacement fields
    output_config = {}
    if hasattr(args, 'config') and args.config:
        output_config = args.config.get('output', {})
        save_x = output_config.get('save_displacemntx', False)
        save_y = output_config.get('save_displacemnty', False)
        save_all_frames = output_config.get('save_all_frames', False)
        if save_x or save_y:
            print(f"Displacement field saving enabled: x={save_x}, y={save_y}")
            print(f"Save all frames: {save_all_frames}")
            print(f"Displacement fields will be saved to: {output_config.get('displacement_path', 'output/displacement_field')}")
    
    # Initialize lists for accumulating displacement fields if saving all frames
    displacement_list_x = []
    displacement_list_y = []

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
                loss, metrics = loss_fn(
                    flow_predictions, flow, valid, gamma=args.gamma
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)

            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

            logger.push(metrics)

            total_steps += 1
            
            # Handle displacement field saving
            should_save = (output_config.get('save_displacemntx', False) or 
                          output_config.get('save_displacemnty', False))
            save_all_frames = output_config.get('save_all_frames', False)
            
            if should_save:
                # Get the final flow prediction (last iteration)
                final_flow = flow_predictions[-1]
                # Unpad if needed (padder was used)
                final_flow_unpadded = padder.unpad(final_flow)
                
                if save_all_frames:
                    # Accumulate displacement fields for all frames
                    displacement_x, displacement_y = extract_displacement_components(final_flow_unpadded)
                    if output_config.get('save_displacemntx', False):
                        displacement_list_x.append(displacement_x)
                    if output_config.get('save_displacemnty', False):
                        displacement_list_y.append(displacement_y)
                else:
                    # Save periodically (every VAL_FREQ steps) or at the end of training
                    save_freq = output_config.get('save_displacement_freq', VAL_FREQ)
                    if total_steps % save_freq == 0 or total_steps >= args.num_steps:
                        save_displacement_fields(
                            final_flow_unpadded,
                            output_config,
                            step=total_steps,
                            batch_idx=None
                        )
            
            if total_steps > args.num_steps:
                should_keep_training = False
                break

    logger.close()
    
    # Save all accumulated displacement fields as 3D arrays if enabled
    if should_save and save_all_frames:
        save_all_displacement_fields(displacement_list_x, displacement_list_y, output_config)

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
    parser.add_argument('--loss_type', type=str, default=None, help='loss function type (e.g., sequence_loss)')
    parser.add_argument('--optimizer_type', type=str, default=None, help='optimizer type (e.g., adamw, adam, sgd)')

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
        
        # Loss configuration
        loss_config = train_config.get('loss', {})
        if not hasattr(args, 'loss_type') or args.loss_type is None:
            args.loss_type = loss_config.get('type', 'sequence_loss')
        
        # Store loss config (excluding 'type' which is handled separately)
        args.loss_config = {k: v for k, v in loss_config.items() if k != 'type'}
        # Set max_flow from loss config if provided, otherwise use default
        if 'max_flow' not in args.loss_config:
            args.loss_config['max_flow'] = MAX_FLOW
        
        # Optimizer configuration
        optimizer_config = train_config.get('optimizer', {})
        if not hasattr(args, 'optimizer_type') or args.optimizer_type is None:
            args.optimizer_type = optimizer_config.get('type', 'adamw')
        
        # Store optimizer config (excluding 'type' which is handled separately)
        args.optimizer_config = {k: v for k, v in optimizer_config.items() if k != 'type'}
        
        # Backward compatibility: if optimizer config is empty, use legacy args
        if not args.optimizer_config:
            args.optimizer_config = {
                'lr': args.lr if args.lr is not None else train_config.get('lr', 1e-4),
                'weight_decay': args.wdecay if args.wdecay is not None else train_config.get('weight_decay', 5e-5),
                'epsilon': args.epsilon if args.epsilon is not None else train_config.get('epsilon', 1e-8)
            }
        else:
            # Ensure lr is set in optimizer_config if not present
            if 'lr' not in args.optimizer_config:
                args.optimizer_config['lr'] = args.lr if args.lr is not None else train_config.get('lr', 1e-4)
    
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

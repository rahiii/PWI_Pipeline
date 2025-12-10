# Data loading based on https://github.com/NVIDIA/flownet2-pytorch

import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import scipy.io

import os
import math
import random
from glob import glob
import os.path as osp
import re
import cv2

from utils import frame_utils
from utils.augmentor import FlowAugmentor, SparseFlowAugmentor


def numeric_sort_key(path):
    name = osp.basename(path)
    nums = re.findall(r'\d+', name)
    return int(nums[0]) if nums else -1


class MatFileDataset(data.Dataset):
    """
    Args:
        mat_folder: path to folder containing .mat files
        image_pattern: pattern to match image files
        augmentor: optional augmentation object (unused for ultrasound)
        image_size: tuple of (width, height) for resizing
        normalization: dict with 'type', 'clip_min', 'clip_max'
    """

    def __init__(self, mat_folder, image_pattern='envelope_flow*.mat',
                 augmentor=None, channel_sources=None, image_size=(900, 900),
                 normalization=None):

        self.mat_folder = mat_folder
        self.augmentor = augmentor
        self.channel_sources = channel_sources
        self.image_size = image_size
        self.normalization = normalization or {'type': 'global_minmax', 'clip_min': 0.0, 'clip_max': 255.0}

        self.init_seed = False
        self.is_test = False

        files = sorted(
            glob(osp.join(mat_folder, image_pattern)),
            key=numeric_sort_key
        )

        if len(files) < 2:
            raise RuntimeError("Need at least 2 MAT files")

        # pair consecutive frames
        self.image_list = [(files[i], files[i + 1]) for i in range(len(files) - 1)]

        # Only scan for global minmax if needed
        if self.normalization.get('type') == 'global_minmax':
            self._scan_minmax()
        else:
            self.gmin = None
            self.gmax = None

    def _scan_minmax(self):
        gmin, gmax = float('inf'), float('-inf')
        for f1, _ in self.image_list[:10]:
            d = scipy.io.loadmat(f1)
            k = [k for k in d if not k.startswith("__")][0]
            arr = d[k].astype(np.float32)
            gmin = min(gmin, arr.min())
            gmax = max(gmax, arr.max())

        self.gmin = gmin
        self.gmax = gmax if gmax > gmin else gmin + 1.0

    def _load_mat(self, path):
        d = scipy.io.loadmat(path)
        k = [k for k in d if not k.startswith("__")][0]
        img = d[k].astype(np.float32)

        # Apply normalization based on config
        norm_type = self.normalization.get('type', 'global_minmax')
        clip_min = self.normalization.get('clip_min', 0.0)
        clip_max = self.normalization.get('clip_max', 255.0)
        
        if norm_type == 'global_minmax':
            # Use pre-computed global min/max
            if self.gmin is not None and self.gmax is not None:
                img = (img - self.gmin) / (self.gmax - self.gmin)
                img = np.clip(img * 255.0, clip_min, clip_max).astype(np.uint8)
            else:
                # Fallback: per-file normalization
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img = (img - img_min) / (img_max - img_min)
                img = np.clip(img * 255.0, clip_min, clip_max).astype(np.uint8)
        elif norm_type == 'per_frame':
            # Normalize each frame independently
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            img = np.clip(img * 255.0, clip_min, clip_max).astype(np.uint8)
        elif norm_type == 'none':
            # Just clip to specified range
            img = np.clip(img, clip_min, clip_max).astype(np.uint8)
        else:
            # Default: global_minmax behavior
            if self.gmin is not None and self.gmax is not None:
                img = (img - self.gmin) / (self.gmax - self.gmin)
                img = np.clip(img * 255.0, clip_min, clip_max).astype(np.uint8)
            else:
                img = np.clip(img, clip_min, clip_max).astype(np.uint8)

        # grayscale to rgb
        if img.ndim == 2:
            img = np.tile(img[..., None], (1, 1, 3))

        # Resize to configured dimensions
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_LINEAR)
        return img

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):

        if self.is_test:
            img1 = self._load_mat(self.image_list[index][0])
            img2 = self._load_mat(self.image_list[index][1])
            img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
            img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
            return img1, img2

        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                torch.manual_seed(worker_info.id)
                np.random.seed(worker_info.id)
                random.seed(worker_info.id)
            self.init_seed = True

        f1, f2 = self.image_list[index]

        img1 = self._load_mat(f1)
        img2 = self._load_mat(f2)

        # dummy flow (use configured image size)
        flow = np.zeros((self.image_size[1], self.image_size[0], 2), dtype=np.float32)

        if self.augmentor is not None:
            img1, img2, flow = self.augmentor(img1, img2, flow)

        img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
        flow = torch.from_numpy(flow).permute(2, 0, 1).float()

        valid = (flow[0].abs() < 1000) & (flow[1].abs() < 1000)

        return img1, img2, flow, valid.float()

    def __rmul__(self, v):
        self.image_list = v * self.image_list
        return self


def fetch_dataloader(args, TRAIN_DS='C'):
    """ Create the data loader for the corresponding trainign set """

    if args.stage != 'ultrasound':
        raise ValueError("Only ultrasound stage supported")

    # Get config values
    config = getattr(args, 'config', {})
    input_config = config.get('input', {})
    data_input = input_config.get('data_input', {})
    normalization_config = input_config.get('normalization', {})
    runtime_config = config.get('runtime', {})
    
    # Dataset path and pattern
    mat_folder = data_input.get('path', 'datasets')
    image_pattern = data_input.get('image_type', 'envelope_flow*.mat')
    
    # Resolve dataset path correctly
    # Config paths are relative to root, but we might be running from RAFT/ directory
    import os
    if mat_folder.startswith('RAFT/'):
        # Path is like "RAFT/datasets" from root
        # If we're in RAFT directory, the datasets folder should be at "datasets"
        # Try multiple resolution strategies
        possible_paths = [
            'datasets',  # Most common: if datasets is in RAFT/
            os.path.join('..', mat_folder),  # Go up from RAFT/ to root, then into RAFT/datasets
        ]
        
        # Also try resolving from config file location
        config_path = getattr(args, 'config_path', None)
        if config_path:
            config_dir = os.path.dirname(os.path.abspath(config_path))
            possible_paths.append(os.path.join(config_dir, mat_folder))
        
        # Find the first path that exists
        for path in possible_paths:
            if os.path.exists(path):
                mat_folder = path
                break
    
    # Image size (nested under data_input in config)
    image_resize = data_input.get('image_resize', {})
    width = image_resize.get('width', 900)
    height = image_resize.get('height', 900)
    image_size = (width, height)
    
    # Normalization settings
    normalization = {
        'type': normalization_config.get('type', 'global_minmax'),
        'clip_min': normalization_config.get('clip_min', 0.0),
        'clip_max': normalization_config.get('clip_max', 255.0)
    }
    
    # Number of workers
    num_workers = runtime_config.get('num_workers', 4)

    train_dataset = MatFileDataset(
        mat_folder=mat_folder,
        image_pattern=image_pattern,
        image_size=image_size,
        normalization=normalization
    )

    train_loader = data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        pin_memory=False,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True
    )

    print('Training with %d image pairs' % len(train_dataset))
    print(f'Dataset path: {mat_folder}')
    print(f'Image pattern: {image_pattern}')
    print(f'Image size: {image_size}')
    print(f'Normalization: {normalization["type"]}')
    print(f'Num workers: {num_workers}')
    return train_loader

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
        self.channel_sources = channel_sources if channel_sources else None
        self.image_size = image_size
        self.normalization = normalization or {'type': 'global_minmax', 'clip_min': 0.0, 'clip_max': 255.0}

        self.init_seed = False
        self.is_test = False

        # If channel_sources is specified, use multi-channel loading
        if self.channel_sources and len(self.channel_sources) > 0:
            # Load files for each channel pattern
            self.channel_files = []
            for pattern in self.channel_sources:
                files = sorted(
                    glob(osp.join(mat_folder, pattern)),
                    key=numeric_sort_key
                )
                if len(files) < 2:
                    raise RuntimeError(f"Need at least 2 MAT files for pattern: {pattern}")
                self.channel_files.append(files)
            
            # Verify all channels have the same number of files
            num_files = len(self.channel_files[0])
            for i, files in enumerate(self.channel_files):
                if len(files) != num_files:
                    raise RuntimeError(
                        f"Channel {i} has {len(files)} files, but channel 0 has {num_files} files. "
                        f"All channels must have the same number of files."
                    )
            
            # Create image pairs: each pair contains lists of files for each channel
            # Format: [([ch0_file1, ch1_file1, ch2_file1], [ch0_file2, ch1_file2, ch2_file2]), ...]
            self.image_list = [
                (
                    [files[i] for files in self.channel_files],
                    [files[i + 1] for files in self.channel_files]
                )
                for i in range(num_files - 1)
            ]
        else:
            # Default: single pattern, same image for all channels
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

    def _load_mat_single_channel(self, path):
        """
        Load a single channel (2D array) from a .mat file.
        Used internally for multi-channel loading.
        """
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

        # Resize to configured dimensions
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_LINEAR)
        
        # Ensure 2D
        if img.ndim == 3:
            img = img[:, :, 0]
        
        return img

    def _load_mat(self, path):
        """
        Load image from .mat file. Returns RGB [H, W, 3] if not using channel_sources,
        or 2D [H, W] if using channel_sources.
        """
        img = self._load_mat_single_channel(path)
        
        # Convert grayscale to RGB if not using channel_sources
        if not self.channel_sources and img.ndim == 2:
            img = np.tile(img[..., None], (1, 1, 3))
        
        return img
    
    def _load_image_channels(self, file_paths):
        """
        Load image from multiple files, one for each channel.
        
        Args:
            file_paths: List of file paths, one for each channel (R, G, B)
        
        Returns:
            Combined image array [H, W, 3]
        """
        channels = []
        for file_path in file_paths:
            # Load single channel (2D array)
            img = self._load_mat_single_channel(file_path)
            channels.append(img)
        
        # Stack channels: [H, W, 3]
        combined = np.stack(channels, axis=2)
        return combined

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):

        if self.is_test:
            if self.channel_sources:
                # Multi-channel: file_list is a list of files
                img1 = self._load_image_channels(self.image_list[index][0])
                img2 = self._load_image_channels(self.image_list[index][1])
            else:
                # Single pattern: file_list is a single file path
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

        # Load images based on whether we're using multi-channel sources
        if self.channel_sources:
            # Multi-channel: f1 and f2 are lists of file paths
            img1 = self._load_image_channels(f1)
            img2 = self._load_image_channels(f2)
        else:
            # Single pattern: f1 and f2 are single file paths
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
    channel_sources = data_input.get('channel_sources', None)
    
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
        channel_sources=channel_sources,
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
    if channel_sources:
        print(f'Channel sources: {channel_sources}')
        print(f'Using multi-channel input: {len(channel_sources)} channels')
    else:
        print(f'Image pattern: {image_pattern}')
        print(f'Using single pattern (same image for all 3 channels)')
    print(f'Image size: {image_size}')
    print(f'Normalization: {normalization["type"]}')
    print(f'Num workers: {num_workers}')
    return train_loader

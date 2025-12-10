#!/usr/bin/env python3

import sys
sys.path.append('core')

import argparse
import os
import re
import glob
import cv2
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from raft import RAFT
from utils.utils import InputPadder


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def numeric_sort(files):
    def extract_num(f):
        m = re.search(r'(\d+)', os.path.basename(f))
        return int(m.group(1)) if m else 1e9
    return sorted(files, key=extract_num)


def load_image(imfile):
    if imfile.endswith('.mat'):
        mat = scipy.io.loadmat(imfile)
        key = [k for k in mat.keys() if not k.startswith('__')][0]
        img = mat[key].astype(np.float32)

        # normalize to [0,255]
        img -= img.min()
        img /= (img.max() + 1e-6)
        img *= 255.0
        img = img.astype(np.uint8)

        # grayscale to rgb
        if img.ndim == 2:
            img = np.stack([img]*3, axis=-1)
    else:
        raise ValueError("Only .mat files supported for ultrasound demo")

    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def save_gif(frames, cmap, name, out_prefix):
    imgs = []
    vmin = min(f.min() for f in frames)
    vmax = max(f.max() for f in frames)

    for f in frames:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(f, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.axis('off')

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        buf = buf.reshape((h, w, 4))
        img = buf[:, :, 1:4]  # ARGB → RGB

        imgs.append(img)
        plt.close(fig)

    out_path = f"{out_prefix}_{name}.gif"
    imageio.mimsave(out_path, imgs, duration=0.15)
    print(f"Saved {out_path}")


def demo(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model, map_location='cpu'))

    model = model.module
    model.to(DEVICE)
    model.eval()

    files = glob.glob(os.path.join(args.path, '*.mat'))
    files = numeric_sort(files)
    files = files[:args.max_frames]

    if len(files) < 2:
        raise RuntimeError("Need at least 2 frames")

    frames_x, frames_y, frames_mag = [], [], []

    with torch.no_grad():
        for f1, f2 in zip(files[:-1], files[1:]):
            image1 = load_image(f1)
            image2 = load_image(f2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(
                image1, image2,
                iters=args.iters,
                test_mode=True
            )

            flow = flow_up[0].permute(1, 2, 0).cpu().numpy()
            fx, fy = flow[..., 0], flow[..., 1]
            mag = np.sqrt(fx**2 + fy**2)

            frames_x.append(fx)
            frames_y.append(fy)
            frames_mag.append(mag)

    save_gif(frames_x, 'RdBu', 'disp_x', args.out)
    save_gif(frames_y, 'RdBu', 'disp_y', args.out)
    save_gif(frames_mag, 'hot',  'disp_mag', args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='restore checkpoint')
    parser.add_argument('--path', required=True, help='dataset for evaluation')
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--max_frames', type=int, default=40)
    parser.add_argument('--out', default='raft_ultrasound')
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    if args.model and 'small' in args.model.lower() and not args.small:
        args.small = True
        print("Detected small model from checkpoint filename")

    demo(args)

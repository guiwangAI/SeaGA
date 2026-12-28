"""Render a single world-to-camera pose from a deployed SeaGA scene."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from seaga.io import js
from seaga.rendering.renderer import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('pose', type=Path)
    parser.add_argument('image', type=Path)
    args = parser.parse_args()
    pose = js(args.pose)
    model = load(args.model)
    frame = model.draw(pose['R'], pose['t'])
    if not torch.isfinite(frame).all():
        raise ValueError('The renderer produced non-finite colors.')
    rgb = (frame.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    Image.fromarray(rgb).save(args.image)


if __name__ == '__main__':
    main()

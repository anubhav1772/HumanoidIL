"""Validate a manifest and exercise batched current/next/terminal references without Isaac Sim."""
import argparse
import json
from pathlib import Path

import torch

from humanoid_il.motion.motion_library import MotionLibrary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--episode-steps', type=int, default=200)
    parser.add_argument('--sample-count', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error('--sample-count must be positive')
    library = MotionLibrary(args.manifest, args.device, episode_steps=args.episode_steps)
    generator = torch.Generator(device=library.device).manual_seed(args.seed)
    ids, frames = library.sample_windows(args.sample_count, generator)
    current = library.lookup(ids, frames)
    library.lookup(ids, frames + 1)
    library.lookup(ids, frames + args.episode_steps)
    result = library.summary()
    result.update(status='complete', sample_count=args.sample_count, seed=args.seed,
                  sample_histogram=torch.bincount(ids, minlength=library.num_motions).cpu().tolist(),
                  batch_shapes={key: list(value.shape) for key, value in current.items()})
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    print(report, end='')
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(report)


if __name__ == '__main__':
    main()

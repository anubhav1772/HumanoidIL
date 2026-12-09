"""Offline CLI: validate, filter and export expert data for behaviour cloning."""
import argparse
from pathlib import Path

from humanoid_il.dataset.preprocessing import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('datasets/expert'))
    parser.add_argument('--manifest', type=Path, required=True, help='review_manifest.json from the v2 diagnostic report')
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the raw dataset root')
    parser.add_argument('--approve-train-episode', type=int, nargs='+', default=[], help='Explicitly approved candidate episode IDs; train only')
    parser.add_argument('--reason', help='Reason for newly approved exclusions')
    parser.add_argument('--batch-rows', type=int, default=4096)
    args = parser.parse_args()
    output = prepare(args.dataset_root, args.output, args.manifest, args.approve_train_episode, args.reason, args.batch_rows)
    print(f'Prepared dataset: {output}\nPreprocessing audit: {output / "report.html"}')


if __name__ == '__main__':
    main()

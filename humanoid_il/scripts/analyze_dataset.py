"""Run offline: python -m humanoid_il.scripts.analyze_dataset --help."""
import argparse
from pathlib import Path

from humanoid_il.dataset.statistics import analyze_split
from humanoid_il.dataset.report import write_report


def main():
    parser = argparse.ArgumentParser(description='Profile G1 expert demonstrations and generate a portable HTML report')
    parser.add_argument('--dataset-root', type=Path, default=Path('datasets/expert'))
    parser.add_argument('--output', type=Path, default=Path('outputs/dataset_analysis/g1_expert_v1'))
    parser.add_argument('--splits', nargs='+', choices=['train','validation','test'], default=['train','validation','test'])
    parser.add_argument('--sample-size', type=int, default=30000)
    parser.add_argument('--temporal-envs', type=int, default=16)
    parser.add_argument('--action-limit', type=float, default=100.0, help='Raw action clipping threshold; verify against environment config')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.sample_size < 2 or args.temporal_envs < 1:
        parser.error('sample-size must be >= 2 and temporal-envs must be >= 1')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output directory is not empty; choose a new directory')
    results, samples = {}, {}
    for split in args.splits:
        results[split], samples[split] = analyze_split(args.dataset_root / split, args.sample_size, args.temporal_envs, args.seed, args.action_limit)
    first = next(iter(results.values()))['metadata']
    for r in results.values():
        for key in ('task','obs_dim','action_dim','history_length','policy_dt','observation_joint_names','action_joint_names','checkpoint_sha256','action_scale'):
            if r['metadata'][key] != first[key]:
                raise ValueError(f'Dataset split compatibility mismatch: {key}')
    write_report(args.output, results, samples)
    print(f'Report: {args.output / "report.html"}')


if __name__ == '__main__':
    main()

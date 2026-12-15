"""Create a reusable operator calibration from two pose-only recordings."""
import argparse
import json
from pathlib import Path

from humanoid_il.teleoperation.calibration import calibrate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--standing', type=Path, required=True)
    p.add_argument('--tpose', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--confidence', type=float, default=0.7)
    p.add_argument('--min-valid', type=float, default=0.9)
    args = p.parse_args()
    if args.output.exists() or args.output.suffix != '.json':
        p.error('--output must be a new .json file')
    result = calibrate(args.standing, args.tpose, args.confidence, args.min_valid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Bone                         Standing (m)  T-pose (m)   Change (%)')
    for k, v in result['bone_length_m'].items():
        print(f"{k:28s} {v:12.4f} {result['tpose_bone_length_m'][k]:11.4f} {result['cross_pose_length_change_pct'][k]:12.2f}")
    print('Arm angles:', result['arm_angles_deg'])
    for warning in result['warnings']:
        print('WARNING:', warning)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()

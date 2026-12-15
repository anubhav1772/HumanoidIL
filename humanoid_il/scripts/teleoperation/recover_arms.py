"""Recover arm targets from a previously filtered skeleton, without a camera."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from humanoid_il.teleoperation.arm_recovery import recover_motion, recovery_report
from humanoid_il.teleoperation.skeleton import SEGMENT_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-hold-s',type=float,default=.5)
    p.add_argument('--max-speed-deg-s',type=float,default=240.)
    args=p.parse_args()
    if args.output.exists():
        p.error('--output must be a fresh directory')
    path=args.motion/'skeleton.npz' if args.motion.is_dir() else args.motion
    with np.load(path,allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    if tuple(arrays['segment_names'])!=SEGMENT_NAMES or int(arrays['filter_schema_version'])!=1 or 'input_segment_status' in arrays:
        p.error('Expected original M4.4 filtered skeleton schema 1')
    cal=json.loads(args.calibration.read_text())
    stamps=arrays['timestamp_ns']
    out=recover_motion(arrays,stamps,cal,args.max_hold_s,args.max_speed_deg_s)
    report=recovery_report(arrays,out,stamps,cal)
    report.update(max_hold_s=args.max_hold_s,max_local_swing_deg_s=args.max_speed_deg_s,
                  input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
                  status_codes={'missing':0,'measured':1,'held_landmarks':2,'parent_relative_recovered':3,'rate_limited_or_inherited':4},physics_validated=False)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'skeleton.npz',**out,arm_recovery_schema_version=1)
    (args.output/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f"Complete frames: measured={report['input_measured_complete']:.2%}, before={report['before_complete']:.2%}, after={report['after_complete']:.2%}")
    print(f"{'Segment':24s} {'Measured':>9s} {'Available':>9s} {'Recovered':>9s} {'Limited':>9s} {'Restarts':>8s} {'In p95':>9s} {'Out p95':>9s}")
    for name,r in report['segments'].items():
        if 'arm' not in name: continue
        a,b=r['input_p95_deg_s'],r['output_p95_deg_s']
        print(f"{name:24s} {r['measured']:9.2%} {r['available']:9.2%} {r['recovered']:9.2%} {r['limited_or_inherited']:9.2%} {r['restarts']:8d} " + (f'{a:9.2f} {b:9.2f}' if a is not None else '      n/a       n/a'))
    print('P95 world orientation speeds on matched adjacent measured inputs; cap applies to local swing only.')
    print(f"Max fixed bone error: {max(v for v in report['corrected_bone_max_error_mm'].values() if v is not None):.9f} mm")
    print(f'Saved {args.output}')


if __name__=='__main__':
    main()

"""Summarize the completed HumanoidIL BC benchmark (standard library only)."""
import argparse
import csv
import json
from pathlib import Path

SCENARIOS = {
    'standing': [0., 0., 0.], 'slow': [.2, 0., 0.], 'forward': [.5, 0., 0.],
    'fast': [1., 0., 0.], 'backward': [-.3, 0., 0.], 'lateral': [0., .3, 0.],
    'turn': [0., 0., .5], 'combined': [.5, .2, .3],
    'random_clean': None, 'random_default': None,
}
POLICIES = ('expert', 'e2_long', 'full')
METRICS = ('transitions', 'completed_episodes', 'timeout_count', 'premature_count',
           'timeout_fraction_completed', 'partial_episodes', 'mean_completed_return',
           'mean_completed_length', 'mean_step_reward', 'planar_velocity_rmse',
           'yaw_rate_rmse', 'max_raw_action', 'action_limit_exceedances', 'raw_action_delta_rms')
DIAGNOSTICS = ('online_mse', 'online_rmse', 'checkpoint_validation_mse',
               'online_to_checkpoint_validation_mse_ratio', 'max_transition_mse',
               'pre_failure_samples', 'pre_failure_mse', 'other_mse', 'expert_max_raw_action')


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(root):
    rows, joints, errors = [], [], []
    hashes, settings = {}, None
    for scenario, velocity in SCENARIOS.items():
        for policy in POLICIES:
            path = root / scenario / policy
            try:
                run, metrics = (read_json(path / name) for name in ('run.json', 'metrics.json'))
                require(run['status'] == 'complete', f"status={run['status']}")
                require(run['policy'] == ('expert' if policy == 'expert' else 'student'), 'policy mismatch')
                require(run['fixed_velocity'] == velocity and run['clean'] == (scenario != 'random_default'), 'scenario mismatch')
                current = (run['seed'], run['num_envs'], run['requested_steps'], run['runtime_contract'])
                require(settings is None or settings == current, 'benchmark settings differ')
                require(metrics['steps'] == current[2] and metrics['transitions'] == current[1] * current[2], 'transition count mismatch')
                require(metrics['completed_episodes'] == metrics['timeout_count'] + metrics['premature_count'], 'episode count mismatch')
                require(policy not in hashes or hashes[policy] == run['checkpoint_sha256'], 'checkpoint changed between scenarios')
                for name in ('steps.csv', 'episodes.csv'):
                    require((path / name).stat().st_size > 0, f'empty {name}')
                row = dict(scenario=scenario, policy=policy, seed=current[0], clean=run['clean'],
                           num_envs=current[1], steps=current[2], checkpoint_sha256=run['checkpoint_sha256'])
                row.update({key: metrics[key] for key in METRICS})
                row['premature_per_100k_transitions'] = 1e5 * metrics['premature_count'] / metrics['transitions']
                joint_rows = []
                if policy != 'expert':
                    require(run['expert_disagreement'], 'missing enabled disagreement diagnostic')
                    require(run['reference_expert_checkpoint_sha256'] == hashes.get('expert'), 'reference expert mismatch')
                    diagnostic = read_json(path / 'disagreement.json')
                    for key in ('transitions', 'premature_count', 'timeout_count'):
                        require(diagnostic[key] == metrics[key], f'diagnostic {key} mismatch')
                    row.update({key: diagnostic[key] for key in DIAGNOSTICS})
                    row.update({f'transition_mse_{key}': diagnostic['per_transition_mse_percentiles'][key] for key in ('p50', 'p95', 'p99', 'p99.9')})
                    with (path / 'disagreement_joints.csv').open(newline='') as f:
                        joint_rows = [dict(scenario=scenario, policy=policy, joint=r['joint'], rmse=float(r['rmse'])) for r in csv.DictReader(f)]
                    require([r['joint'] for r in joint_rows] == current[3]['action_joint_names'], 'joint order mismatch')
                    require((path / 'disagreement.npz').stat().st_size > 0, 'empty disagreement.npz')
                rows.append(row)
                joints.extend(joint_rows)
                hashes[policy], settings = run['checkpoint_sha256'], current
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f'{scenario}/{policy}: {exc}')
    if errors:
        raise SystemExit('Benchmark incomplete or inconsistent:\n' + '\n'.join(errors))
    return rows, joints


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, joints = collect(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / 'benchmark_summary.csv', rows)
    write_csv(args.output / 'benchmark_joints.csv', joints)
    print(f"{'Scenario':<17} {'Policy':<9} {'Premature':>10} {'Timeout %':>10} {'Vel RMSE':>10} {'Yaw RMSE':>10} {'Online MSE':>11}")
    for r in rows:
        timeout = 'N/A' if r['timeout_fraction_completed'] is None else f"{100*r['timeout_fraction_completed']:.2f}"
        online = '-' if r['policy'] == 'expert' else f"{r['online_mse']:.6f}"
        print(f"{r['scenario']:<17} {r['policy']:<9} {r['premature_count']:>10} {timeout:>10} {r['planar_velocity_rmse']:>10.4f} {r['yaw_rate_rmse']:>10.4f} {online:>11}")
    print('\nPooled failure counts (all scenarios; not an estimate of deployment reliability):')
    for policy in POLICIES:
        subset = [r for r in rows if r['policy'] == policy]
        failures = sum(r['premature_count'] for r in subset)
        transitions = sum(r['transitions'] for r in subset)
        print(f'{policy:<9}: {failures} premature terminations / {transitions:,} transitions ({1e5*failures/transitions:.3f} per 100k)')
    print(f'\nSaved {len(rows)} rollouts and {len(joints)} joint rows to {args.output}')


if __name__ == '__main__':
    main()

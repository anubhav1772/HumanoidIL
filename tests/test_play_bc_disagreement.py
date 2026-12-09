"""Exercise the playback integration without Isaac Lab using mock policies and environment."""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PlaybackTest(unittest.TestCase):
    def test_playback(self):
        playback = load_module('playback', ROOT/'humanoid_il/scripts/bc/play_bc.py')
        diag = load_module('diagnostic', ROOT/'humanoid_il/evaluation/disagreement.py')
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt, expert = root/'student.pt', root/'expert.pt'
                ckpt.write_bytes(b'student')
                expert.write_bytes(b'expert')
                student_obs, expert_obs, executed = [], [], []
                ns = types.SimpleNamespace

                class Launcher:
                    @staticmethod
                    def add_app_launcher_args(parser):
                        pass

                    def __init__(self, args):
                        self.app = ns(is_running=lambda: True, close=lambda: None)

                class Env:
                    num_envs, num_actions, step_dt, device = 2, 2, 0.02, 'cpu'
                    action_scale, clip_actions = 0.25, 100.0
                    action_control_joint_ids = [0, 1]
                    cfg = ns(robot=ns(actor_obs_history_length=1))
                    robot = ns(data=ns(joint_names=['a', 'b'], root_lin_vel_b=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3), root_pos_w=torch.zeros(2, 3)))
                    command_generator = ns(command=torch.zeros(2, 3))
                    wb_command_generator = ns(command=torch.zeros(2, 10))
                    time_out_buf = torch.zeros(2, dtype=torch.bool)

                    def __init__(self):
                        self.obs = torch.zeros(2, 3)

                    def get_observations(self):
                        return self.obs, None

                    def step(self, actions):
                        executed.append(actions.clone())
                        self.obs.add_(1)  # emulate simulator reusing an observation buffer
                        return self.obs, torch.ones(2), torch.zeros(2, dtype=torch.bool), None

                class Metrics:
                    def __init__(self, *args):
                        self.rows = []

                    def update(self, *args):
                        self.rows.append(1)

                    def summary(self):
                        return dict(mean_step_reward=1., timeout_count=0, premature_count=0, planar_velocity_rmse=0., max_raw_action=1.)

                    def save_csv(self, output):
                        pass

                def add_args(parser):
                    for name, kw in [('task', dict(default='g1_loco')), ('checkpoint', dict(type=Path)), ('num_envs', dict(type=int)), ('seed', dict(type=int)), ('steps', dict(type=int)), ('clean', dict(action='store_true'))]:
                        parser.add_argument('--'+name, **kw)

                def student(obs):
                    student_obs.append(obs.clone())
                    return torch.ones(2, 2)

                def expert_policy(obs):
                    expert_obs.append(obs.clone())
                    return torch.full((2, 2), 3.)

                state = dict(dataset_contract=dict(source_contract=dict(checkpoint_sha256=hashlib.sha256(expert.read_bytes()).hexdigest())), epoch=1, validation=dict(mse=0.5))
                modules = {
                    'isaaclab.app': ns(AppLauncher=Launcher),
                    'humanoid_il.scripts.expert.expert_env': ns(add_expert_args=add_args, make_env=lambda *a, **k: Env()),
                    'humanoid_il.evaluation.contract': ns(check_contract=lambda *a: None),
                    'humanoid_il.evaluation.rollout': ns(RolloutMetrics=Metrics),
                    'humanoid_il.evaluation.disagreement': diag,
                    'humanoid_il.expert.rl_expert': ns(RLExpert=lambda *a, **k: expert_policy),
                    'humanoid_il.scripts.bc.common': ns(restore_model=lambda *a: (student, state)),
                }
                argv = ['play_bc', '--checkpoint', str(ckpt), '--output', str(root/'out'), '--num_envs', '2', '--steps', '3', '--reference-expert-checkpoint', str(expert)]
                if enabled:
                    argv.append('--expert-disagreement')
                with patch.dict(sys.modules, modules), patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                    playback.main()
                self.assertEqual(len(executed), 3)
                for a in executed:
                    torch.testing.assert_close(a, torch.ones(2, 2))
                report = root/'out/disagreement.json'
                self.assertEqual(report.exists(), enabled)
                if enabled:
                    self.assertEqual(len(expert_obs), 3)
                    for a, b in zip(student_obs, expert_obs):
                        torch.testing.assert_close(a, b)
                    r = json.loads(report.read_text())
                    self.assertEqual(r['online_mse'], 4.)
                    self.assertEqual(r['online_to_checkpoint_validation_mse_ratio'], 8.)
                    self.assertEqual(r['transitions'], 6)
                else:
                    self.assertEqual(expert_obs, [])


if __name__ == '__main__':
    unittest.main()

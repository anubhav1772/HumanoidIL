import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from humanoid_il.scripts.bc import compare_bc as c


class TestComparison(unittest.TestCase):
    def pair(self):
        base = dict(seed=2028, clean=True, fixed_velocity=[.5, 0., 0.], num_envs=1, requested_steps=105,
                    runtime_contract={'policy_dt': .02}, raw_action_limit=100.)
        expert = dict(run={**base, 'checkpoint_sha256': 'teacher'}, metrics={'steps': 105})
        student = dict(run={**base, 'expert_training_checkpoint_sha256': 'teacher', 'checkpoint_epoch': 20}, metrics={'steps': 105})
        return expert, student

    def test_contract(self):
        e, s = self.pair()
        c.validate_pair(e, s)
        s['run']['seed'] = 1
        with self.assertRaisesRegex(ValueError, 'seed'):
            c.validate_pair(e, s)
        s['run']['seed'] = 2028
        s['run']['expert_training_checkpoint_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'teacher'):
            c.validate_pair(e, s)

    def test_record_command(self):
        args = SimpleNamespace(video_steps=100, video_stride=2, seed=2028, device='cuda:0', clean=True, random_velocity=False, velocity=[.5,0.,0.])
        with patch.object(c, 'execute') as execute:
            c.record('student', Path('best.pt'), Path('out'), args)
        command = execute.call_args.args[0]
        self.assertEqual(command[command.index('--steps')+1], 105)
        self.assertEqual(command[command.index('--num_envs')+1], '1')
        self.assertIn('--clean', command)
        self.assertNotIn('--visualizer', command)

    def test_report_and_nullable_metrics(self):
        e, s = self.pair()
        for rollout in (e, s):
            rollout['metrics'].update({key: None if key == 'timeout_fraction_completed' else 0.2 for key, _ in c.METRICS})
            rollout['rows'] = [dict(time_s=.02, actual_vx=.4, actual_vy=0, actual_yaw=0, command_vx=.5,
                                    command_vy=0, command_yaw=0, planar_velocity_rmse=.1, yaw_rate_rmse=0)]
        table = c.metric_table(e, s)
        self.assertIsNone(table[-1]['student_minus_expert'])
        with tempfile.TemporaryDirectory() as tmp:
            c.write_report(Path(tmp), e, s, table, dict(frames=50, fps=25, duration=2.))
            report = (Path(tmp)/'report.html').read_text()
            self.assertIn('comparison.mp4', report)
            self.assertIn('N/A', report)
            self.assertIn('Forward velocity', report)

    def test_video_mismatch(self):
        a = dict(width=1280,height=720,fps=25,frames=50,duration=2.)
        with patch.object(c,'probe',side_effect=[a,{**a,'frames':49}]):
            with self.assertRaisesRegex(ValueError,'frames'):
                c.validate_video_pair('a','b')


if __name__ == '__main__':
    unittest.main()

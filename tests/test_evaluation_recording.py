import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from humanoid_il.motion.evaluation_recording import record_evaluation, select_recordings
from humanoid_il.motion.multi_tracking_training import stratified_assignments


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.lib = SimpleNamespace(num_motions=1, device='cpu', episode_steps=500,
                                   clips=[dict(id=0, name='walk', start_frame=100, end_frame=1001)])
        ids, starts = stratified_assignments(self.lib, 3)
        self.rows = [dict(env=i, motion_id=int(ids[i]), start_frame=int(starts[i]),
                          steps=500 if i != 1 else 301, completed=i != 1, failed=i == 1) for i in range(3)]

    def test_selection(self):
        picks = select_recordings(self.lib.clips, self.rows, 500)
        self.assertEqual([(outcome, row['env']) for _, outcome, row in picks], [('completed', 0), ('failed', 1)])
        picks = select_recordings(self.lib.clips, self.rows[:1], 500)
        self.assertEqual(len(picks), 1)

    def test_replay_first_terminal_and_metadata(self):
        lib = self.lib
        class Env:
            library=lib
            num_envs=3
            max_episode_length=500
            physics_steps=2000
            all_ids=torch.arange(3)
            record_env=None
            def reset(self, ids, start_frames, motion_ids):
                self.index = start_frames.clone(); self.t=0; self.ids=motion_ids
            def get_observations(self):
                return torch.zeros(3, 214), {}
            def state(self):
                return {}
            def reference(self, index):
                return {}
            def step(self, actions):
                self.t+=1; self.physics_steps+=4; self.index+=1
                terminal = 301 if self.record_env==1 else 500
                done=torch.zeros(3,dtype=torch.bool)
                done[self.record_env] = self.t==terminal
                self.recorded_transition=dict(frame=int(self.index[self.record_env]), failed=self.record_env==1 and self.t==terminal,
                                              completed=self.record_env==0 and self.t==terminal)
                return self.get_observations()[0], None, done, dict(motion_ids=self.ids)
        def save(out, env, frames, transitions, checkpoint, clip):
            self.assertEqual(len(frames),len(transitions)+1)
            self.assertEqual([x['frame'] for x in frames],list(range(frames[0]['frame'],frames[0]['frame']+len(frames))))
            return dict(steps=len(transitions),completed=transitions[-1]['completed'],failed=transitions[-1]['failed'])
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp); episodes=output/'episodes.json'; episodes.write_text(json.dumps(self.rows))
            (output/'metrics.json').write_text('original metrics')
            env=Env()
            with patch('humanoid_il.motion.evaluation_recording.snapshot', side_effect=lambda env,i,*_:dict(frame=int(env.index[i]))), \
                    patch('humanoid_il.motion.evaluation_recording.recording_for_motion',side_effect=save):
                report=record_evaluation(env,lambda obs: torch.zeros(3,29),output,'model.pt',3)
            self.assertEqual(report['replay_physics_steps'],4*(500+301))
            self.assertEqual([r['replay_completed'] for r in report['recordings']],[True,False])
            self.assertEqual([r['replay_steps'] for r in report['recordings']],[500,301])
            self.assertIsNone(env.record_env)
            self.assertEqual(json.loads(episodes.read_text()),self.rows)
            self.assertEqual((output/'metrics.json').read_text(),'original metrics')
            self.assertTrue((output/'recordings.json').is_file())

    def test_assignment_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp); self.rows[0]['start_frame']+=1
            (output/'episodes.json').write_text(json.dumps(self.rows))
            env=SimpleNamespace(library=self.lib,num_envs=3)
            with self.assertRaisesRegex(ValueError,'assignment mismatch'):
                record_evaluation(env,None,output,'model.pt',3)


if __name__=='__main__':
    unittest.main()

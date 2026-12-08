from pathlib import Path

import numpy as np


class DemonstrationBuffer:
    """Bounded in-memory buffer. Each shard contains flattened [time, env] rows."""

    def __init__(self, output_dir, num_envs, obs_dim, action_dim, chunk_steps=100):
        if min(num_envs, obs_dim, action_dim, chunk_steps) <= 0:
            raise ValueError("Buffer dimensions must be positive")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.n = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.chunk_steps = chunk_steps
        self.episode_id = np.arange(num_envs, dtype=np.int64)
        self.episode_step = np.zeros(num_envs, dtype=np.int64)
        self.records = []
        self.shard = 0
        self.total = 0
        self.done_count = 0
        self.timeout_count = 0

    def append(self, obs, expert_action, executed_action, reward, done, timeout, teacher_control=None):
        n = self.n
        row = {
            "observation": np.array(obs, dtype=np.float32, copy=True),
            "expert_action": np.array(expert_action, dtype=np.float32, copy=True),
            "executed_action": np.array(executed_action, dtype=np.float32, copy=True),
            "reward": np.array(reward, dtype=np.float32, copy=True).reshape(-1),
            "done": np.array(done, dtype=bool, copy=True).reshape(-1),
            "timeout": np.array(timeout, dtype=bool, copy=True).reshape(-1),
            "teacher_control": np.ones(n, dtype=bool) if teacher_control is None else np.array(teacher_control, dtype=bool, copy=True).reshape(-1),
            "episode_id": self.episode_id.copy(),
            "episode_step": self.episode_step.copy(),
            "env_id": np.arange(n, dtype=np.int64),
        }
        expected = {"observation": (n, self.obs_dim), "expert_action": (n, self.action_dim), "executed_action": (n, self.action_dim)}
        for key, value in row.items():
            if value.shape != expected.get(key, (n,)):
                raise ValueError(f"Invalid {key} shape: {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite {key}")
        if np.any(row["timeout"] & ~row["done"]):
            raise ValueError("Timeout must imply done in this environment")
        self.records.append(row)
        self.total += n
        self.done_count += int(row["done"].sum())
        self.timeout_count += int(row["timeout"].sum())
        # Auto-reset: the next observation for a done environment begins a new episode.
        self.episode_id += n * row["done"]
        self.episode_step = np.where(row["done"], 0, self.episode_step + 1)
        if len(self.records) == self.chunk_steps:
            self.flush()

    def flush(self):
        if not self.records:
            return
        arrays = {key: np.concatenate([r[key] for r in self.records], axis=0) for key in self.records[0]}
        path = self.output_dir / f"shard_{self.shard:06d}.npz"
        with path.with_suffix(".tmp").open("wb") as file:
            np.savez(file, **arrays)
        path.with_suffix(".tmp").replace(path)
        self.records.clear()
        self.shard += 1

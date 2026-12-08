import argparse
import json
from pathlib import Path

import numpy as np


def inspect(path):
    meta = json.loads((path / "metadata.json").read_text())
    n, d, a = meta["num_envs"], meta["obs_dim"], meta["action_dim"]
    expected_id = np.arange(n)
    expected_step = np.zeros(n, dtype=np.int64)
    total = done_count = timeout_count = 0
    files = sorted(path.glob("shard_*.npz"))
    if not files or len(files) != meta["shards"]:
        raise ValueError("Missing or inconsistent shards")
    for i, file in enumerate(files):
        if file.name != f"shard_{i:06d}.npz":
            raise ValueError("Non-contiguous shard numbering")
        with np.load(file, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
            obs, expert, executed = data["observation"], data["expert_action"], data["executed_action"]
            m = len(obs)
            if m == 0 or m % n or obs.shape != (m, d) or expert.shape != (m, a) or executed.shape != (m, a):
                raise ValueError(f"Invalid shapes in {file}")
            for key in data:
                if len(data[key]) != m or not np.isfinite(data[key]).all():
                    raise ValueError(f"Invalid field {key} in {file}")
            if not np.array_equal(expert, executed) or not data["teacher_control"].all():
                raise ValueError("Expert-only data contains non-expert controls")
            for t in range(0, m, n):
                sl = slice(t, t + n)
                done, timeout = data["done"][sl], data["timeout"][sl]
                if not np.array_equal(data["env_id"][sl], np.arange(n)) or not np.array_equal(data["episode_id"][sl], expected_id) or not np.array_equal(data["episode_step"][sl], expected_step):
                    raise ValueError("Episode continuity mismatch")
                if np.any(timeout & ~done):
                    raise ValueError("Invalid timeout flag")
                expected_id += n * done
                expected_step = np.where(done, 0, expected_step + 1)
                done_count += int(done.sum())
                timeout_count += int(timeout.sum())
            total += m
    if total != meta["transitions"] or total != meta["completed_steps"] * n:
        raise ValueError("Transition count mismatch")
    print(f"Status: {meta['status']} | transitions: {total} | done: {done_count} | timeout: {timeout_count} | non-timeout resets: {done_count - timeout_count}")
    print("Dataset shape, finite values, expert labels and episode continuity checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    inspect(parser.parse_args().path)

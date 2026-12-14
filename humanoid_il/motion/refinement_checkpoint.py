"""Learning-state continuation for M3.3.1 (trusted local RSL-RL checkpoints).

Simulator state and global RNG streams are deliberately not restored.
"""
import json
import math
import os
from pathlib import Path

import torch

STATE_KEY = 'humanoidil_refinement'
SCHEMA = 'humanoidil_refinement_checkpoint_v1'
CONFIG_KEYS = ('adaptive_sampling', 'refine_exploration', 'sampling_alpha', 'sampling_beta',
               'sampling_exponent', 'sampling_min_duration', 'refine_std', 'std_min', 'std_max',
               'refine_entropy', 'refine_lr')


def learning_config(cfg):
    return {k: cfg[k] for k in CONFIG_KEYS}


def validate_refinement_resume(checkpoint, cfg, num_envs, seed):
    old = json.loads((Path(checkpoint).parent/'config.json').read_text())
    prior = old.get('refinement', {})
    if bool(prior.get('adaptive_sampling')) != bool(cfg['adaptive_sampling']) or bool(prior.get('refine_exploration')) != bool(cfg['refine_exploration']):
        raise ValueError('Resume must retain adaptive-sampling and refine-exploration settings; use warm-start for changed training')
    if cfg['adaptive_sampling'] or cfg['refine_exploration']:
        if learning_config(prior) != learning_config(cfg):
            raise ValueError('Resume refinement hyperparameters mismatch')
        env = old['environment']
        if env['num_envs'] != num_envs or env['seed'] != seed:
            raise ValueError('Refined resume requires same training environment count and seed')


def sampler_state(sampler):
    return dict(names=[c['name'] for c in sampler.library.clips], horizon=sampler.horizon,
                device_type=torch.device(sampler.device).type,
                hyperparameters=[sampler.alpha, sampler.beta, sampler.exponent, sampler.min_duration],
                **{k: getattr(sampler, k).detach().cpu().clone() for k in
                   ('duration', 'probabilities', 'episode_count', 'length_sum', 'total_episodes')},
                generator_state=sampler.generator.get_state().cpu().clone())


def restore_sampler(sampler, state, legacy=False):
    expected = sampler_state(sampler)
    for key in ('names', 'horizon', 'device_type', 'hyperparameters'):
        if state.get(key) != expected[key]:
            raise ValueError(f'Sampler checkpoint mismatch: {key}')
    values = {}
    for key in ('duration', 'probabilities', 'episode_count', 'length_sum', 'total_episodes'):
        value = torch.as_tensor(state[key], device=sampler.device, dtype=sampler.duration.dtype)
        if value.shape != (sampler.n,) or not torch.isfinite(value).all() or (value < 0).any():
            raise ValueError(f'Invalid sampler state: {key}')
        values[key] = value
    duration, p = values['duration'], values['probabilities']
    if (duration < 1).any() or (duration > sampler.horizon + 1e-4).any():
        raise ValueError('Invalid sampler duration')
    w = (sampler.horizon / duration.clamp_min(sampler.min_duration)).pow(sampler.exponent)
    expected_p = (1-sampler.beta)/sampler.n + sampler.beta*w/w.sum()
    if not torch.allclose(p, expected_p, atol=1e-6, rtol=1e-5):
        raise ValueError('Sampler probabilities inconsistent with duration EMA')
    for key in ('episode_count', 'total_episodes'):
        if not torch.equal(values[key], values[key].round()):
            raise ValueError(f'Nonintegral sampler count: {key}')
    count, length = values['episode_count'], values['length_sum']
    if (length < count).any() or (length > count*sampler.horizon).any():
        raise ValueError('Invalid pending episode lengths')
    if not legacy:
        rng = state['generator_state']
        if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise ValueError('Invalid sampler RNG state')
        sampler.generator.set_state(rng.cpu())
    for key, value in values.items():
        getattr(sampler, key).copy_(value)


def restore_legacy_sampler(sampler, checkpoint, last_iteration):
    """M3.3.1 saved only a final JSON report, not a checkpoint-specific RNG state."""
    path = Path(checkpoint)
    run = json.loads((path.parent/'run.json').read_text())
    if (run.get('status') != 'complete' or run.get('last_iteration') != last_iteration
            or path.name != f'model_{last_iteration}.pt' or not run.get('refinement', {}).get('adaptive_sampling')):
        raise ValueError('Legacy sampler migration requires the completed original run and its final model')
    report = json.loads((path.parent/'sampling_final.json').read_text())
    state = sampler_state(sampler)
    for key, field in (('duration', 'episode_length_ema'), ('probabilities', 'probability'), ('total_episodes', 'episodes_observed')):
        state[key] = [report[f'Sampling/{name}/{field}'] for name in state['names']]
    state['episode_count'] = torch.zeros(sampler.n)
    state['length_sum'] = torch.zeros(sampler.n)
    restore_sampler(sampler, state, legacy=True)
    return str((path.parent/'sampling_final.json').resolve())


def restore_refinement_state(runner, checkpoint, sampler, cfg, allow_legacy=False):
    # runner.load has already loaded weights/Adam; read the trusted checkpoint's infos.
    payload = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    last = int(payload['iter'])
    if runner.current_learning_iteration != last + 1:
        raise ValueError('Runner continuation iteration mismatch')
    infos = payload.get('infos') or {}
    if not isinstance(infos, dict):
        raise ValueError('Unexpected checkpoint infos')
    state = infos.get(STATE_KEY)
    if state is None:
        if sampler is not None:
            if not allow_legacy:
                raise ValueError('Missing sampler checkpoint state; explicit --allow-legacy-sampler-resume is required for the old final checkpoint')
            report = restore_legacy_sampler(sampler, checkpoint, last)
            return dict(sampler_resume='legacy_final_report', sampler_report=report, sampler_rng_restored=False)
        return dict(sampler_resume='not_applicable', sampler_rng_restored=False)
    if state.get('schema') != SCHEMA or state.get('iteration') != last or state.get('config') != learning_config(cfg):
        raise ValueError('Invalid refinement checkpoint metadata')
    if not math.isclose(float(state['learning_rate']), runner.alg.learning_rate, rel_tol=1e-9):
        raise ValueError('Checkpoint refinement learning rate mismatch')
    if (state.get('sampler') is None) != (sampler is None):
        raise ValueError('Checkpoint sampler presence mismatch')
    if sampler is not None:
        restore_sampler(sampler, state['sampler'])
    return dict(sampler_resume='checkpoint' if sampler is not None else 'not_applicable', sampler_rng_restored=sampler is not None)


def install_refinement_checkpoint_writer(runner, sampler, cfg):
    """Wrap vendored save once; infos is serialized alongside model and optimizer.

    Save at the existing iteration boundary, including video-triggered saves.
    Atomic replacement prevents a partially written final file.
    """
    original_save = runner.save
    def save(path, infos=None):
        if infos is not None and not isinstance(infos, dict):
            raise TypeError('Refinement checkpoint infos must be a dict')
        infos = dict(infos or {})
        infos[STATE_KEY] = dict(schema=SCHEMA, iteration=int(runner.current_learning_iteration),
                                config=learning_config(cfg), learning_rate=float(runner.alg.learning_rate),
                                sampler=sampler_state(sampler) if sampler is not None else None)
        path = Path(path)
        tmp = path.with_name(path.name + '.tmp')
        try:
            original_save(str(tmp), infos=infos)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    runner.save = save

"""Policy-rate, reset-aware physical motion diagnostics (not reward terms)."""
import torch


def rms(x):
    return x.square().mean(dim=-1).sqrt()


def smoothness_metrics(dt, age, action, previous, previous_previous, command, old_command,
                       qvel, old_qvel, ref_qvel, old_ref_qvel, ref_q, old_ref_q):
    """age = completed steps BEFORE this transition; all tensors are pre-reset.

    Physical and command derivatives use the RSI state/target as their first endpoint.
    Residual differences require two/three actual policy actions, not reset padding.
    """
    acceleration = (qvel-old_qvel)/dt
    reference_acceleration = (ref_qvel-old_ref_qvel)/dt
    values = dict(residual_action_rate_rms=rms((action-previous)/dt),
                  residual_action_acceleration_rms=rms((action-2*previous+previous_previous)/(dt*dt)),
                  joint_acceleration_rms=rms(acceleration),
                  reference_acceleration_rms=rms(reference_acceleration),
                  joint_acceleration_error_rms=rms(acceleration-reference_acceleration),
                  command_velocity_error_rms=rms(((command-old_command)-(ref_q-old_ref_q))/dt))
    validity = {k: torch.ones_like(age, dtype=torch.bool) for k in values}
    validity['residual_action_rate_rms'] = age >= 1
    validity['residual_action_acceleration_rms'] = age >= 2
    return values, validity


class SmoothnessStats:
    """Mean of per-transition joint RMS, excluding undefined derivatives and inactive robots."""
    def __init__(self, library):
        self.library = library
        self.clear()

    def clear(self):
        self.sums, self.counts = {}, {}

    def add(self, extras, active=None):
        ids = extras['motion_ids']
        for key, value in extras['smoothness'].items():
            valid = extras['smoothness_valid'][key]
            if active is not None:
                valid = valid & active
            if key not in self.sums:
                self.sums[key] = torch.zeros(self.library.num_motions, device=ids.device, dtype=torch.float64)
                self.counts[key] = torch.zeros_like(self.sums[key])
            self.sums[key].scatter_add_(0, ids, torch.where(valid, value, 0.).double())
            self.counts[key].scatter_add_(0, ids, valid.double())

    def report(self):
        sums = {k: v.cpu().tolist() for k, v in self.sums.items()}
        counts = {k: v.cpu().tolist() for k, v in self.counts.items()}
        def group(i=None):
            total = {k: int(sum(v) if i is None else v[i]) for k, v in counts.items()}
            mean = {k: (sum(sums[k]) if i is None else sums[k][i])/n for k, n in total.items() if n}
            return dict(mean=mean, valid_samples=total)
        return dict(overall=group(), per_motion=[dict(name=c['name'], **group(i)) for i,c in enumerate(self.library.clips)])

    def log_report(self):
        report = self.report()
        result = {}
        for name, group in [('overall', report['overall'])] + [(x['name'], x) for x in report['per_motion']]:
            for k, v in group['mean'].items():
                result[f'Smoothness/{name}/{k}'] = v
            for k, n in group['valid_samples'].items():
                result[f'Smoothness/{name}/{k}_samples'] = n
        return result

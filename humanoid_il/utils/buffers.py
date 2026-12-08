import torch
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer


class ActionDelayBuffer(DelayBuffer):

    def __init__(self, history_length, batch_size, device, **kwargs):
        self.action_history = CircularBuffer(max_len=2, batch_size=batch_size, device=device)
        super().__init__(history_length, batch_size, device, **kwargs)

    @property
    def latest(self) -> torch.Tensor:
        return self.action_history.buffer[:, -1, :]

    @property
    def previous(self) -> torch.Tensor:
        return self.action_history.buffer[:, -2, :]

    def compute(self, data: torch.Tensor, *, update_history: bool = True) -> torch.Tensor:
        delayed_data = super().compute(data, update_history=update_history)

        if update_history:
            self.action_history.append(data)

        return delayed_data

    def reset(self, batch_ids=None):
        super().reset(batch_ids)
        self.action_history.reset(batch_ids)

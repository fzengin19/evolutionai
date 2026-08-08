from __future__ import annotations

from evolutionai.core.interfaces.schedule import LRSchedule


class Wsd(LRSchedule):
    def __init__(
        self,
        *args: object,
        max_lr: float | None = 1.0,
        warmup: int | None = 1,
        warmup_steps: int | None = None,
        plateau_end: int | None = None,
        total_steps: int | None = 20,
    ) -> None:
        resolved_max_lr: float | None = None
        if args:
            if len(args) >= 1 and isinstance(args[0], (int, float)):
                resolved_max_lr = float(args[0])
            if len(args) >= 2 and isinstance(args[1], (int, float)):
                warmup = int(args[1])
            if len(args) >= 3 and isinstance(args[2], (int, float)):
                plateau_end = int(args[2])
            if len(args) >= 4 and isinstance(args[3], (int, float)):
                total_steps = int(args[3])
        if resolved_max_lr is None:
            resolved_max_lr = max_lr
        if warmup is None:
            warmup = warmup_steps
        if plateau_end is None and total_steps is not None:
            plateau_end = max(1, total_steps * 8 // 10)
        if resolved_max_lr is None:
            raise TypeError("Wsd requires max_lr")
        if warmup is None:
            raise TypeError("Wsd requires warmup (or warmup_steps)")
        if plateau_end is None:
            raise TypeError("Wsd requires plateau_end")
        if total_steps is None:
            raise TypeError("Wsd requires total_steps")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        if plateau_end < warmup:
            raise ValueError(f"plateau_end ({plateau_end}) must be >= warmup ({warmup})")
        if total_steps < plateau_end:
            raise ValueError(f"total_steps ({total_steps}) must be >= plateau_end ({plateau_end})")
        self.max_lr = float(resolved_max_lr)
        self.warmup = int(warmup)
        self.plateau_end = int(plateau_end)
        self.total_steps = int(total_steps)

    def lr_at(self, step: int) -> float:
        if step < 0 or step > self.total_steps:
            return 0.0
        if step < self.warmup:
            return self.max_lr * step / self.warmup
        if step < self.plateau_end:
            return self.max_lr
        return self.max_lr * (self.total_steps - step) / (self.total_steps - self.plateau_end)

    def group_scale(self, group_tag: str, step: int) -> float:
        if group_tag == "old":
            return 1.0
        if group_tag == "new":
            if step <= 0:
                return 0.0
            if step >= self.warmup:
                return 1.0
            return step / self.warmup
        return 1.0

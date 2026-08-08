from __future__ import annotations

from evolutionai.core.interfaces.schedule import LRSchedule


class SkyLadder(LRSchedule):
    def __init__(
        self,
        *args: object,
        base_lr: float | None = 1.0,
        lr: float | None = None,
        warmup: int | None = 1,
        warmup_steps: int | None = None,
        cooldown_start: int | None = None,
        total_steps: int | None = 20,
    ) -> None:
        resolved_base_lr: float | None = None
        if args:
            if len(args) >= 1 and isinstance(args[0], (int, float)):
                resolved_base_lr = float(args[0])
            if len(args) >= 2 and isinstance(args[1], (int, float)):
                warmup = int(args[1])
            if len(args) >= 3 and isinstance(args[2], (int, float)):
                cooldown_start = int(args[2])
            if len(args) >= 4 and isinstance(args[3], (int, float)):
                total_steps = int(args[3])
        if resolved_base_lr is None:
            resolved_base_lr = base_lr if base_lr is not None else lr
        if warmup is None:
            warmup = warmup_steps
        if cooldown_start is None and total_steps is not None:
            cooldown_start = max(1, total_steps * 9 // 10)
        if resolved_base_lr is None:
            raise TypeError("SkyLadder requires base_lr (or lr)")
        if warmup is None:
            raise TypeError("SkyLadder requires warmup (or warmup_steps)")
        if cooldown_start is None:
            raise TypeError("SkyLadder requires cooldown_start")
        if total_steps is None:
            raise TypeError("SkyLadder requires total_steps")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        if cooldown_start < warmup:
            raise ValueError(f"cooldown_start ({cooldown_start}) must be >= warmup ({warmup})")
        if total_steps < cooldown_start:
            raise ValueError(
                f"total_steps ({total_steps}) must be >= cooldown_start ({cooldown_start})"
            )
        self.base_lr = float(resolved_base_lr)
        self.warmup = int(warmup)
        self.cooldown_start = int(cooldown_start)
        self.total_steps = int(total_steps)

    def lr_at(self, step: int) -> float:
        if step < 0 or step > self.total_steps:
            return 0.0
        if step < self.warmup:
            return self.base_lr * step / self.warmup
        if step < self.cooldown_start:
            return self.base_lr
        return self.base_lr * (self.total_steps - step) / (self.total_steps - self.cooldown_start)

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

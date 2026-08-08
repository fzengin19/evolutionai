from __future__ import annotations

from typing import Any

from evolutionai.core.interfaces.schedule import LRSchedule
from evolutionai.core.types.records import ScheduleKind
from evolutionai.training.schedule.skyladder import SkyLadder
from evolutionai.training.schedule.skyladder import SkyLadder as _SkyLadder
from evolutionai.training.schedule.wsd import Wsd
from evolutionai.training.schedule.wsd import Wsd as _Wsd


class ScheduleKindDispatch:
    def build(self, kind: ScheduleKind, **kwargs: Any) -> LRSchedule:
        if kind == ScheduleKind.SKYLADDER:
            return _SkyLadder(**kwargs)
        if kind == ScheduleKind.WSD:
            return _Wsd(**kwargs)
        raise ValueError(f"Unknown ScheduleKind: {kind}")


__all__ = ["LRSchedule", "SkyLadder", "Wsd", "ScheduleKindDispatch"]

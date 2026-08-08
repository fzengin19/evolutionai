import numpy as np
import torch
from pathlib import Path

class RealCorpus:
    """Read-only uint16 token memmap with deterministic long-document windows."""

    def __init__(self, path: Path, seq_len: int, region: int | None) -> None:
        self.path = path
        raw_arr = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.region = len(raw_arr) if region is None else min(int(region), len(raw_arr))
        self.max_start = self.region - self.seq_len - 1
        if self.max_start <= 0:
            raise ValueError(f"corpus too small for seq_len={seq_len}: {path}")
        # Load the entire active segment into CPU RAM to completely avoid memmap page faults/disk read delays
        self.arr = np.array(raw_arr[:self.region], dtype=np.uint16)
        self._offsets = np.arange(self.seq_len + 1, dtype=np.int64)

    def batch(self, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        windows = np.asarray(self.arr[starts[:, None] + self._offsets[None, :]], dtype=np.int64)
        tokens = torch.from_numpy(windows).to(device, non_blocking=True)
        x = tokens[:, :-1]
        y = tokens[:, 1:]
        return x, y


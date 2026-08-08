"""Task datasets for the phase-memory ablation (self-contained).

Induction is the REPAIRED task: the prior run used vocab=300 and it was dead for
every arm (~3x random, retrieval < 1.0). Associative recall / induction is exactly
where phase and Hopfield memory should win, so it must be learnable. Repair: small
vocab (default 32) + enough epochs (set by the harness) so the copy rule is
actually acquirable. Bracket nesting and TinyLM are kept as in the prior suite.
"""
from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset


class InductionDataset(Dataset):
    """Induction / copy: predict the token following the 2nd occurrence of a pattern.

    Reserved ids: 0 pad, 1 CLS, 2 SEP; data tokens in [3, vocab_size-1]. With a small
    vocab the copy rule is learnable, so a mechanism that binds relative position /
    associates a key with its follower can actually pull ahead. target_idx is the
    index (in input x) of the first occurrence's follower, used for retrieval-ratio.
    """

    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, pattern_len: int = 2):
        assert seq_len >= pattern_len + 6, f"seq_len must be >= {pattern_len + 6}"
        assert vocab_size >= 8, "vocab_size must be at least 8"
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.pattern_len = pattern_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tokens = [random.randint(3, self.vocab_size - 1) for _ in range(self.seq_len)]
        start_idx = random.randint(0, self.seq_len - self.pattern_len - 5)
        pattern = tokens[start_idx:start_idx + self.pattern_len]
        target_token = tokens[start_idx + self.pattern_len]
        end_start = self.seq_len - self.pattern_len - 1
        tokens[end_start:end_start + self.pattern_len] = pattern
        tokens[-1] = target_token
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        target_idx = torch.tensor(start_idx + self.pattern_len, dtype=torch.long)
        return x, y, target_idx


class BracketNestingDataset(Dataset):
    """Balanced vs hard-unbalanced parentheses (equal counts, still unbalanced)."""

    def __init__(self, num_samples: int, seq_len: int):
        assert seq_len % 2 == 0, "seq_len must be even"
        self.num_samples = num_samples
        self.seq_len = seq_len

    def _generate_balanced(self, length):
        if length == 0:
            return []
        if length == 2:
            return [3, 4]
        split = random.randrange(2, length + 1, 2)
        return [3] + self._generate_balanced(split - 2) + [4] + self._generate_balanced(length - split)

    def _is_balanced(self, seq):
        stack = []
        for c in seq:
            if c == 3:
                stack.append(c)
            elif c == 4:
                if not stack:
                    return False
                stack.pop()
        return len(stack) == 0

    def _generate_hard_unbalanced(self, length):
        half = length // 2
        seq = [3] * half + [4] * half
        while True:
            random.shuffle(seq)
            if not self._is_balanced(seq):
                return seq

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if random.random() < 0.5:
            tokens = self._generate_balanced(self.seq_len)
            label = 1
        else:
            tokens = self._generate_hard_unbalanced(self.seq_len)
            label = 0
        if len(tokens) < self.seq_len:
            tokens = tokens + [0] * (self.seq_len - len(tokens))
        else:
            tokens = tokens[:self.seq_len]
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class TinyLMDataset(Dataset):
    """Synthetic CFG language modeling (Noun Verb Adj Punc). Null-control task."""

    def __init__(self, num_samples: int, seq_len: int, vocab_size: int):
        assert vocab_size >= 301, "vocab_size must be >= 301"
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tokens = []
        while len(tokens) < self.seq_len + 1:
            noun = random.randint(10, min(100, self.vocab_size - 1))
            verb = random.randint(101, min(200, self.vocab_size - 1))
            adj = random.randint(201, min(300, self.vocab_size - 1))
            punc = random.randint(3, 9)
            tokens.extend([noun, verb, adj, punc])
        tokens = tokens[:self.seq_len + 1]
        return (torch.tensor(tokens[:-1], dtype=torch.long),
                torch.tensor(tokens[1:], dtype=torch.long))

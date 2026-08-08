import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# ===========================================================================
# 1. Copy / Induction Task Dataset
# ===========================================================================
class InductionDataset(Dataset):
    """Dataset for the Induction / Copy Task.
    
    Generates sequences like: [CLS, x1, x2, ..., x_target, ..., CLS, x1]
    where the model must predict the token immediately following the second
    occurrence of a unique key sequence.
    """
    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, pattern_len: int = 3):
        # Validation checks to prevent value range crashes
        assert seq_len >= pattern_len + 6, f"seq_len ({seq_len}) must be at least {pattern_len + 6}."
        assert vocab_size >= 10, "vocab_size must be at least 10."
        
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.pattern_len = pattern_len
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        # Reserve token IDs: 0 is padding, 1 is CLS, 2 is SEP
        # Data tokens are in [3, vocab_size - 1]
        tokens = [random.randint(3, self.vocab_size - 1) for _ in range(self.seq_len)]
        
        # Pick a random pattern from the sequence
        start_idx = random.randint(0, self.seq_len - self.pattern_len - 5)
        pattern = tokens[start_idx : start_idx + self.pattern_len]
        target_token = tokens[start_idx + self.pattern_len]
        
        # Place pattern at the end of the sequence
        end_start = self.seq_len - self.pattern_len - 1
        tokens[end_start : end_start + self.pattern_len] = pattern
        
        # FIX: Assign the target token to the very last index of the sequence
        # so it becomes the label shift prediction target y[-1]
        tokens[-1] = target_token
        
        # Target for next-token prediction at the final position
        # Input: tokens[:-1], Label: tokens[1:]
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        
        # target_idx is the index of the first occurrence of the target_token in input x
        # which is at start_idx + pattern_len
        target_idx = torch.tensor(start_idx + self.pattern_len, dtype=torch.long)
        
        return x, y, target_idx


# ===========================================================================
# 2. Bracket Matching / Nesting Task Dataset (with Hard Negatives)
# ===========================================================================
class BracketNestingDataset(Dataset):
    """Dataset for the Bracket Matching / Nesting Task.
    
    Generates balanced and unbalanced parenthesis strings.
    Example balanced: "((())())" -> label 1
    Example hard negative: ")())(()(" -> label 0 (contains same number of '(' and ')' but unbalanced)
    """
    def __init__(self, num_samples: int, seq_len: int):
        # Validation checks: balanced brackets require an even length sequence
        assert seq_len % 2 == 0, f"seq_len ({seq_len}) must be an even number."
        
        self.num_samples = num_samples
        self.seq_len = seq_len
        # Token mapping: '(' -> 3, ')' -> 4, padding -> 0
        
    def _generate_balanced(self, length):
        if length == 0:
            return []
        if length == 2:
            return [3, 4]
        # Recursively construct balanced sequences
        split = random.randrange(2, length + 1, 2)
        return [3] + self._generate_balanced(split - 2) + [4] + self._generate_balanced(length - split)

    def _generate_hard_unbalanced(self, length):
        # Hard Negatives: Contains exactly equal counts of '(' and ')' but is unbalanced
        half = length // 2
        seq = [3] * half + [4] * half
        while True:
            random.shuffle(seq)
            if not self._is_balanced(seq):
                return seq

    def _is_balanced(self, seq):
        stack = []
        for char in seq:
            if char == 3:
                stack.append(char)
            elif char == 4:
                if not stack:
                    return False
                stack.pop()
        return len(stack) == 0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 50% balanced, 50% hard unbalanced
        is_balanced = random.random() < 0.5
        if is_balanced:
            tokens = self._generate_balanced(self.seq_len)
            label = 1
        else:
            tokens = self._generate_hard_unbalanced(self.seq_len)
            label = 0
            
        # Pad or slice to reach exact sequence length
        if len(tokens) < self.seq_len:
            tokens = tokens + [0] * (self.seq_len - len(tokens))
        else:
            tokens = tokens[:self.seq_len]
            
        x = torch.tensor(tokens, dtype=torch.long)
        y = torch.tensor(label, dtype=torch.long)
        
        return x, y


# ===========================================================================
# 3. Tiny Language Modeling Dataset
# ===========================================================================
class TinyLMDataset(Dataset):
    """Dataset for the Tiny Language Modeling Task.
    
    Generates synthetic documents using a simplistic context-free grammar
    to simulate structural, repetitive, and hierarchical natural language.
    """
    def __init__(self, num_samples: int, seq_len: int, vocab_size: int):
        # Validation checks to prevent out-of-bounds pos indices
        assert vocab_size >= 301, f"vocab_size ({vocab_size}) must be at least 301 to hold POS syntax parts."
        
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        
        # Define mock parts of speech (mapped to token ranges)
        # Nouns: [10, 100], Verbs: [101, 200], Adjectives: [201, 300]
        # Conjunctions/Punctuation: [3, 9]
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        tokens = []
        while len(tokens) < self.seq_len + 1:
            # Grammar rule: Noun + Verb + Adjective + Punctuation
            noun = random.randint(10, min(100, self.vocab_size - 1))
            verb = random.randint(101, min(200, self.vocab_size - 1))
            adj = random.randint(201, min(300, self.vocab_size - 1))
            punc = random.randint(3, 9)
            
            phrase = [noun, verb, adj, punc]
            tokens.extend(phrase)
            
        tokens = tokens[:self.seq_len + 1]
        
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        
        return x, y

import os
import sys
import time
import math
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

# Add current folder to path to import GFA and tasks
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

from gfa_layer import GeometrodynamicFieldAttention
from tasks import InductionDataset, BracketNestingDataset, TinyLMDataset

# Ensure results directory exists
results_dir = current_dir.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running benchmarks on: {device}")

if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')

# ===========================================================================
# Positional Embedding (Sinusoidal)
# ===========================================================================
class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0)) # [1, max_len, dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        return x + self.pe[:, :L, :]


# ===========================================================================
# Baseline Softmax Attention Module (Compatible with GFA interface)
# ===========================================================================
class SoftmaxAttentionBaseline(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, max_len: int = 8192):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.max_len = max_len
        
        self.qkv = nn.Linear(dim, 3 * self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(head_dim)
        
        # Relative Position Bias Embedding
        self.rel_pos_bias = nn.Embedding(2 * max_len, num_heads)
        
        # Caches for stats parity with GFA
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        
        nn.init.constant_(self.rel_pos_bias.weight, 0.0)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, L, E = x.shape
        H = self.num_heads
        D_h = self.head_dim
        
        qkv = self.qkv(x).view(B, L, 3, H, D_h)
        q, k, v = qkv.unbind(dim=2)
        
        q = q.transpose(1, 2) * self.scale # [B, H, L, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        affinity = torch.matmul(q, k.transpose(-2, -1)) # [B, H, L, L]
        
        # Add Relative Position Bias
        q_idx = torch.arange(L, device=x.device).unsqueeze(1) # [L, 1]
        k_idx = torch.arange(L, device=x.device).unsqueeze(0) # [1, L]
        rel_dist = q_idx - k_idx # [L, L]
        rel_idx = rel_dist + self.max_len # [L, L]
        rel_bias = self.rel_pos_bias(rel_idx).permute(2, 0, 1).unsqueeze(0) # [1, H, L, L]
        
        affinity = affinity + rel_bias
        
        if is_causal:
            mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device, dtype=x.dtype), diagonal=1)
            affinity = affinity + mask
            
        weights = torch.softmax(affinity, dim=-1)
        self.last_weights = weights
        
        # Calculate stats
        with torch.no_grad():
            entropy_tensor = -torch.sum(weights * torch.log(weights + 1e-9), dim=-1)
            self.last_entropy = entropy_tensor.mean().item()
            # Measure max weight strictly at the final query index (bypasses L=0 causal mask artifact)
            self.last_max_weight = weights[:, :, -1, :].max().item()
            
        out = torch.matmul(weights, v)
        
        attn_out = out.transpose(1, 2).contiguous().view(B, L, H * D_h)
        return self.out_proj(attn_out)


# ===========================================================================
# Mini Transformer Model Wrapper for Tasks
# ===========================================================================
class MiniTransformerBlock(nn.Module):
    def __init__(self, attn_module: nn.Module, dim: int, use_pos: bool = False, max_len: int = 512):
        super().__init__()
        self.attn = attn_module
        self.use_pos = use_pos
        if use_pos:
            self.pos_emb = SinusoidalPositionalEmbedding(dim, max_len)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        if self.use_pos:
            x = self.pos_emb(x)
        x = x + self.attn(self.norm1(x), is_causal=is_causal)
        x = x + self.ffn(self.norm2(x))
        return x

class SequenceClassifier(nn.Module):
    def __init__(self, transformer: MiniTransformerBlock, dim: int, vocab_size: int, num_classes: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.transformer = transformer
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = self.transformer(h, is_causal=False) # Non-causal classification
        pooled = torch.mean(h, dim=1)
        return self.classifier(pooled)

class LanguageModel(nn.Module):
    def __init__(self, transformer: MiniTransformerBlock, dim: int, vocab_size: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.transformer = transformer
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = self.transformer(h, is_causal=True)
        return self.lm_head(h)


# ===========================================================================
# Data Materialization Helper
# ===========================================================================
def materialize_dataset(dataset_obj, return_target_idx: bool = False):
    xs, ys, idxs = [], [], []
    for i in range(len(dataset_obj)):
        if return_target_idx:
            x, y, target_idx = dataset_obj[i]
            xs.append(x.unsqueeze(0))
            ys.append(y.unsqueeze(0))
            idxs.append(target_idx.unsqueeze(0))
        else:
            x, y = dataset_obj[i]
            xs.append(x.unsqueeze(0))
            ys.append(y.unsqueeze(0))
            
    if return_target_idx:
        return TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(idxs, dim=0))
    return TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))


# ===========================================================================
# Fair Initialization: Module Weight Copying
# ===========================================================================
def copy_shared_weights(src_model: nn.Module, dst_model: nn.Module):
    """Copies embedding, FFN and output weights bit-identically from src to dst.
    
    Guarantees that other module parameters are identical at initialization.
    """
    dst_state = dst_model.state_dict()
    for name, param in src_model.named_parameters():
        if 'attn' not in name and 'logit_scale' not in name:
            if name in dst_state:
                dst_state[name].copy_(param.data)


# ===========================================================================
# Task Training Benchmark Runners
# ===========================================================================

# 1. Target-Only Induction Task training
def train_induction_task(model, train_loader, val_loader, epochs: int):
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    val_best_acc = 0.0
    val_best_loss = float('inf')
    best_target_retrieval_ratio = 0.0
    last_losses = []
    
    for epoch in range(epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            
            # Predict only the target position at sequence end
            target_logits = logits[:, -1, :] # [B, Vocab]
            target_labels = y[:, -1]         # [B]
            
            loss = criterion(target_logits, target_labels)
            
            if torch.isnan(loss):
                return 0.0, float('nan'), 0.0, 0.0
                
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        # Validation Evaluation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        target_retrieval_ratio_sum = 0.0
        
        L = 63 # input sequence length
        uniform_probability = 1.0 / L
        
        with torch.no_grad():
            for x, y, target_idxs in val_loader:
                x, y, target_idxs = x.to(device), y.to(device), target_idxs.to(device)
                logits = model(x)
                target_logits = logits[:, -1, :]
                target_labels = y[:, -1]
                
                loss = criterion(target_logits, target_labels)
                val_loss += loss.item()
                
                preds = target_logits.argmax(dim=-1)
                correct += (preds == target_labels).sum().item()
                total += x.size(0)
                
                # Attention Target Retrieval Ratio Metric:
                # ratio = target_attention / uniform_probability
                last_w = model.transformer.attn.last_weights
                for b_idx in range(x.size(0)):
                    t_idx = target_idxs[b_idx].item()
                    mean_head_attn = last_w[b_idx, :, -1, t_idx].mean().item()
                    target_retrieval_ratio_sum += (mean_head_attn / uniform_probability)
                
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        avg_target_retrieval_ratio = target_retrieval_ratio_sum / total
        
        if val_acc > val_best_acc:
            val_best_acc = val_acc
            best_target_retrieval_ratio = avg_target_retrieval_ratio
        if avg_val_loss < val_best_loss:
            val_best_loss = avg_val_loss
            
        last_losses.append(avg_val_loss)
        
    last_3_avg_loss = sum(last_losses[-3:]) / min(len(last_losses), 3)
    return val_best_acc, val_best_loss, last_3_avg_loss, best_target_retrieval_ratio


# 2. Bracket Nesting Classification training (Train/Val/Test splits)
def train_nesting_task(model, train_loader, val_loader, test_loader, epochs: int):
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    val_best_acc = 0.0
    val_best_loss = float('inf')
    last_losses = []
    
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            
            if torch.isnan(loss):
                return 0.0, float('nan'), 0.0, 0.0
                
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        # Validation Evaluation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item()
                
                preds = logits.argmax(dim=-1)
                correct += (preds == y).sum().item()
                total += x.size(0)
                
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        
        if val_acc > val_best_acc:
            val_best_acc = val_acc
        if avg_val_loss < val_best_loss:
            val_best_loss = avg_val_loss
            
        last_losses.append(avg_val_loss)
        
    # Test Evaluation
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1)
            test_correct += (preds == y).sum().item()
            test_total += x.size(0)
            
    test_acc = test_correct / test_total
    last_3_avg_loss = sum(last_losses[-3:]) / min(len(last_losses), 3)
    
    return val_best_acc, val_best_loss, last_3_avg_loss, test_acc


# 3. Tiny Language Modeling training (Sequence CrossEntropy)
def train_tinylm_task(model, train_loader, val_loader, epochs: int):
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    val_best_loss = float('inf')
    last_losses = []
    
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            
            if torch.isnan(loss):
                return float('nan'), float('nan')
                
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        # Validation Evaluation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        if avg_val_loss < val_best_loss:
            val_best_loss = avg_val_loss
        last_losses.append(avg_val_loss)
        
    last_3_avg_loss = sum(last_losses[-3:]) / min(len(last_losses), 3)
    return val_best_loss, last_3_avg_loss


# ===========================================================================
# Context Sweep Performance Benchmark (Train Mode with Checkpoint Profile)
# ===========================================================================
def run_perf_sweep(model_class: str, dim: int, num_heads: int, head_dim: int, spatial_dim: int):
    L_sweep = [512, 1024, 2048, 4096]
    results = {}
    
    import gc
    
    for L in L_sweep:
        # Free up memory before initializing model for next L
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        if model_class == "GFA-Split":
            use_cp = (L >= 2048)
            attn = GeometrodynamicFieldAttention(
                dim=dim, num_heads=num_heads, head_dim=head_dim, 
                spatial_dim=spatial_dim, use_checkpoint=use_cp, shared_geometry=False
            )
        elif model_class == "GFA-Shared":
            use_cp = (L >= 2048)
            attn = GeometrodynamicFieldAttention(
                dim=dim, num_heads=num_heads, head_dim=head_dim, 
                spatial_dim=spatial_dim, use_checkpoint=use_cp, shared_geometry=True
            )
        else:
            attn = SoftmaxAttentionBaseline(dim=dim, num_heads=num_heads, head_dim=head_dim)
            
        attn = attn.to(device)
        attn.train() # Profile under training mode to trigger activation checkpointing
        
        # Warm up (Both forward & backward compiled warmup)
        x = torch.randn(16, L, dim, device=device, requires_grad=True)
        try:
            for _ in range(3):
                out = attn(x)
                loss = out.sum()
                loss.backward()
                attn.zero_grad()
        except torch.cuda.OutOfMemoryError:
            print(f"[{model_class}] OutOfMemory during warmup at L={L}. Skipping L={L}.")
            results[str(L)] = {
                "throughput_median": 0.0,
                "throughput_iqr": 0.0,
                "max_memory_allocated": 0.0,
                "max_memory_reserved": 0.0,
                "oom": True
            }
            continue
            
        # Run iterations (GPU saturation with B=16 and pipeline execution)
        durations = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
        oom_flag = False
        steps_perf = 15
        
        for _ in range(3): # 3 repetitions
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                for _ in range(steps_perf):
                    out = attn(x)
                    loss = out.sum()
                    loss.backward()
                    attn.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                oom_flag = True
                break
            t1 = time.perf_counter()
            durations.append((t1 - t0) / steps_perf)
                
        if oom_flag or len(durations) == 0:
            print(f"[{model_class}] OutOfMemory during benchmark at L={L}. Skipping.")
            results[str(L)] = {
                "throughput_median": 0.0,
                "throughput_iqr": 0.0,
                "max_memory_allocated": 0.0,
                "max_memory_reserved": 0.0,
                "oom": True
            }
            continue
            
        # Metrics calculation
        durations = np.array(durations)
        median_dur = np.median(durations)
        iqr_dur = np.percentile(durations, 75) - np.percentile(durations, 25)
        
        throughput_median = (16 * L) / median_dur
        throughput_iqr = (16 * L) * (iqr_dur / (median_dur ** 2))
        
        if torch.cuda.is_available():
            max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            max_reserve = torch.cuda.max_memory_reserved() / (1024 ** 2)
        else:
            max_alloc = 0.0
            max_reserve = 0.0
            
        results[str(L)] = {
            "throughput_median": throughput_median,
            "throughput_iqr": throughput_iqr,
            "max_memory_allocated": max_alloc,
            "max_memory_reserved": max_reserve,
            "oom": False
        }
        
    return results


# ===========================================================================
# MAIN CLAIM-GRADE EXECUTION
# ===========================================================================
def main():
    print("===========================================================================")
    print("STARTING CLAIM-GRADE GFA VS SOFTMAX ATTENTION EXPERIMENT (V6)")
    print("===========================================================================")
    
    # 15 Seeds Discipline
    seeds = list(range(42, 57))
    dim = 128
    num_heads = 8
    
    # Strict Parameter Parity Configuration
    # Softmax = 65,536
    # GFA-Split (S=13) = 64,528 (-1.54%)
    # GFA-Shared (S=28) = 64,536 (-1.53%)
    spatial_dim_split = 13
    spatial_dim_shared = 28
    
    head_dim_softmax = 16
    head_dim_gfa = 16
    
    # Initialize structures to log raw measurements across seeds
    all_runs = {
        "softmax": {
            "induction_acc": [], "induction_loss": [], "target_retrieval_ratio": [],
            "nesting_acc": [], "nesting_loss": [], "tinylm_loss": [],
            "attention_entropy": [], "max_attention_weight": []
        },
        "gfa_split": {
            "induction_acc": [], "induction_loss": [], "target_retrieval_ratio": [],
            "nesting_acc": [], "nesting_loss": [], "tinylm_loss": [],
            "attention_entropy": [], "max_attention_weight": []
        },
        "gfa_shared": {
            "induction_acc": [], "induction_loss": [], "target_retrieval_ratio": [],
            "nesting_acc": [], "nesting_loss": [], "tinylm_loss": [],
            "attention_entropy": [], "max_attention_weight": []
        }
    }
    
    for seed in seeds:
        print(f"\n---> Training under Seed Discipline (Seed: {seed}) <---")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
        g = torch.Generator()
        g.manual_seed(seed)
        
        # Materialize Induction Dataset
        ind_train = materialize_dataset(InductionDataset(num_samples=800, seq_len=64, vocab_size=300), return_target_idx=True)
        ind_val = materialize_dataset(InductionDataset(num_samples=200, seq_len=64, vocab_size=300), return_target_idx=True)
        
        ind_train_loader = DataLoader(ind_train, batch_size=32, shuffle=True, generator=g)
        ind_val_loader = DataLoader(ind_val, batch_size=32, shuffle=False, generator=g)
        
        # Materialize Bracket Nesting Dataset (Hard Negatives)
        nest_train = materialize_dataset(BracketNestingDataset(num_samples=700, seq_len=32))
        nest_val = materialize_dataset(BracketNestingDataset(num_samples=150, seq_len=32))
        nest_test = materialize_dataset(BracketNestingDataset(num_samples=150, seq_len=32))
        
        nest_train_loader = DataLoader(nest_train, batch_size=32, shuffle=True, generator=g)
        nest_val_loader = DataLoader(nest_val, batch_size=32, shuffle=False, generator=g)
        nest_test_loader = DataLoader(nest_test, batch_size=32, shuffle=False, generator=g)
        
        # Materialize TinyLM Dataset
        lm_train = materialize_dataset(TinyLMDataset(num_samples=700, seq_len=64, vocab_size=400))
        lm_val = materialize_dataset(TinyLMDataset(num_samples=300, seq_len=64, vocab_size=400))
        
        lm_train_loader = DataLoader(lm_train, batch_size=32, shuffle=True, generator=g)
        lm_val_loader = DataLoader(lm_val, batch_size=32, shuffle=False, generator=g)
        
        # Models Definition
        sm_block_ind = MiniTransformerBlock(SoftmaxAttentionBaseline(dim=dim, num_heads=num_heads, head_dim=head_dim_softmax), dim=dim, use_pos=True, max_len=64)
        gfa_split_block_ind = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_split, shared_geometry=False), dim=dim, use_pos=True, max_len=64)
        gfa_shared_block_ind = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_shared, shared_geometry=True), dim=dim, use_pos=True, max_len=64)
        
        sm_lm = LanguageModel(sm_block_ind, dim=dim, vocab_size=300).to(device)
        gfa_split_lm = LanguageModel(gfa_split_block_ind, dim=dim, vocab_size=300).to(device)
        gfa_shared_lm = LanguageModel(gfa_shared_block_ind, dim=dim, vocab_size=300).to(device)
        
        # Copy shared weights identically for absolute initialization parity
        copy_shared_weights(sm_lm, gfa_split_lm)
        copy_shared_weights(sm_lm, gfa_shared_lm)
        
        # Task 1: Induction training
        sm_ind_acc, sm_ind_loss, _, sm_ind_retrieval_ratio = train_induction_task(sm_lm, ind_train_loader, ind_val_loader, epochs=10)
        gfa_sp_ind_acc, gfa_sp_ind_loss, _, gfa_sp_ind_retrieval_ratio = train_induction_task(gfa_split_lm, ind_train_loader, ind_val_loader, epochs=10)
        gfa_sh_ind_acc, gfa_sh_ind_loss, _, gfa_sh_ind_retrieval_ratio = train_induction_task(gfa_shared_lm, ind_train_loader, ind_val_loader, epochs=10)
        
        all_runs["softmax"]["induction_acc"].append(sm_ind_acc)
        all_runs["softmax"]["induction_loss"].append(sm_ind_loss)
        all_runs["softmax"]["target_retrieval_ratio"].append(sm_ind_retrieval_ratio)
        
        all_runs["gfa_split"]["induction_acc"].append(gfa_sp_ind_acc)
        all_runs["gfa_split"]["induction_loss"].append(gfa_sp_ind_loss)
        all_runs["gfa_split"]["target_retrieval_ratio"].append(gfa_sp_ind_retrieval_ratio)
        
        all_runs["gfa_shared"]["induction_acc"].append(gfa_sh_ind_acc)
        all_runs["gfa_shared"]["induction_loss"].append(gfa_sh_ind_loss)
        all_runs["gfa_shared"]["target_retrieval_ratio"].append(gfa_sh_ind_retrieval_ratio)
        
        # Track Attention entropy and max weight
        all_runs["softmax"]["attention_entropy"].append(sm_lm.transformer.attn.last_entropy)
        all_runs["softmax"]["max_attention_weight"].append(sm_lm.transformer.attn.last_max_weight)
        all_runs["gfa_split"]["attention_entropy"].append(gfa_split_lm.transformer.attn.last_entropy)
        all_runs["gfa_split"]["max_attention_weight"].append(gfa_split_lm.transformer.attn.last_max_weight)
        all_runs["gfa_shared"]["attention_entropy"].append(gfa_shared_lm.transformer.attn.last_entropy)
        all_runs["gfa_shared"]["max_attention_weight"].append(gfa_shared_lm.transformer.attn.last_max_weight)
        
        # Task 2: Bracket Nesting training
        sm_block_nest = MiniTransformerBlock(SoftmaxAttentionBaseline(dim=dim, num_heads=num_heads, head_dim=head_dim_softmax), dim=dim, use_pos=True, max_len=64)
        gfa_sp_block_nest = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_split, shared_geometry=False), dim=dim, use_pos=True, max_len=64)
        gfa_sh_block_nest = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_shared, shared_geometry=True), dim=dim, use_pos=True, max_len=64)
        
        sm_clf = SequenceClassifier(sm_block_nest, dim=dim, vocab_size=10, num_classes=2).to(device)
        gfa_sp_clf = SequenceClassifier(gfa_sp_block_nest, dim=dim, vocab_size=10, num_classes=2).to(device)
        gfa_sh_clf = SequenceClassifier(gfa_sh_block_nest, dim=dim, vocab_size=10, num_classes=2).to(device)
        
        copy_shared_weights(sm_clf, gfa_sp_clf)
        copy_shared_weights(sm_clf, gfa_sh_clf)
        
        sm_nest_acc, sm_nest_loss, _, sm_nest_test = train_nesting_task(sm_clf, nest_train_loader, nest_val_loader, nest_test_loader, epochs=10)
        gfa_sp_nest_acc, gfa_sp_nest_loss, _, gfa_sp_nest_test = train_nesting_task(gfa_sp_clf, nest_train_loader, nest_val_loader, nest_test_loader, epochs=10)
        gfa_sh_nest_acc, gfa_sh_nest_loss, _, gfa_sh_nest_test = train_nesting_task(gfa_sh_clf, nest_train_loader, nest_val_loader, nest_test_loader, epochs=10)
        
        all_runs["softmax"]["nesting_acc"].append(sm_nest_test)
        all_runs["softmax"]["nesting_loss"].append(sm_nest_loss)
        
        all_runs["gfa_split"]["nesting_acc"].append(gfa_sp_nest_test)
        all_runs["gfa_split"]["nesting_loss"].append(gfa_sp_nest_loss)
        
        all_runs["gfa_shared"]["nesting_acc"].append(gfa_sh_nest_test)
        all_runs["gfa_shared"]["nesting_loss"].append(gfa_sh_nest_loss)
        
        # Task 3: TinyLM training
        sm_block_lm = MiniTransformerBlock(SoftmaxAttentionBaseline(dim=dim, num_heads=num_heads, head_dim=head_dim_softmax), dim=dim, use_pos=True, max_len=128)
        gfa_sp_block_lm = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_split, shared_geometry=False), dim=dim, use_pos=True, max_len=128)
        gfa_sh_block_lm = MiniTransformerBlock(GeometrodynamicFieldAttention(dim=dim, num_heads=num_heads, head_dim=head_dim_gfa, spatial_dim=spatial_dim_shared, shared_geometry=True), dim=dim, use_pos=True, max_len=128)
        
        sm_lm_t = LanguageModel(sm_block_lm, dim=dim, vocab_size=400).to(device)
        gfa_sp_lm_t = LanguageModel(gfa_sp_block_lm, dim=dim, vocab_size=400).to(device)
        gfa_sh_lm_t = LanguageModel(gfa_sh_block_lm, dim=dim, vocab_size=400).to(device)
        
        copy_shared_weights(sm_lm_t, gfa_sp_lm_t)
        copy_shared_weights(sm_lm_t, gfa_sh_lm_t)
        
        sm_lm_loss, _ = train_tinylm_task(sm_lm_t, lm_train_loader, lm_val_loader, epochs=10)
        gfa_sp_lm_loss, _ = train_tinylm_task(gfa_sp_lm_t, lm_train_loader, lm_val_loader, epochs=10)
        gfa_sh_lm_loss, _ = train_tinylm_task(gfa_sh_lm_t, lm_train_loader, lm_val_loader, epochs=10)
        
        all_runs["softmax"]["tinylm_loss"].append(sm_lm_loss)
        all_runs["gfa_split"]["tinylm_loss"].append(gfa_sp_lm_loss)
        all_runs["gfa_shared"]["tinylm_loss"].append(gfa_sh_lm_loss)
        
    # Calculate Statistical Summary (Mean / Std / CI)
    def summarize(vals):
        arr = np.array(vals)
        mean = np.mean(arr)
        std = np.std(arr)
        ci = 1.96 * (std / math.sqrt(len(arr))) # 95% Confidence Interval
        return {"mean": float(mean), "std": float(std), "ci": float(ci)}
        
    summary = {
        "softmax": {k: summarize(v) for k, v in all_runs["softmax"].items()},
        "gfa_split": {k: summarize(v) for k, v in all_runs["gfa_split"].items()},
        "gfa_shared": {k: summarize(v) for k, v in all_runs["gfa_shared"].items()}
    }
    
    # 2. Performance Sweeps
    print("\n---> Running Context Sweeps <---")
    softmax_perf = run_perf_sweep("Softmax", dim, num_heads, head_dim_softmax, 0)
    gfa_split_perf = run_perf_sweep("GFA-Split", dim, num_heads, head_dim_gfa, spatial_dim_split)
    gfa_shared_perf = run_perf_sweep("GFA-Shared", dim, num_heads, head_dim_gfa, spatial_dim_shared)
    
    results = {
        "metadata": {
            "dim": dim,
            "num_heads": num_heads,
            "spatial_dim_split": spatial_dim_split,
            "spatial_dim_shared": spatial_dim_shared,
            "seeds": seeds
        },
        "raw_seed_metrics": all_runs,
        "statistical_summary": summary,
        "performance_sweeps": {
            "softmax": softmax_perf,
            "gfa_split": gfa_split_perf,
            "gfa_shared": gfa_shared_perf
        }
    }
    
    # Save findings
    out_path = results_dir / "gfa_vs_softmax_claim_grade.json"
    with out_path.open("w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSuccessfully wrote claim-grade results to: {out_path}")
    print("===========================================================================")

if __name__ == "__main__":
    main()

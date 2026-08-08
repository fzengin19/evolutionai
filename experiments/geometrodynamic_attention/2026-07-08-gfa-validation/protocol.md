# Protocol: GFA Rigorous Parameter Parity & Relative Bias Validation

## 1. Goal & Hypothesis (Preliminary Status)
The goal of this experiment is to provide a rigorous, empirical validation of **Geometrodynamic Field Attention (GFA)** under strict parameter budget constraints and relative routing controls.

* **Status:** Preliminary. All results and claims are restricted to initial signals under this specific synthetic setup.
* **Hypothesis:** Once GFA is constrained to strict parameter budget parity ($S=13$ for split Q/K geometry) and equipped with relative position bias, it will exhibit a robust and fair comparison against standard Softmax attention.

---

## 2. Experimental Rigor and Controls

To establish claim-grade status, the following controls are strictly enforced:

### A. Rigorous Parameter Matching
1. **Softmax Attention Baseline:** 65,536 trainable parameters.
2. **GFA-Split (Variant):** Constrained to $S=13$ spatial dimension, yielding **64,528** trainable parameters (**-1.54%** difference).
3. **GFA-Shared (Ablation):** Constrained to $S=28$ spatial dimension, yielding **64,536** trainable parameters (**-1.53%** difference).

### B. Relative Position Bias
GFA attention scores will incorporate a relative position bias:
$$\text{Affinity}_{i,j} = \text{logit\_scale} \times (A_q A_k^T) \cdot \text{Interference} + \text{RelPosBias}_{i-j}$$
* `self.rel_pos_bias = nn.Embedding(2 * max_len, num_heads)` is added.
* Indices mapping: $d = i - j + \text{max\_len}$.

### C. Metric Corrections
1. **Query-Level Max Attention Weight:** To bypass causal-masking artifacts on the first token, max attention weight is calculated strictly at the final query index:
   $$\text{Max Weight} = \text{max}(\text{weights}[:, :, -1, :])$$
2. **Attention Target Retrieval Ratio:** Evaluated as the ratio of target attention to the uniform attention probability:
   $$\text{Retrieval Ratio} = \frac{\text{target\_attention}}{1.0 / L}$$
   If this ratio is $> 1.0$, the model performs better than uniform routing.

### D. Statistical Parity
* Ortak modüller (`Embedding`, `FFN`, `classifiers`) Softmax'tan GFA modellerine birebir kopyalanacaktır.
* Shuffling generator'ları seed ile deterministik eşlenecektir.
* Deney **15 bağımsız seed** (42 ila 56) altında tekrarlanacak ve paired farklar analiz edilecektir.

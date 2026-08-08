# Findings: GFA Rigorous Parameter Parity & Relative Bias Validation

This document presents the final claim-grade comparative analysis of **Geometrodynamic Field Attention (GFA)** under strict parameter budget controls and relative routing checks.

> [!NOTE]
> **Preliminary Status:** All results, metrics, and conclusions are preliminary and restricted to the initial signals observed under this specific synthetic setup.

---

## 1. Strict Parameter Parity & Controls
* **Parameter Budgets:** Matched within **-1.54%** difference.
  * *Softmax Attention Baseline:* 65,536 trainable parameters.
  * *GFA-Split (S=13, Split Geometry):* **64,528** trainable parameters.
  * *GFA-Shared (S=28, Shared Geometry):* **64,536** trainable parameters.
* **Initialization Parity:** Auxiliary modules (`Embedding`, `FFN`, `lm_head`) were shared and copied across models at step 0 for each seed.
* **Relative Position Bias:** Enabled across all models (Softmax, GFA-Split, GFA-Shared) via `rel_pos_bias` embeddings to ensure fair relative sequence routing.
* **Seed Discipline:** Evaluated over **15 independent seeds** (42 to 56) with synchronized DataLoader shuffling.

---

## 2. Statistical Task Evaluation (15-Seed Mean $\pm$ SD)

### Metrics Table

| Metric | Softmax Attention | GFA-Split (Variant) | GFA-Shared (Ablation) | Significance / Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1: Induction Accuracy** (Target-Only) | $0.0090 \pm 0.0052$ | $0.0083 \pm 0.0047$ | $0.0080 \pm 0.0050$ | Close to random guessing ($\sim 0.003$); unlearned in 10 epochs. |
| **Task 1: Induction Target Loss** | $5.9143 \pm 0.0583$ | $5.9185 \pm 0.0559$ | $5.9172 \pm 0.0522$ | Equivalent performance. |
| **Task 1: Target Retrieval Ratio** | $\mathbf{0.8921 \pm 0.2590}$ | $0.8600 \pm 0.3413$ | $0.8256 \pm 0.3251$ | Ratio $< 1.0$; models failed to exceed uniform retrieval odds. |
| **Task 2: Bracket Nesting Test Acc** | $\mathbf{0.9422 \pm 0.0283}$ | $0.9311 \pm 0.0282$ | $0.9160 \pm 0.0631$ | **Softmax Baseline outperforms GFA under strict parameter parity.** |
| **Task 2: Bracket Nesting Val Loss** | $\mathbf{0.1136 \pm 0.0302}$ | $0.1423 \pm 0.0547$ | $0.1186 \pm 0.0450$ | **Softmax Baseline converges to a lower loss.** |
| **Task 3: TinyLM Validation Loss** | $4.0334 \pm 0.0043$ | $4.0299 \pm 0.0041$ | $4.0305 \pm 0.0059$ | Equivalent validation loss. |
| **Attention Entropy** (Epoch 10) | $1.9931 \pm 0.0426$ | $2.5855 \pm 0.0439$ | $2.6441 \pm 0.0210$ | GFA variants exhibit higher entropy (softer attention map). |
| **Max Attention Weight** (Query-Level) | $0.9787 \pm 0.0279$ | $0.9086 \pm 0.0609$ | $0.8227 \pm 0.1165$ | Softmax logits exhibit sharper distribution at the final step. |

### Key Observations:
1. **The Parameter Illusion:** Under strict parameter budget parity ($S=13$), the Softmax baseline **outperforms GFA-Split ($0.942$ vs $0.931$)**. The previous apparent superiority of GFA-Split was an artifact of its larger parameter count (95k vs 65k). Correcting this parameter imbalance reveals that GFA does not present a superior hiyerarchical bias in nested parantez scopes under matched parameters.
2. **Induction Failure:** The retrieval ratios for all architectures are below $1.0$, indicating that none of the models succeeded in resolving prefix-copying logic under the limited epoch sweep.
3. **Entropy Balance:** GFA models maintain a softer attention distribution (higher entropy) and lower peak attention weights than Softmax.

---

## 3. Performance & Memory Profile Sweep (Train Mode, $B=16$)

Throughput (median and IQR over 3 repetitions) and VRAM usage were swept across context lengths $L \in \{512, 1024, 2048, 4096\}$ in training mode:

### Context Length Sweep Results

* **Softmax Attention Baseline:**
  * **$L=512$:** Throughput: **$673,137.5$** tokens/s (IQR: $2,758.1$) | Alloc VRAM: $662.7$ MB | Reserve VRAM: $814.0$ MB
  * **$L=1024$:** Throughput: **$275,527.0$** tokens/s (IQR: $1,647.5$) | Alloc VRAM: $2,274.3$ MB | Reserve VRAM: $2,478.0$ MB
  * **$L=2048$:** Throughput: **$136,673.4$** tokens/s (IQR: $218.0$) | Alloc VRAM: $8,645.3$ MB | Reserve VRAM: $9,006.0$ MB
  * **$L=4096$:** **Out-Of-Memory (OOM)**.

* **GFA-Split:**
  * **$L=512$:** Throughput: **$188,360.0$** tokens/s (IQR: $1,485.0$) | Alloc VRAM: $1,684.1$ MB | Reserve VRAM: $1,710.0$ MB
  * **$L=1024$:** Throughput: **$85,281.2$** tokens/s (IQR: $54.8$) | Alloc VRAM: $6,363.9$ MB | Reserve VRAM: $6,446.0$ MB
  * **$L=2048$:** **Out-Of-Memory (OOM)**.
  * **$L=4096$:** **Out-Of-Memory (OOM)**.

* **GFA-Shared:**
  * **$L=512$:** Throughput: **$188,115.5$** tokens/s (IQR: $1,026.1$) | Alloc VRAM: $1,698.8$ MB | Reserve VRAM: $1,730.0$ MB
  * **$L=1024$:** Throughput: **$85,062.1$** tokens/s (IQR: $107.5$) | Alloc VRAM: $6,394.9$ MB | Reserve VRAM: $6,466.0$ MB
  * **$L=2048$:** **Out-Of-Memory (OOM)**.
  * **$L=4096$:** **Out-Of-Memory (OOM)**.

---

## 4. Verdict
Refactoring GFA under strict parameter budget controls ($S=13$) reveals that **GFA-Split does not outperform standard Softmax Attention** on nested hierarchical scopes. Under eager execution, its training throughput is **3.2x to 3.5x slower** than Softmax, and it triggers OOM at $L=2048$ (whereas Softmax successfully scales to $L=2048$ with 8.6 GB memory).

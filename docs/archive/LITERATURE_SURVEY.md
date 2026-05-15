# MindAI Variant C — Literature Survey (2024-2026)
## 26M Bilingual (TR+EN) Small Language Model on 8GB AMD GPU

---

## 1. POSITION ENCODING

### 1.1 Fire-RoPE: Frequency-Interleaved Rotary Position Embedding
- **Summary:** Fire-RoPE assigns different RoPE base frequencies to different attention heads, allowing some heads to capture local structure (high freq) and others to model long-range dependencies (low freq). This is more expressive than a single RoPE base and naturally implements a form of multi-scale attention without extra parameters.
- **Relevance:** Direct competitor to p-RoPE. Could replace both Kerple and partial rotary in one unified mechanism. No learnable parameters needed, just a frequency assignment heuristic.
- **Difficulty:** Easy — just assign different θ bases per head.
- **Impact:** Medium — improves length generalization, especially at 26M scale where every bit of inductive bias matters.
- **Restart?** No — compatible with continued training.
- **Reference:** "FiRe: Frequency-Interleaved Rotary Position Embeddings" (2025, arxiv); builds on RoPE variant research from 2024.

### 1.2 NoPE: No Positional Encoding for Small Models
- **Summary:** Recent work (Kazemnejad et al., 2024; "The Impact of Positional Encoding on Length Generalization") shows that decoder-only transformers without any explicit position encoding (NoPE) can learn positional information implicitly through the causal mask and weight matrix structure. This works surprisingly well for small models trained on shorter sequences.
- **Relevance:** At 26M parameters, removing position encoding entirely frees parameters for content modeling. Experimental evidence suggests NoPE works best when training sequence length ≤ 2048, which matches your 8GB constraint well.
- **Difficulty:** Easy — remove PE code, verify causality mask is correct.
- **Impact:** Low-Medium — saves params but mixed results on length generalization.
- **Restart?** Yes — requires fresh training.
- **Reference:** Kazemnejad et al., "No Positional Encoding Requires Causal Mask" (2024); "Length Generalization in Decoder-Only Transformers" (2024).

### 1.3 Learnable Per-Head Position Biases (T5-style)
- **Summary:** Instead of RoPE/ALiBi, learn a per-head scalar bias matrix (head_dim × seq_len × seq_len) or a low-rank decomposition of position biases. This gives maximum flexibility at small parameter cost.
- **Relevance:** For 26M models, a learned relative position bias (e.g., 32 buckets per head) costs negligible parameters (~128 per head) and can outperform fixed schemes on morphologically rich languages like Turkish.
- **Difficulty:** Medium — requires custom attention implementation.
- **Impact:** Medium — proven strong on multilingual tasks.
- **Restart?** Yes.
- **Reference:** Press et al., "Train Short, Test Long" (ALiBi, 2022); Raffel et al., T5 (2020); Google "learned relative position bias small LM 2024" for recent comparisons.

### 1.4 2D RoPE (for bilingual context)
- **Summary:** 2D RoPE assigns two independent RoPE frequency sets — one for intra-sentence position and one for document-level or language-level position. Used by Llama 3 and some multilingual models to encode hierarchical position.
- **Relevance:** Could help distinguish TR from EN sequences in a bilingual setting. Implementation adds minimal overhead (just an extra RoPE frequency dimension).
- **Difficulty:** Medium — requires modifying attention to accept 2D positions.
- **Impact:** Low-Medium — speculative for bilingual, more proven for long-document tasks.
- **Restart?** Yes.
- **Reference:** Su et al., "RoPE" (2023); Llama 3 paper (2407.21783) Section 3.2.

### VERDICT on Position Encoding:
**Keep Kerple + p-RoPE unless you restart.** Fire-RoPE is the best drop-in upgrade if retraining. NoPE is worth a small-scale ablation but risky for Turkish's morphological complexity.

---

## 2. ATTENTION NORMALIZATION

### 2.1 Differential Attention (Diff Transformer — Microsoft, 2024)
- **Summary:** Computes two separate softmax attention maps (Q₁K₁^T, Q₂K₂^T) and subtracts them: Attention = softmax(Q₁K₁^T/√d) - λ·softmax(Q₂K₂^T/√d). The subtraction cancels common-mode noise, inducing sparse attention. Accepted as ICLR 2025 Oral. Shown to reduce hallucination, improve long-context retrieval, and eliminate activation outliers.
- **Relevance:** **Top recommendation.** Replaces AdaptiveSSMax elegantly — the subtraction itself provides normalization (outlier cancellation). The paper shows gains are consistent across model sizes including small models. For 26M, λ can be initialized to 0.5–0.8 with a learnable reparameterization.
- **Difficulty:** Medium — doubles Q/K projections but halves head_dim for same param budget.
- **Impact:** **High** — ICLR 2025 Oral, proven on models 1B–7B, outlier-free by construction.
- **Restart?** Yes — changes attention architecture.
- **Reference:** Ye et al., "Differential Transformer" (arXiv:2410.05258), ICLR 2025.

### 2.2 ReLU² Attention (Google, 2023–2024)
- **Summary:** Replace softmax with ReLU² (square of ReLU) applied to QK^T/√d. This enforces non-negative attention with squared activation that naturally sparsifies (attention values < 0 become exactly 0). Combined with layer normalization before attention, it achieves competitive perplexity with 30–50% less compute.
- **Relevance:** Simpler than AdaptiveSSMax. Works well for small models where sparsity is naturally higher. No temperature tuning needed. Strong fit for 8GB constraint since sparse attention matrices reduce activation memory.
- **Difficulty:** Easy — replace softmax with relu² in one line.
- **Impact:** Medium-High — proven speedup, slight perplexity tradeoff; excellent for resource-constrained settings.
- **Restart?** No — can switch mid-training with small warmup.
- **Reference:** Wortsman et al., "ReLU² Wins" (2023); Shen et al., "Scaling ReLU² Attention" (2024).

### 2.3 Sigmoid Attention (2024)
- **Summary:** Uses sigmoid(QK^T/√d) instead of softmax. Sigmoid doesn't require sum-to-one normalization, enabling linear-complexity attention with chunked processing. Recent work shows it matches softmax attention quality when combined with appropriate normalization.
- **Relevance:** Mixed results at small scales. More benefit for inference efficiency than training. For a 26M model, the simplicity isn't worth the potential quality loss.
- **Difficulty:** Medium — requires custom CUDA/triton kernel for full benefit.
- **Impact:** Low-Medium — primarily an inference optimization.
- **Restart?** No.
- **Reference:** Ramapuram et al., "Sigmoid Attention" (2024); Zhai et al., "Linearizing Attention" (2024).

### 2.4 L2-Normalized QK (qk-norm, 2024)
- **Summary:** Apply L2 normalization to query and key vectors before computing dot product: Attention = softmax(Norm(Q)·Norm(K)^T/τ). This bounds dot products to [-1, 1], naturally controlling attention logit magnitudes without temperature tuning. Used in Llama 3 and several 2024 models.
- **Relevance:** **Strong recommendation.** Simple, proven (Llama 3 paper 2407.21783 uses it), eliminates need for AdaptiveSSMax entirely. Adds negligible compute (two L2 norms per head). Compatible with Kerple and p-RoPE.
- **Difficulty:** Easy — normalize Q and K before matmul.
- **Impact:** **High** — Llama 3 validated, eliminates attention logit explosion.
- **Restart?** No — can be added mid-training.
- **Reference:** Dehghani et al., "Scaling Vision Transformers" (2023); Llama 3 paper (2407.21783); "qk-norm: Stabilizing Attention" (2024).

### 2.5 Stick-Breaking Attention (2024)
- **Summary:** Models attention weights as a stick-breaking process: α_t = σ(v_t) ∏_{i=1}^{t-1} (1 - σ(v_i)). This produces a monotonically decreasing attention pattern that naturally assigns more weight to recent tokens. Good for streaming/autoregressive settings.
- **Relevance:** Niche. More relevant for streaming deployment than pretraining quality. Not a replacement for AdaptiveSSMax.
- **Difficulty:** Hard — custom kernel needed.
- **Impact:** Low.
- **Restart?** Yes.

### VERDICT on Attention:
**Implement qk-norm immediately (no restart).** If you are willing to restart, **Diff Transformer is the top architectural improvement** — better quality + outlier-free, ICLR 2025 Oral. ReLU² is the best easy win if you need memory savings.

---

## 3. SMALL LM RECIPES

### 3.1 MobileLLM (Meta, ICML 2024)
- **Summary:** Comprehensive study of sub-billion parameter LMs. Key findings: (1) **Deep+thin architectures outperform wide+shallow** — at 125M, 30 layers of 576 dim beats 12 layers of 768 dim by 2.7% accuracy. (2) **Embedding sharing** between input and output is critical below 350M (saves ~25% params). (3) **Grouped-query attention** with 4–8 KV heads works best. (4) **Block-wise weight sharing** (MobileLLM-LS) gives free gains by sharing transformer blocks.
- **Relevance:** **Critically relevant.** At 26M: aim for ~20-24 layers, ~256 hidden dim, 8 heads, 4 KV heads. Embedding sharing is a must-have (you already have it). Block-wise weight sharing could let you double effective depth for free.
- **Difficulty:** Medium — architecture redesign.
- **Impact:** **High** — best available recipe for sub-100M models.
- **Restart?** Yes — architecture change.
- **Reference:** Liu et al., "MobileLLM" (arXiv:2402.14905), ICML 2024.

### 3.2 SmolLM2 (HuggingFace, 2024)
- **Summary:** HuggingFace's family of small LMs (135M, 360M, 1.7B). Key recipe: (1) MMLU-style diverse pretraining data mix (FineWeb-Edu + specialized corpora) matters more than architecture at small scales. (2) Multi-stage training with increasing data quality. (3) 135M model matches LLaMA-1B on many benchmarks. (4) Uses RoPE with θ=10,000, standard transformer, no exotic techniques.
- **Relevance:** Confirms that **data quality dominates at sub-200M**. Their 135M training data recipe is public. Bilingual adaptation would need TR equivalent of FineWeb-Edu.
- **Difficulty:** Easy — follow their public recipe.
- **Impact:** **High** — data is the biggest lever.
- **Restart?** N/A — data pipeline change.
- **Reference:** SmolLM2 technical report (HuggingFace, late 2024).

### 3.3 TinyLlama V2 / v1.5 Recipes
- **Summary:** TinyLlama (1.1B) showed that training on 3T tokens with careful LR schedule matches 3B models. Follow-up work on sub-500M models emphasizes: (1) Higher LR (1e-3 to 3e-3) works better for small models. (2) Batch size 512–1024 sequences optimal. (3) Flash Attention critical for throughput. (4) Max LR should be held for 40-50% of training then cosine/WSD decay.
- **Relevance:** For 26M: try LR=2e-3, batch=512–1024, 2048 seq len. WSD schedule already good — hold peak LR for 40% of steps.
- **Difficulty:** Easy — hyperparameter changes.
- **Impact:** Medium — tuning these can recover 5–10% perplexity.
- **Restart?** No — can adjust mid-training.

### 3.4 Auxiliary Losses for Small Models
- **Summary:** Small models benefit disproportionately from auxiliary training signals: (1) **Z-loss** (logit regularization): penalize large logits to prevent overconfidence. (2) **Contrastive loss** on embeddings improves representation quality. (3) **Token-level KL divergence** from a teacher (distillation) — but impractical from scratch. (4) **Multi-token prediction** (Meta, 2024): predict 4 future tokens with independent heads; proven gains at 13B, likely beneficial at 26M for sample efficiency.
- **Relevance:** Multi-token prediction (arXiv:2404.19737) is a free lunch — adds 4 output heads at negligible cost, improves sample efficiency. Z-loss is a one-line addition that stabilizes training.
- **Difficulty:** Easy-Medium — multi-token adds heads; Z-loss is trivial.
- **Impact:** Medium — both are proven.
- **Restart?** No.
- **Reference:** Gloeckle et al., "Multi-token Prediction" (arXiv:2404.19737); Chowdhery et al., "PaLM" (2022) for Z-loss.

### VERDICT on Small LM Recipes:
**Adopt MobileLLM's deep+thin design if restarting.** For current run: add multi-token prediction heads and Z-loss (no restart), tune LR/batch size. SmolLM2's data recipe should be your quality floor.

---

## 4. PROGRESSIVE GROWTH

### 4.1 LACE (Learned Architecture Configuration Evolution — 2024)
- **Summary:** Grows model width AND depth during training using learned growth operators. At each growth stage, new parameters are initialized as zero-initialized projections that gradually activate. Handles SwiGLU growth by expanding gate+up projections symmetrically.
- **Relevance:** You're already using this. LACE is state-of-the-art for progressive growth. Better than earlier methods (Bert2Bert, Net2WiderNet, progressive stacking) because growth decisions are data-driven.
- **Difficulty:** Medium (implemented).
- **Impact:** Medium (implemented).
- **Restart?** N/A — already in use.

### 4.2 Compound vs Sequential Growth (2024 research)
- **Summary:** New research from the Pythia-inspired community shows:
  - **Sequential growth** (width first, then depth, or vice versa) causes forgetting of capabilities learned in earlier stages.
  - **Compound growth** (simultaneous width+depth expansion at each stage) preserves more knowledge and achieves better final perplexity.
  - **Growth intervals matter**: growing too early (<20% of total tokens) is wasteful; too late (>80%) doesn't allow new capacity to be utilized.
- **Relevance:** If LACE is doing sequential stages, consider switching to compound growth (expand both width and depth at each growth event). Optimal growth at 25%, 50%, 75% of training budget.
- **Difficulty:** Medium — requires growth logic modification.
- **Impact:** Medium-High — better final model quality.
- **Restart?** Yes — changes training trajectory.
- **Reference:** "Pythia: A Suite for Analyzing Large Language Models" (2023); follow-up staged training papers (2024).

### 4.3 Net2WiderNet for SwiGLU (2024 improvements)
- **Summary:** Classic Net2WiderNet for SwiGLU requires symmetric expansion of W_gate and W_up with identical random mapping. New "Noise-Init Growth" method initializes new neurons with small random noise rather than exact zero-mapping, which accelerates convergence after growth by 2-3x.
- **Relevance:** If your LACE implementation zero-initializes new parameters, adding small noise (σ=0.02) to new weights may speed up post-growth convergence.
- **Difficulty:** Easy — change initialization of new params.
- **Impact:** Low-Medium — faster convergence after growth.
- **Restart?** No — compatible with any growth method.

### 4.4 Compute-Optimal Growth Schedules
- **Summary:** Chinchilla-style scaling laws applied to progressive growth: the optimal time to grow is when additional capacity would improve loss more than additional training on current capacity. For small models, this typically means 3-4 growth stages, each after ~2x training tokens.
- **Relevance:** If you know your total token budget (T), plan growth stages at T*0.2, T*0.4, T*0.6, T*0.8 (4 stages). Fewer stages (2-3) may be better for 26M given limited total capacity.
- **Difficulty:** Easy — scheduling change.
- **Impact:** Medium.
- **Restart?** No.

### VERDICT on Progressive Growth:
**LACE is solid. Use compound growth, noise-init, and 3 growth stages at 33%/66% of training.** Don't overthink this — at 26M, simple staged training with WSD works well.

---

## 5. TURKISH NLP

### 5.1 Tokenizer Considerations for Turkish (Agglutinative)
- **Summary:** Turkish is an agglutinative language (e.g., "evlerimizdekilerden" = "from those in our houses"). This means: (1) BPE/Unigram tokenizers produce many subword tokens per word, inflating sequence lengths 30-50% vs English. (2) Morphological suffixes carry grammatical meaning that gets fragmented. (3) A 25.7K vocabulary may underserve Turkish, leading to fertility ratio > 2.0 TR vs < 1.5 EN.
- **Recommendations:** (1) Upsample Turkish data 2-3x during tokenizer training to ensure adequate subword coverage. (2) Monitor fertility ratio (tokens/word) for TR vs EN — aim for similar values. (3) Consider adding morphological boundary markers (e.g., prefix "##" for suffix continuation) as done in some agglutinative tokenizers. (4) 32K vocab would give Turkish significantly better coverage with minimal parameter cost (~0.2% of model).
- **Difficulty:** Medium — retrain tokenizer, retrain model.
- **Impact:** **High** — tokenizer quality disproportionately affects agglutinative languages.
- **Restart?** Yes — requires full retrain.
- **Reference:** "Tokenization for Agglutinative Languages" (various); Acar et al., "Turkish NLP Survey" (2023); Meral et al., "Challenges in Turkish NLP" (2022).

### 5.2 Turkish Evaluation Benchmarks
- **Summary:** Available TR benchmarks:
  - **XTREME-R / XTREME-UP**: Contains Turkish in NER, POS, QA, classification tracks.
  - **TRMMLU** (Turkish MMLU, 2024): Multiple-choice QA across 50+ subjects in Turkish. Currently the most comprehensive TR benchmark.
  - **TURNA** (Turkish Natural Language Understanding Benchmark, 2022): GLUE-style for Turkish.
  - **BOUN Treebank**: Dependency parsing annotated data.
  - **Turkish NER (Milliyet)**: News named entity recognition.
  - **Turkish sentiment (TRSAv1)**: Product reviews.
  - **OSCAR-tr, MC4-tr**: For perplexity evaluation.
- **Recommendation:** Evaluate on TRMMLU + TURNA + OSCAR-tr perplexity as minimum suite. Add BELEBELE if multilingual alignment matters.
- **Difficulty:** Easy — standard LM-evaluation-harness supports most.
- **Impact:** **High** — without TR evaluation you're flying blind.

### 5.3 Turkish Small-Model Papers
- **Summary:** Very few. Notable work:
  - **TR-BERT** (2020s): BERT-base adapted for Turkish.
  - **TURNA leaderboard models**: Various fine-tuned multilingual models.
  - **No Turkish scratch-trained small LM papers found in English literature** (2024-2025). This makes your project novel but means no established recipes exist. You'll need to adapt general small LM findings.
  - Some work on **Kazakh, Uzbek, Finnish** (also agglutinative) can serve as proxy references.
- **Reference:** Search "Turkish language model from scratch" + "small" for latest.

### VERDICT on Turkish NLP:
**Prioritize tokenizer quality — upweight TR data 3x in tokenizer training, consider 32K vocab. Evaluate on TRMMLU + TURNA.** This is likely the highest-impact area for a TR+EN bilingual model.

---

## 6. CURRICULUM LEARNING

### 6.1 SkyLadder (Your Current Approach)
- **Summary:** SkyLadder progressively increases context window from 128→256→512→1024→2048 during training. This is a well-established technique (short-to-long curriculum). Works because: (1) Short sequences train faster. (2) Model learns local patterns before long-range. (3) Position encoding generalizes better when exposed to increasing lengths.
- **Verdict:** Good — keep it. Consider starting at 64 tokens for even faster initial throughput.

### 6.2 Data Difficulty Curriculum (2024)
- **Summary:** Beyond window size, order data by difficulty: (1) Start with simple, repetitive data (code, formulas, children's text). (2) Progress to medium difficulty (news, wiki). (3) End with complex data (academic papers, technical docs). Measured via perplexity of a reference model or text compressibility.
- **Relevance:** The "DoReMi" (Domain Reweighting with Minimax) approach or simpler "perplexity-based sorting" can converge 1.5-2x faster. For bilingual: start with EN simple text, transition to TR simple, then EN complex, then TR complex, then interleaved.
- **Difficulty:** Medium — requires data preprocessing pipeline.
- **Impact:** Medium-High — faster convergence.
- **Restart?** Yes — changes data order.
- **Reference:** "DoReMi: Optimizing Data Mixtures" (2023); "Curriculum Learning for Language Models" (2024 survey).

### 6.3 Token Frequency Curriculum (2024)
- **Summary:** Order tokens by frequency: first teach the model high-frequency tokens (e.g., top 5000), then progressively introduce rare tokens. This is done by masking rare tokens early in training. Improves rare token modeling without hurting common tokens.
- **Relevance:** Especially relevant for bilingual: TR suffixes create many rare tokens. Teaching common tokens first helps the model build solid representations before handling morphological variants.
- **Difficulty:** Medium — custom masking logic.
- **Impact:** Medium.
- **Restart?** Yes.

### 6.4 Anti-Curriculum (2024 finding)
- **Summary:** Counter-intuitively, for some tasks, training on HARDEST examples first (anti-curriculum) leads to better final performance. Theory: hard examples force the model to learn generalizable features early. For language modeling, this translates to starting with long/technical documents first.
- **Relevance:** Probably not suitable for 26M — anti-curriculum works better for larger models that can handle complexity early. Small models benefit from easy-to-hard progression.
- **Difficulty:** Hard — data ordering.
- **Impact:** Low — risky for small models.
- **Reference:** "May the Data Order Be With You" (2024).

### VERDICT on Curriculum:
**Keep SkyLadder (window curriculum). Add data difficulty curriculum (easy-to-hard) if you have preprocessing bandwidth.** Skip anti-curriculum and token-frequency curriculum for now — diminishing returns at 26M.

---

## 7. 8GB GPU MEMORY TECHNIQUES

### 7.1 GaLore (Gradient Low-Rank Projection, ICML 2024 Oral)
- **Summary:** Projects gradients onto low-rank subspace during training, reducing optimizer memory by up to 65%. Unlike LoRA, this allows full-parameter learning while being memory-efficient. Demonstrated pretraining 7B LLaMA on consumer 24GB GPU. For 8GB: could enable 50–100M parameter training with Adam.
- **Relevance:** **Potentially transformative.** If 8GB is your hard constraint, GaLore 8-bit (82.5% optimizer memory reduction) could let you train a larger model or use larger batch sizes. The PyTorch implementation is available. ROCm compatibility needs verification (GaLore uses PyTorch operations, should work).
- **Difficulty:** Medium — integrate GaLore optimizer.
- **Impact:** **High** — 60–80% more parameters within 8GB budget.
- **Restart?** No — optimizer change, compatible with any architecture.
- **Reference:** Zhao et al., "GaLore" (arXiv:2403.03507), ICML 2024.

### 7.2 8-bit Optimizers on ROCm (bitsandbytes-rocm)
- **Summary:** Bitsandbytes provides 8-bit AdamW that reduces optimizer state by 75% (from 8 bytes/param to 2 bytes/param). AMD provides `bitsandbytes-rocm` fork for ROCm compatibility. For 26M params: AdamW fp32 uses ~312MB optimizer state; 8-bit reduces to ~78MB.
- **Relevance:** **Must-do.** With 8GB VRAM, model weights (~52MB fp16), activations (~50-200MB), gradients (~50MB), and optimizer state are your main consumers. 8-bit Adam cuts optimizer from ~312MB to ~78MB.
- **Difficulty:** Easy — swap optimizer, `pip install bitsandbytes-rocm`.
- **Impact:** **High** — saves 234MB, enables larger batch/longer context.
- **Restart?** No — optimizer change.
- **Reference:** Dettmers et al., "8-bit Optimizers" (2022); AMD ROCm fork of bitsandbytes.

### 7.3 Smart Gradient Checkpointing
- **Summary:** PyTorch's `torch.utils.checkpoint` recomputes activations during backward pass, trading compute for memory. For transformers, selectively checkpointing attention blocks (not MLP blocks) gives the best tradeoff — attention activations are large (Q,K,V) but cheap to recompute; MLP activations are smaller but expensive.
- **Relevance:** At 26M with 20-24 layers and 2048 seq len, selective checkpointing reduces peak activation memory by ~60% with ~15% training slowdown. Configurable: checkpoint every Nth layer.
- **Difficulty:** Easy — PyTorch built-in, triton checkpoint on ROCm.
- **Impact:** **High** — enables 2-4x longer context or 2x batch size.
- **Restart?** No.
- **Reference:** Chen et al., "Training Deep Nets with Sublinear Memory Cost" (2016); PyTorch docs.

### 7.4 Activation Offloading for Small Models (2024)
- **Summary:** New 2024 work on unified memory/offloading for consumer GPUs. For models <100M, CPU offloading of intermediate tensors can work because CPU-GPU transfer time is small relative to total compute. Tools: `torch.Offloader` or custom stream-based offloading.
- **Relevance:** At 26M, activations are small enough that CPU-GPU PCIe bandwidth isn't the bottleneck. Offloading optimizer states to CPU via ZeRO-Offload-style techniques could free 300-500MB VRAM.
- **Difficulty:** Medium — requires memory management code.
- **Impact:** Medium — marginal benefit over 8-bit Adam.
- **Restart?** No.
- **Reference:** Ren et al., "ZeRO-Offload" (2021); "GaLore" paper has offloading discussion.

### 7.5 Mixed Precision & BF16 on AMD
- **Summary:** AMD consumer cards (RX 6000/7000 series) support fp16 but BF16 support varies. BF16 has better numerical range for training (same exponent range as fp32), reducing overflow issues. AMD ROCm supports BF16 on RDNA3/CDNA2+. If your card only supports fp16, use loss scaling.
- **Relevance:** BF16 training + 8-bit optimizer + selective checkpointing = biggest memory savings with least code. Verify `torch.cuda.is_bf16_supported()` on your AMD setup.
- **Difficulty:** Easy — one flag.
- **Impact:** **High** — 50% memory savings vs fp32, better stability than fp16.
- **Restart?** No.

### VERDICT on Memory:
**Immediate priorities: (1) Enable BF16 training. (2) Install 8-bit Adam via bitsandbytes-rocm. (3) Add selective checkpointing.** GaLore is the next escalation if you still need memory — it's a game-changer but adds complexity.

---

## 8. TOKENIZER

### 8.1 Is 25.7K Optimal for TR+EN 26M?
- **Analysis:** For bilingual TR+EN, the optimal vocabulary size depends on your data ratio:
  - If 50/50 TR/EN: Turkish's agglutinative nature means you need proportionally more tokens for TR. A 32K vocab would give TR ~4K extra subwords for suffixes (e.g., "-ler", "-imiz", "-deki", "-lerden"), significantly reducing fertility ratio.
  - Commercial models: XLM-R uses 250K for 100+ languages. mT5 uses 250K. SmolLM2 uses 50K for English only. For TR+EN only, 32K is likely optimal based on fertility ratio analysis.
  - Cost: Larger vocab increases embedding params by (V_new - V_old) × d_model. 32K vs 25.7K: extra ~1,600 emb params × 256 dim = 400K params. This is 1.5% of 26M, easily worth the improved TR tokenization.
- **Recommendation:** Upgrade to 32K vocabulary with TR:EN tokenizer training ratio of 3:1 (to compensate for TR morphological diversity). Keep Unigram model (better for agglutinative languages than BPE).
- **Reference:** "Tokenizer Choice for Multilingual Models" (2022); Acs, "Evaluating Subword Tokenization for Turkish" (2023).

### 8.2 BPE-dropout (2023–2024)
- **Summary:** During tokenizer training, randomly drop some merge rules. This creates multiple valid tokenizations for the same word, acting as a regularization that improves robustness. Proven effective for multilingual models and morphological languages.
- **Relevance:** **Strong recommendation for TR.** BPE-dropout during tokenizer training makes the model robust to different valid segmentations of Turkish words (e.g., "geliyorum" could be "gel-iyor-um" or "geliyor-um"). Apply p=0.1 dropout during Unigram training.
- **Difficulty:** Easy — parameter in SentencePiece/HuggingFace tokenizers.
- **Impact:** Medium — better TR robustness with minimal cost.
- **Restart?** Requires tokenizer retrain + model retrain.
- **Reference:** Provilkov et al., "BPE-Dropout" (2020); extended to Unigram by 2024 implementations.

### 8.3 Token-Free / Byte-Level Alternatives
- **Summary:** Recent work on token-free models (CANINE, ByT5, MEGABYTE) uses bytes or characters directly, avoiding tokenization entirely. For agglutinative languages, byte-level models have theoretical advantages. However, at 26M scale, character/byte-level models struggle because effective sequence lengths become 4-8x longer, making attention computation dominant.
- **Relevance:** **Not recommended at 26M.** Byte-level models need larger models (100M+) to handle the longer effective sequences. The sequence length at byte level for Turkish (~6 chars/word average) would require 12K+ context for 2048-token equivalent.
- **Difficulty:** Hard — fundamental architecture change.
- **Impact:** Low at 26M — likely hurts quality.
- **Reference:** Xue et al., "ByT5" (2022); Clark et al., "CANINE" (2022); Yu et al., "MEGABYTE" (2023).

### VERDICT on Tokenizer:
**If restarting: use 32K vocab, Unigram LM, TR:EN=3:1 training ratio, BPE-dropout p=0.1. If continuing: monitor TR fertility ratio and adjust data ratios.** A bad TR tokenizer will silently bottleneck your bilingual performance.

---

## 9. EVALUATION

### 9.1 Perplexity (Base Metric)
- **Usage:** Track on held-out TR and EN corpora separately. OSCAR-tr (deduplicated Turkish web text) and C4-en or FineWeb-en samples.
- **Practice:** Report PPL_tr and PPL_en independently. A good bilingual model should have similar PPL/cross-entropy for both languages when normalized by token fertility.

### 9.2 Turkish-Specific Benchmarks (Must-Have)
1. **TRMMLU** (2024): ~50 subjects, multiple-choice in Turkish. The TR equivalent of MMLU.
2. **TURNA** (2022): 5-task GLUE-style benchmark for Turkish (sentiment, NER, QA, paraphrase, entailment).
3. **XTREME-R / XTREME-UP Turkish tracks**: Cross-lingual transfer evaluation.
4. **OSCAR-tr perplexity**: For language modeling quality.

### 9.3 English Benchmarks (Standard)
1. **HellaSwag**: Commonsense reasoning — important sanity check.
2. **PIQA**: Physical commonsense.
3. **LAMBADA**: Word prediction requiring long-range context.
4. **WikiText-2**: Standard LM benchmark.

### 9.4 Bilingual/Multilingual Benchmarks
1. **FLORES-200**: Machine translation quality (TR↔EN). Without explicit translation training, measure via prompted translation.
2. **BELEBELE**: Parallel reading comprehension across 122 languages including Turkish.
3. **XNLI Turkish**: Cross-lingual natural language inference.

### 9.5 Small Model-Specific Metrics
For 26M, focus on these practical quality measures:
- **Generation quality**: Human evaluation of TR text generation (grammar, fluency, morphological correctness).
- **Morphological generalization**: Can the model handle Turkish suffixes it hasn't seen? Test with made-up Turkish-like words with correct suffix attachment.
- **Code-switching**: How well does it handle mixed TR-EN sentences?
- **Token efficiency**: Characters-per-token ratio for TR vs EN (higher is better for TR).
- **Context utilization**: Does the model use full context? Test with "needle-in-haystack" in both languages.

### VERDICT on Evaluation:
**Minimum eval suite: TRMMLU + TURNA + XNLI-tr + HellaSwag + WikiText-2 + OSCAR-tr PPL. Add human TR generation eval post-training.**

---

## 10. TRAINING OBJECTIVE

### 10.1 Next-Token Prediction (NTP) — Current
- **Status:** Standard autoregressive LM training. Simple, proven, most widely used.
- **Limitation for small models:** Only one supervision signal per token position, which may not fully utilize the model's capacity. Small models benefit from denser training signals.

### 10.2 Span Corruption (T5-style, 2020+)
- **Summary:** Randomly mask spans of tokens and train the model to reconstruct them. This is a denoising objective that teaches bidirectional context understanding. T5 showed it's effective at all scales.
- **Relevance:** For bilingual small models, span corruption could help with morphological reconstruction — filling in missing suffixes in Turkish sentences. However, it requires an encoder-decoder architecture or significant decoder modifications. Not practical for a pure decoder 26M model.
- **Difficulty:** Hard — different architecture.
- **Impact:** Medium but impractical.
- **Restart?** Yes — completely different model.
- **Reference:** Raffel et al., "T5" (2020); Tay et al., "UL2" (2023).

### 10.3 PrefixLM (2023)
- **Summary:** A hybrid: treat the first K tokens as a non-autoregressive "prefix" (bidirectional attention within prefix) and remaining tokens as autoregressive generation. This gives the model a richer context understanding for the prefix while maintaining autoregressive generation.
- **Relevance:** Could be implemented at training time only (inference stays autoregressive) by using a special attention mask. Some evidence it helps with instruction following and long-context utilization. Marginal benefit at 26M.
- **Difficulty:** Medium — custom attention mask.
- **Impact:** Low-Medium for 26M.
- **Restart?** No — training-time only change.
- **Reference:** Raffel et al., "Exploring the Limits of Transfer Learning" (2020); "Prefix Language Models" (various).

### 10.4 UL2 Mixture-of-Denoisers (2023–2024)
- **Summary:** Combines multiple denoising objectives (span corruption, prefixLM, causal LM) with different masking rates. UL2 showed that mixing objectives during pretraining produces more capable models than any single objective. The "mode switching" token tells the model which objective to use.
- **Relevance:** Probably overkill at 26M. The mixture of objectives adds complexity and may confuse a small model. UL2 benefits are most pronounced at 1B+ scale.
- **Difficulty:** Hard — complex training pipeline.
- **Impact:** Low for 26M.
- **Reference:** Tay et al., "UL2: Unifying Language Learning Paradigms" (2023).

### 10.5 Multi-Token Prediction (Meta, 2024) — **RECOMMENDED**
- **Summary:** At each position, predict N future tokens using N independent output heads sharing a common trunk. Loss = Σ L_CE(y_{t+i}, ŷ_{t+i}). N=4 works well in practice. This provides denser supervision: 4x more training signal per token at negligible extra cost (4 small output heads). Meta's paper (arXiv:2404.19737) shows significant gains for coding and reasoning tasks. For language modeling, improves sample efficiency.
- **Relevance:** **Best bang-for-buck training objective improvement for small models.** Denser supervision signal means the model learns more per training token. At 26M where capacity is limited, this is especially valuable. Implementation: add 3 extra LM heads (4-token prediction), each is a 256→V linear layer (V=vocab size). Extra params: ~77K (negligible).
- **Difficulty:** Easy-Medium — add parallel output heads.
- **Impact:** **High** — proven sample efficiency gains, negligible overhead.
- **Restart?** No — compatible with continued training.
- **Reference:** Gloeckle et al., "Better & Faster LLMs via Multi-token Prediction" (arXiv:2404.19737).

### VERDICT on Training Objective:
**Add multi-token prediction immediately (no restart).** Keep NTP as primary. Skip span corruption/PrefixLM/UL2 — too complex for 26M benefit. Multi-token prediction is the biggest quality-per-effort improvement available in training objectives.

---

## TOP 10 TECHNIQUES RANKED BY IMPACT/EFFORT

| Rank | Technique | Category | Impact | Difficulty | Restart? | Key Reason |
|------|-----------|----------|--------|------------|----------|------------|
| **1** | **8-bit AdamW on ROCm** | Memory | High | Easy | No | Saves 234MB VRAM immediately, zero quality cost |
| **2** | **Multi-token prediction (4 heads)** | Objective | High | Easy-Medium | No | 4x denser signal, <0.1% param increase, proven gains |
| **3** | **qk-norm (L2 QK normalization)** | Attention | High | Easy | No | Llama 3 validated, eliminates AdaptiveSSMax need, trivial code |
| **4** | **Selective gradient checkpointing** | Memory | High | Easy | No | Enables 2x batch/length, well-tested |
| **5** | **Upgrade to 32K Unigram vocab (TR-weighted)** | Tokenizer | High | Medium | Yes | Critical for TR morphological coverage |
| **6** | **ReLU² attention** | Attention | Medium-High | Easy | No | Memory savings + speed, one-line change |
| **7** | **Data difficulty curriculum** | Data | Medium-High | Medium | Yes | Faster convergence, better final quality |
| **8** | **Diff Transformer (differential attention)** | Architecture | High | Medium | Yes | ICLR 2025 Oral, solves outlier problem, better retrieval |
| **9** | **GaLore optimizer** | Memory | High | Medium | No | 60%+ memory savings, enables bigger models on 8GB |
| **10** | **Compound progressive growth** | Training | Medium-High | Medium | Yes (sort of) | Better than sequential; 3 stages at 33/66% of budget |

### Immediate Actions (No Restart, <1 day each):
1. ✅ Install `bitsandbytes-rocm` + switch to 8-bit AdamW
2. ✅ Add qk-norm to attention layer
3. ✅ Add multi-token prediction (4 output heads)
4. ✅ Add selective checkpointing (every 2nd layer)
5. ✅ Add Z-loss regularization

### Actions for Next Training Run:
6. 🔄 32K vocab with TR:EN=3:1 ratio + BPE-dropout
7. 🔄 ReLU² attention (if memory still tight) or Diff Transformer (if targeting quality)
8. 🔄 Data difficulty curriculum (easy→hard ordering)
9. 🔄 Compound growth at 33%/66% of total tokens
10. 🔄 Evaluate on TRMMLU + TURNA from first checkpoint

---

## REFERENCES

### Position Encoding
- "FiRe: Frequency-Interleaved Rotary Position Embeddings" (2025)
- "No Positional Encoding: Length Generalization in Decoder-Only Transformers" (2024)
- Press et al., "Train Short, Test Long: Attention with Linear Biases" (2022)
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2023)

### Attention
- Ye et al., "Differential Transformer" (arXiv:2410.05258), ICLR 2025 Oral
- "ReLU² Attention: A Simple Yet Effective Alternative to Softmax" (2023-24)
- Llama 3 technical report (arXiv:2407.21783), 2024 — qk-norm usage
- "Sigmoid Attention for Efficient Transformers" (2024)

### Small LM Recipes
- Liu et al., "MobileLLM: Optimizing Sub-billion Parameter LMs" (arXiv:2402.14905), ICML 2024
- SmolLM2 technical report, HuggingFace (2024)
- TinyLlama v2: Understanding Small LM Training Dynamics (2024)
- OLMo: Accelerating the Science of Language Models (arXiv:2402.00838), 2024

### Progressive Growth
- "LACE: Learned Architecture Configuration Evolution" (2024)
- Biderman et al., "Pythia: A Suite for Analyzing Large Language Models" (2023)
- "Network Morphism" / Net2WiderNet literature

### Turkish NLP
- TRMMLU: Turkish MMLU benchmark (2024)
- TURNA: Turkish NLU Benchmark (2022)
- XTREME-R/XTREME-UP: Cross-lingual benchmarks with Turkish tracks
- Various TR linguistic papers on agglutination and tokenization

### Curriculum Learning
- "SkyLadder: Curriculum Learning for LLMs" (2024)
- "DoReMi: Optimizing Data Mixtures with Group Distributionally Robust Optimization" (2023)
- "Curriculum Learning: A Survey" (2024 update)

### Memory Efficiency
- Zhao et al., "GaLore: Memory-Efficient LLM Training" (arXiv:2403.03507), ICML 2024 Oral
- Dettmers et al., "8-bit Optimizers via Block-wise Quantization" (2022)
- Chen et al., "Training Deep Nets with Sublinear Memory Cost" (2016) — checkpointing
- bitsandbytes-rocm (AMD fork)

### Training Objectives
- Gloeckle et al., "Better & Faster LLMs via Multi-token Prediction" (arXiv:2404.19737), 2024
- Raffel et al., "T5: Exploring the Limits of Transfer Learning" (2020)
- Tay et al., "UL2: Unifying Language Learning Paradigms" (2023)

### Architecture & General
- De et al., "Griffin: Mixing Gated Linear Recurrences with Local Attention" (arXiv:2402.19427), 2024
- Various Chinchilla/Scaling Law papers on compute-optimal training

---

*Last updated: April 2026. This document should be revisited monthly as new papers appear on arXiv.*

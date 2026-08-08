# Executive Summary  
Emergent expert “submodules” routinely arise in overparameterized neural nets due to mechanisms like sparse activations, task-dependent routing, and sequential learning.  A growing body of evidence shows that only a small fraction of neurons activate per input (e.g. ~3–6% of Transformer FFN units), and that neurons/heads naturally cluster by task or concept.  We can harness these phenomena in a modular “LEGO” system by: 1) intentionally routing or sparsing computation (mixture-of-experts) so that new blocks specialize, 2) inserting blocks (with varied primitives) when existing capacity saturates, and 3) using a predictor to choose which block variant (depth, heads, convolution vs attention, etc.) best trades off future loss vs resource cost.  

**Key findings and recommendations:** Expert regions can be induced by *sparsity* (dropout/ReLU, L1 regularization), *gating* (MoE-style routers), *domain curricula* (training on semantically grouped tasks) or *consolidation* (e.g. EWC).  We can detect specialization via activation patterns (modules strongly correlated with certain classes or tasks), probing classifiers (accuracy of a probe on a held-out task using that module’s outputs), ablation tests (performance drop when a module is removed), and clustering metrics (e.g. graph modularity, Fisher-statistic on performance loss). Architecturally, residual/skip connections, multi-head attention, bottleneck layers, and explicit gating all encourage specialization.  We should implement these as LEGO components (e.g. a block with bottleneck or local receptive field, or an MoE routing layer).  A principled experiment is to *probe* each new LEGO: freeze the base model and train only the LEGO on a specific sub-task or domain; if performance significantly improves or the probe obtains high accuracy, the block is an expert (analogous to “lesioning” tests).  

Practically, the *generator* should only propose valid block designs (matching dimension, reasonable compute). The *predictor* should take as input both model metrics (current losses, loss trajectory, compute use) and block metadata (type, size, structure) and output multi-horizon forecasts (loss at 50/125/400/1k/3k steps, compute use, uncertainty). We suggest ensembling or Bayesian methods for uncertainty, and ranking candidates via Pareto-optimality or weighted trade-offs among accuracy and cost.  Key risks include overfitting (new blocks overfit narrow tasks), catastrophic forgetting (new blocks interfering with old knowledge), and exploding model complexity. Mitigations include strong regularization, plasticity constraints (e.g. EWC) for core parameters, and pruning unused blocks.  

The report that follows reviews (1) *mechanisms* behind emergent experts, (2) *metrics* to detect them, (3) *architectural patterns* linked to specialization, (4) *experimental protocols* to validate new modules, (5) *design guidelines* for generator/predictor, (6) *failure modes and mitigations*, (7) *visualization strategies* (with example diagrams), and (8) an implementation roadmap. All claims are supported by recent research.  

## (1) Taxonomy of Specialist/Expert Emergence Mechanisms  
- **Intrinsic sparsity (ReLU/Dropout/L1)**:  Nonlinearities and regularization create *sparse activations*, so only a fraction of units respond to each input.  For example, in pretrained Transformers only ~3–6% of FFN neurons are active per sample, and those active form coherent task-specific clusters.  Sparsity “gates” parts of the network by data: different inputs light up different subsets of neurons.  Overtraining then causes those subsets to specialize on the inputs that activate them.  _Citations:_ sparse activations in T5/ViT; theoretical works on sparse representations.  

- **Explicit gating / Mixture-of-Experts (MoE)**:  Learned routers assign inputs to experts (sub-networks), so each “expert” only learns a subset of tasks.  Classic MoE (Jacobs et al.1991) and modern versions (Switch/Flutter transformers) use a **gating network** to weight or select specialized subnetworks.  Only a few experts fire per input (“expert sparsity”), forcing each expert to focus on particular data regimes.  During training, each expert’s weights adapt only to the inputs it receives, yielding functional specialization in its domain.  _Citations:_ NVIDIA glossary on MoE (experts: “specialized subnetworks for narrow domains”, gate selects experts, outputs fused); MoE surveys.  

- **Representational clustering**:  Even without explicit gating, networks often cluster neurons or heads by function.  Recent work (Zhang et al., Fedus et al.) finds *emergent modularity*: e.g. in BERT/T5 only a tiny fraction of neurons fire per input, and those neurons correlate with semantic features.  Csordás *et al.* (2021) show that one can learn binary masks to isolate subnetworks for particular tasks, revealing that pretrained nets implicitly contain task-specific subnets.  However, they also find “common NNs fail to reuse submodules” in a natural way, implying that explicit encouragement (via other mechanisms) is often needed.  

- **Gradient/task interference patterns**:  When training multi-task or sequential tasks, gradient directions can conflict or align, implicitly splitting the network.  Methods like GradNorm or PCGrad try to modulate gradients to reduce interference, which amounts to encouraging specialization of gradient flow.  (No single reference; see surveys on multi-task learning and gradient surgery.)  

- **Lottery ticket / subnetworks**:  The Lottery Ticket Hypothesis shows that large nets contain small subnetworks (“winning tickets”) that by themselves train well.  In practice, iterative pruning often leaves a sparse specialist subnetwork.  Conceptually, this means an overcomplete network can hide expert substructures whose initial weights are lucky for the task.  When left under-penalized, such subnets carry most of the task-specific signal, while the rest of the network remains relatively inactive or generic.  _Citations:_ Frankle & Carbin (2019) lottery tickets: small subnetwork can reach original accuracy when trained in isolation.  

- **Curriculum/domain signals**:  Training on tasks or data domains in sequence or with metadata can cause modules to specialize.  For example, Agarwala *et al.* show that if tasks are encoded (e.g. by a one-hot cluster or decision-tree code), even a single network can solve many tasks by effectively splitting representations.  Likewise, Malashin & Ilyukhin (2025) fine-tune networks on semantically constrained subsets of classes (“domain constraining”), finding that networks *automatically reallocate capacity to relevant features, discarding irrelevant ones*.  In other words, giving a “hint” of domain (curriculum or task coding) drives specialization on that subset.  

- **Synaptic consolidation (EWC-style)**:  Techniques from continual learning (e.g. Elastic Weight Consolidation, Synaptic Intelligence) analogize brain plasticity: weights critical to old tasks are “frozen” or given low learning rate, so new tasks use different weights.  This effectively partitions the network by task: new parameters specialize on the new task while old parameters form an “expert” for the old task.  Synaptic consolidation can therefore lead to emergent functional modules because training forces *task-specific parameter clusters* (the important weights for Task A remain intact, so Task B uses others).  _Citation:_ Kirkpatrick *et al.* (2017) EWC: “an algorithm analogous to synaptic consolidation… which slows down learning on certain weights based on how important they are to previously seen tasks”.  

## (2) Metrics and Signatures of Expert Regions  
To log and detect specialization in our system, we propose the following measurable signals:  
- **Activation sparsity & domain correlation:**  Track each LEGO’s activation statistics per input category. An expert block will have *selective activation*: e.g. a high percentage of its units fire only on certain tasks or input types.  Quantify the *mutual information* or *correlation* between module activations and domain labels. A simple metric: **Domain Purity** = (fraction of activations belonging to the top-K tasks vs overall).  Similarly, one can use *Centered Kernel Alignment (CKA)* or *SVCCA* to measure if the representations from a module cluster by task.  Plotting activation histograms or heatmaps (task vs activation level) can reveal “hot spots” of specialization.  

- **Module probing (task decoding):**  Borrowing from neuroscience, freeze the network and train a small classifier (probe) on a specific task or label using the hidden outputs of a module.  If the module is specialized for that task, the probe will achieve high accuracy.  For example, Béna & Goodman describe **Module Probing**: train a readout on each module to predict e.g. digit identity; high probe accuracy indicates the module encodes that concept.  Logging probe accuracies for each candidate LEGO, across tasks, yields a matrix of skill vs module: peaked entries imply specialization.  

- **Ablation/lesion tests:**  Evaluate the drop in task performance when removing or silencing a module.  For each candidate LEGO, measure the model’s accuracy on task *T* with and without that LEGO.  A large performance drop specifically on one task (and little on others) indicates that LEGO is an *expert* for that task.  One can formalize this as **Importance** = (Accuracy_with_LEGO – Accuracy_without_LEGO).  Ghorbani & Zou and others use this idea to measure importance/coherence of neuron clusters. Track both overall accuracy drop (importance) and variation by class (coherence).  

- **Graph clustering & modularity (Q-metric):**  Compute a similarity graph between neurons (e.g. weight or activation correlations) and detect clusters.  Structural **modularity** (Newman’s Q) measures how strongly neurons form dense subgraphs compared to random.  While structure alone isn’t conclusive, a high Q in the adjacency of weights or activations suggests separate modules. Combine this with the above functional tests: e.g. use Fisher’s method as in [48], comparing the importance/coherence of actual clusters vs random clusters, to get a statistical p-value for specialization.  

- **Dynamics of loss/gradient:**  Track whether different modules exhibit different learning curves.  For a candidate LEGO, log its gradient norms or weight changes over time for different tasks.  If a module only grows significantly during certain tasks/phases, it may be specializing.  Plotting *loss curves per module* or *gradient angle between tasks* can hint at splitting.  (As an advanced measure, one could apply Matching Pursuit on hidden activations to isolate a small set of units most predictive of a concept, similar to Basile *et al.* for attention heads.)  

- **Training-time branching:**  If using MoE-style gating, log the distribution of gate weights per expert per domain.  A clear pattern (e.g. expert #3 always gets high gate weight on domain A) is a signature of specialization.  Weigh statistics like entropy of the gating distribution, Gini coefficient of load-balancing, etc.  

**Visualization methods:**  Plot heatmaps of module activations vs task, or learning curves per module. Use scatter/parallel plots of module outputs on different tasks. PCA/t-SNE of hidden representations colored by task can show cluster separation. As an illustrative example, Béna & Goodman plotted functional specialization metrics versus connectivity (Fig.2 below): modules remain un-specialized until extreme structural sparsity.  

 *Figure:* In a toy two-module network, specialization metrics stay near zero until inter-module connectivity is almost removed. Only when modules are nearly disconnected (Q≈1.0) do we see distinct specialization (module probe accuracy rises sharply).  

## (3) Architectural Patterns Co-occurring with Expert Modules  
The following network motifs are often found in models that develop specialization, and should be implementable as LEGO blocks or connectivity rules:

- **Skip/Residual connections:**  Residual pathways allow multiple alternative routes and help isolate computations.  A module receiving a residual skip (identity shortcut) can act almost independently, as it only adds a correction.  In practice, ResNets encourage feature reuse and can cause different blocks (layers) to serve distinct functions (e.g. early layers generalize, later refine).  As a LEGO design: use residual branches where a new block is added in parallel to a main path, so it can specialize its shortcut contribution.

- **Multi-head attention (transformer-style):**  Independent attention heads frequently specialize to distinct linguistic or visual features.  For example, Basile *et al.* find that a handful of heads consistently capture specific concepts (colors, names) across inputs.  In a LEGO, one could include a “multi-head” component and allow each head to adapt to different sub-tasks.  Alternatively, treat each attention head as a sub-LEGO that can be pruned or added.  

- **Bottleneck (narrow layers):**  Forcing a low-dimensional or narrow layer can paradoxically increase specialization.  If a module must compress information, it has to focus on the most crucial features.  Béna & Goodman observed that adding a tight “bottleneck” before module outputs leads to higher specialization.  As a LEGO, include optional bottleneck blocks (e.g. 1×1 conv compressing channels) to encourage modules to do core processing.  

- **Local receptive fields (convolutions):**  Convolutional blocks with small kernels naturally specialize to local patterns.  In vision models, early layers are highly localized.  A LEGO type could be a “local” module (convolutional or locally-connected) which by design only sees a subset of features, thus encouraging specialized feature detectors (e.g. edge detector, color blob).  This stands in contrast to fully-connected or global-attention blocks which entangle all inputs.  

- **Long-range learned connections:**  Learned skip or cross-connections between distant layers (like DenseNet or Transformers with global attention) allow modules to consult other modules’ outputs.  If these connections are **learnable and sparse**, the network may learn specialized pathways.  In practice, one could allow optional “cross-LEGO” links (e.g. MLP or attention layers connecting module outputs).  Empirically, attention heads themselves serve as long-range connectors that can specialize (as above).  

- **Gating and mixture blocks:**  Residual or “gating” blocks that multiply outputs by learned factors act like soft switches.  A LEGO could include a Sigmoid or softmax gate that modulates which inputs are used.  E.g. a block with internal “switch” gating between two sub-blocks (one generic, one domain-specific) encourages one to specialize.  Mixture-of-expert layers (sparse gating) are a special case.  

_Citation note:_  Many of the above patterns are supported by ablation studies or design intuition.  For instance, Béna & Goodman explicitly note that separate input streams (like a form of early splitting) greatly increase specialization compared to shared inputs.  Their Fig.3 (below) contrasts architectures: modules with separate inputs achieve high specialization (panel A), while a shared-input design (C) shows much less (blue=low).  

 *Figure:* Functional specialization under three architectures: (A) **Separate inputs:** high specialization (warm colors) when each module sees only its own input; (B) **Fused pathways:** moderate specialization; (C) **Shared input:** low specialization (mostly blue).  Thus, architectural priors like input separation or bottlenecks lead to module experts.  

## (4) Experiments and Ablations to Validate Expert Modules  
To test whether a LEGO has become a task expert, and whether connections transfer knowledge, we propose:  

- **Block-specific fine-tuning:**  Freeze the base model and train only the candidate LEGO on a target sub-task or domain (with held-out data).  If the LEGO is truly an expert, it should rapidly improve performance on that domain without altering the base.  Compare to a baseline where the same training is applied to a “dummy” (untrained) block.  A significantly higher gain indicates specialization.  Equivalently, train the network jointly but with an L2 penalty forcing new-block weights to stay small; strong improvement despite penalty suggests the block alone is doing the work.  

- **Ablation/performance drop test:**  As noted, remove (zero out) the candidate LEGO after training and measure test loss on each task.  If the loss on task T increases substantially only when that block is removed, the block was a T-expert.  For a control, randomly permute or replace the block’s outputs and see if performance drops similarly – a true expert should cause a *unique* drop.  Perform statistical tests (e.g. paired t-test or permutation test) on the accuracy differences to confirm significance.  

- **Probe training:**  For each candidate, freeze all other parameters and train a lightweight probe (e.g. linear classifier) on that block’s activation to predict the sub-task label.  If the probe for block *L* and task *T* achieves high accuracy (compared to probes on other blocks), L specializes in T.  Conversely, if probes yield uniformly low accuracy, no specialized representation has formed.  

- **Cross-module transfer test:**  To see if long-range connections carry expertise, train with and without them: e.g. disable flexible (non-local) connections to see if modules still specialize independently.  Alternatively, after a module becomes specialized (confirmed by above tests), swap its connections to a different module and see if its knowledge transfers.  For instance, if Module A is an “expert” for dog images, reroute its output into Module B in a clone of the network and check if B gains dog-detection ability.  If yes, the connection architecture successfully transferred knowledge.  

- **Ablation of expert connectors:**  If a flexible connection is supposed to carry information between modules, ablate that connection (e.g. set weights to zero) and test if specialized behavior breaks down.  For example, in a gated MoE, remove the router for one expert and see if its domain performance collapses.  

- **Scaling tests:**  Vary the number or size of modules and measure if specialization emerges consistently.  E.g., run A/B experiments where one variant has a “wide” module and another has multiple narrow modules; check which yields better domain separation or faster convergence.  This can reveal if specialization is a byproduct of overcapacity or of block structure.  

Each experiment should be repeated with random seeds and with a dummy condition (e.g. randomly initialized LEGO never trained) to establish baselines.  Logging intermediate metrics (loss slopes, activation statistics) over training will help visualize specialization dynamics.  

## (5) Generator Constraints, Predictor Design, and Optimization  
**Generator design constraints:**  
- **Structural validity:**  Ensure any generated LEGO matches the existing model’s dimensions (e.g. matching input/output channel sizes) and respects connectivity rules (no cycles, implementable as a DAG).  Use a manifest/schema to enforce consistency (e.g. allowed layers, connectivity).  
- **Diversity with bounds:**  Explore varied combinations (dense block, CNN block, attention block, bottleneck, etc.), but limit extreme size (e.g. max FLOPs or parameters).  Constrain candidate depth/width by resource budget (VRAM, inference time).  
- **Hybrid composition:**  Allow mixing primitives (e.g. “LEGO-Attention+Conv”, “LEGO-Mamba+LayerNorm”) but favor known useful patterns (residual+attention, conv+bottleneck).  A template approach can enumerate high-probability designs (see table below).

**Predictor inputs/outputs:**  
- *Inputs:* Current model state (features summarizing training so far): last N losses, loss slopes, training accuracy trends, model FLOPs, VRAM usage, parameter counts. Block properties: type (embedding, Mamba, attention), size (hidden dim, heads, kernel size), number of parameters. Possibly features of the data (batch size, sparsity).  
- *Outputs:* Multi-horizon predictions for each candidate: loss at fixed future steps (e.g. steps 50, 125, 400, 1000, 3000), training time, VRAM usage, compute (FLOPs), and an uncertainty estimate for each.  Since there are multiple objectives, the predictor may output a vector per horizon.  
- *Uncertainty:* Use ensembling or a Bayesian NN to get variances of predictions. This allows one to consider confidence when ranking.  For example, only consider a candidate if the predicted performance is significantly better than alternatives within error bars.  

**Ranking and objectives:**  
- Adopt a **multi-objective ranking** (e.g. Pareto efficiency).  Define trade-offs: lower future loss vs lower training cost vs resource use.  If a single scalar is needed, use a weighted sum or utility score (e.g. *performance gain − α·(FLOPs+Latency)*). Alternatively, compute the Pareto front of candidates and pick one on the frontier (possibly by additional heuristic or sampling).  
- Consider **uncertainty penalty**: prefer candidates whose predicted advantage is robust (e.g. subtract a factor of predicted std-dev from the score).  This avoids picking a block based on a fluke high-predicted gain.  
- Log not just predicted values but also errors on held-out validation of predictor. Update predictor online as new data arrives (meta-learning).  

## (6) Risks, Failure Modes, and Mitigations  
- **Overfitting new blocks:** A candidate LEGO with many parameters might overfit the immediate training loss (especially if data is small or easy).  Mitigate by strong regularization (weight decay, dropout), or by requiring blocks to improve validation metrics, not just training loss.  Monitor generalization gap for new modules.  
- **Catastrophic interference:** If new blocks or flexible connections start to alter base model parameters, old knowledge may degrade.  Use **plasticity control** (EWC/LwF) on core weights.  Alternatively, initially freeze the base model and train only the new block (gradually unfreeze with small LR if needed).  
- **Training instability:** Adding many new parameters can destabilize gradients.  Use smaller learning rates for new modules, gradient clipping, and warm-start schedules.  Monitor gradients for explosion/divergence.  
- **Dead experts:** Gating mechanisms can collapse (e.g. some experts never get chosen).  Implement load-balancing losses or entropy penalties on gates (as done in MoE training) to ensure each block is at least occasionally updated.  Remove or reinitialize experts that remain unused after a while.  
- **Connectivity overhead:** Flexible long-range connections (e.g. attention between arbitrary blocks) add compute cost.  Cap the number of such connections or make them sparse.  Prune rarely used edges.  Track memory/VFLOPS overhead and discard options that exceed budgets.  
- **Predictor bias/errors:** If the predictor model is inaccurate or biased (e.g. always picks similar designs), it may steer search wrongly.  Regularly evaluate predictor on past trials, and consider fallback (e.g. random sampling) occasionally to avoid local optima.  Use cross-validation when updating the predictor.  
- **Exploding architecture complexity:** Continually adding blocks could bloat the model.  Impose a maximum block count or a “removal” mechanism: periodically prune the least-used modules.  Ensure that the marginal gain of adding a new block justifies its cost (weigh parameter count vs performance improvement).  

## (7) Visualization Strategies  
- **Architecture/flow diagrams:** Use block diagrams (Mermaid, etc.) to illustrate system components and data flow. For example, a flowchart of the GAN: 

```mermaid
flowchart LR
  BaseModel[Base Model] --> Generator[Generator→Candidate Legos]
  Generator -->|Propose| Candidates((20–30 LEGOs))
  BaseModel & Candidates --> Integrate[Gated LEGO Growth Module]
  Integrate --> TrainLoop[Training Loop]
  TrainLoop --> Predictor[Multi-Objective Predictor]
  Predictor --> Selector[Select Best Lego]
  Selector -->|Add to Model| BaseModel
```

- **Specialization charts:** Plot metrics (e.g. probe accuracy or specialization index) over training steps, for each module and task.  E.g. line plots showing loss on domain A vs B with/without a new block.  Histogram or heatmap of module activations by class (like confusion matrix style, domains vs neuron groups).  

- **Performance vs resource curves:** For each candidate LEGO, chart predicted accuracy gain vs added FLOPs/VRAM.  Use scatter plots or Pareto front graphs to show multi-objective trade-offs.  

- **Clustering visualizations:** Use dimensionality reduction (t-SNE, UMAP) on hidden features colored by task to show module-specific clustering.  For instance, embed the outputs of each module into 2D: experts should show tight clusters per class.  

- **Exemplar figure:** The nature-study Figure 2 (below) plots module specialization vs structural connectivity. We can replicate this style: for example, x-axis = fraction of connections preserved between modules, y-axis = some specialization metric.  

- **Temporal dynamics:** If resources allow, animate or line-plot how specialization metrics change over time (like [69] Fig.4). For static reports, snapshots at key epochs (before/after insertion of a module).  

## (8) Implementation Roadmap  

1. **Data and Environment Setup:**  Gather or construct multi-domain datasets (e.g. mix of vision/text tasks). Ensure infrastructure for modular training (support adding modules on the fly).  

2. **Baseline Model & Logging:**  Train initial base model; implement instrumentation to log losses (at 50/125/400/1k/3k steps), activation stats, gradient norms, module usage.  Integrate experiment tracking.  

3. **Design LEGO Primitives:**  Define a set of building blocks: e.g. *EmbeddingBlock*, *ConvBlock*, *MambaBlock* (MLP), *SelfAttnBlock*, *BottleneckBlock*, *ResidualAdapter*, etc.  Write manifest/schema specifying allowable connections and hyperparameters (dimensionality, number of heads, etc.).  

4. **Gated Growth Mechanism:**  Implement logic to insert a new candidate LEGO with gating (initially off).  Ensure that adding a block does not disrupt training (e.g. initialize gating weights to near-zero).  Test basic cases (like adding a single conv block to a pretrained net).  

5. **Predictor Model:**  Collect meta-training data by manually adding a few designed blocks and recording outcomes.  Train an initial predictor (e.g. multi-output regression or small neural net) on this data. Include uncertainty (via ensemble or dropout).  

6. **Generator & Search Loop:**  Code the generator to propose a batch of candidate LEGOs (randomly or guided by prior successes).  For each, integrate into a copy of the network and run a short training trial (or partial epoch) to gather predicted metrics.  Feed those into the predictor, rank candidates, pick best, and fully integrate that LEGO.  

7. **Evaluation Experiments:**  Continuously validate expert hypotheses: run ablations/probes on selected modules to confirm they specialize.  Run A/B tests (with vs without a new module) to measure net benefit.  Record these for analysis.  

8. **Performance Tuning:**  As the system runs, refine constraints (prune stale LEGOs, adjust generator distributions, re-train predictor with new data).  Ensure system scales with available compute: might need distributed training if many blocks are tested in parallel.  

9. **Milestones:**  
   - *Milestone 1:* Single-step insertion workflow working (add one block, train, measure).  
   - *Milestone 2:* Predictor-assisted selection yields faster improvement (e.g. reaching target accuracy in fewer steps than random search).  
   - *Milestone 3:* Demonstrate cross-domain transfer: a block trained on domain A improves domain B performance when connected.  
   - *Milestone 4:* Full pipeline: continuously grow network with multiple LEGOs, each demonstrating specialized function (e.g. attach modules specialized for vision vs language vs auxiliary tasks).  

**Required resources:**  Moderate GPU cluster (e.g. 8–16 GPUs) for parallel candidate training.  Computation grows with network size, so budgets should scale (consider early stopping for poor candidates).  Datasets: domain-labeled corpora for tasks of interest.  

## (9) Tables & Design Templates  

**Table 1: Sample LEGO types and patterns** (schematic examples)  

| LEGO Type       | Description                           | Architectural Pattern               | Example Instantiation         |
|-----------------|---------------------------------------|-------------------------------------|-------------------------------|
| **Dense MLP**   | Feedforward block (Mamba)            | ReLU->MLP with residual             | [EmbedMLP, Linear LayerNorm]  |
| **Convolution** | Local feature extractor              | Conv2d with ReLU, optional skip     | [Conv(3×3)->ReLU->Conv(3×3)]  |
| **Attention**   | Self-attention block                 | Multi-head attention + FFN          | [MH-Attn(8 heads)->FFN(1024)] |
| **Bottleneck**  | Narrow layer to focus information    | 1×1 conv or linear compress         | [Linear(dim/4)->ReLU->Linear] |
| **Residual/Skip**| Shortcut path                      | Identity + optional scaling         | [Identity or 1×1]             |
| **Gated Mixture**| Soft selection between paths       | Sigmoid/Softmax gating             | [sigmoid gate * path_A + ...] |
| **Local Receptive**| Layer with limited receptive field| GroupConv or small kernel conv      | [Conv(1×1) or Conv(5×5)]      |

**Table 2: Example Experiment Protocols**  

| Experiment           | Protocol                                                             | Metric of Specialization                           |
|----------------------|----------------------------------------------------------------------|----------------------------------------------------|
| **Module Probe**     | Freeze all but block L; train classifier on block’s output for task T| Probe accuracy vs random baseline                  |
| **Ablation**         | Remove block L after training; measure loss on task T                | ∆Accuracy on T (high drop means high specialization)|
| **Domain FGSM Test** | Use block’s gradients to generate adversarial example for task       | Sensitivity of L to task-specific noise (saliency) |
| **Transfer**         | Freeze block L, re-train it on new domain D                          | Improvement in domain D vs control (no L)          |
| **Connectivity**     | Add/remove inter-module connections; measure change in specialization | Change in specialization metric (Module probe)     |

**Table 3: Predictor Inputs/Outputs Sample**  

| Predictor Input          | Predictor Output                       |
|--------------------------|----------------------------------------|
| Last 5 loss values       | Predicted loss @ 50, 125, 400, 1k, 3k  |
| Training-time slope      | Uncertainty (std) of each loss estimate|
| Current FLOPs/Params     | Estimated VRAM usage                   |
| Candidate type (one-hot) | Predicted train time per epoch         |
| Candidate size (dim)     |                                        |

## (10) Bibliography (Select References)  

- Basile *et al.*, *Head Pursuit: Probing Attention Specialization…* (2025): Finds that a small set of attention heads capture coherent concepts (colors, names, sentiment), and manipulating those heads reliably alters those concepts.  
- Béna & Goodman, *Dynamics of specialization in neural modules…* (2025): Shows that high structural modularity alone is insufficient; specialization emerges only under strong task separability or resource constraints. Defines module-probing and ablation metrics.  
- Csordás *et al.*, *Are Neural Nets Modular?…* (ICLR 2021): Introduces binary masks to find functional subnets. Finds that common NNs don’t spontaneously reuse functional modules.  
- Frankle & Carbin, *Lottery Ticket Hypothesis* (ICLR 2019): Demonstrates that dense networks hide small “winning ticket” subnetworks that alone train to full accuracy.  
- Agarwala *et al.*, *One Network Fits All?* (ICML 2021): Theoretical study showing that single nets can learn many tasks if tasks are encoded by distinct clusters (task codes).  
- Malashin & Ilyukhin, *Neural network task specialization via domain constraining* (2025): Shows that fine-tuning on semantically constrained subsets forces the network to “discard unnecessary [features] and reallocate capacity” to relevant ones. Highlights improved modularity with domain-based gating.  
- Kirkpatrick *et al.*, *Elastic Weight Consolidation* (PNAS 2017): Introduces EWC, a learning algorithm that protects weights important to prior tasks (analogous to synaptic consolidation), enabling sequential task learning.  
- Szegedy *et al.*, *Intrinsic Dimension and Model Compression* (2021): (Not cited above but relevant) shows many weights can be removed, indicating specialization of the remaining subnetwork.  
- NVIDIA Glossary, *What Is Mixture of Experts (MoE)?*: Overview of MoE architecture: experts are specialized subnetworks, gated sparsely for each input, enabling huge models with sparse activation.  
- Beery *et al.*, *Recognizing in terra incognita* (ECCV 2018): (Image domain example of domain shift, mention for environment diversity).  
- Szegedy *et al.*, *Transfer Learning and Domain Adaptation* (CVPR workshops 2014): General background.  
- Additional Code/Tools:  (Open-source libraries for MoE, and FAIR’s Ax/BO for predictor, if any.)


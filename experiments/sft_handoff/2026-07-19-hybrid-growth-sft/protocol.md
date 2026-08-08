# Hybrid Growth to SFT Handoff Protocol

## Product Contract

The first instruction-tuned model is not admitted from a plain base checkpoint.
Its required lifecycle is:

1. pretrain a fresh hybrid base model;
2. commit two or three Lego growth rounds while pretraining continues;
3. stop changing model geometry;
4. rebuild the exact grown topology from `ArchitectureRecord`;
5. unfreeze the complete network and run response-only SFT.

The successful growth-commit count, not the controller attempt count, is the
admission signal. SFT refuses checkpoints outside the two-to-three commit range
or checkpoints whose architecture record does not contain exactly one Lego
block for each committed growth round.

## Data Contract

The source is JSONL with one conversation per row:

```json
{"id":"stable-id","split":"train","messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```

`split` must be `train` or `validation`. Explicit splits are preferred. When it
is omitted, a stable content-independent ID hash assigns five percent to
validation. A stable ID is mandatory when the split is derived. Exact duplicate
encoded examples are rejected even when IDs or ignored metadata differ,
preventing cross-split leakage.

Encoding follows `data/tokenizer_assets/chat_template.jinja` using the
`<|system|>`, `<|user|>`, `<|assistant|>`, and `<|end|>` tokens. Only assistant
content, the assistant end token, and the terminal EOS contribute to loss.
Prompt and padding tokens use target `-100`. Overlength conversations are
rejected instead of silently training on a partial answer.

## Durability and Resume

The source JSONL is read once as bytes; parsing, SHA-256, and byte length all bind
to that exact snapshot even if another process appends later. The prepared arrays
and manifest are immutable and SHA-256 bound. The binding
covers the tokenizer model, normalization/configuration files, special-token
map, chat template, preparation version, and exactly four encoded arrays. Artifact
promotion uses file and directory fsync before the atomic rename. Training
recomputes the repository tokenizer-asset fingerprint and rejects a mismatch.
Training checkpoints bind the grown source checkpoint, SFT data manifest, and
complete run contract including the frozen SFT specification. The manifest
fingerprint also binds source content identity and byte length, split counts, row and
supervised-token counts, and truncation count. Checkpoints
also persist training and validation sampler positions plus RNG state, so a
restart cannot silently switch model, data, or example order.
Input checkpoint hashes are computed from the same bytes that are deserialized.
The validated data-manifest hash is captured from that exact manifest snapshot,
and both loaded corpora must match it before the first training step. The run
contract also freezes the execution device and its `fp32` or `bf16` autocast mode.
Resume fails closed unless the checkpoint schema, pinned batch plan, CPU/CUDA and
loop RNG state, both sampler states, validation history, and consumed-token count
are all present and valid. A faulted or discarded slice is rejected before the
checkpoint store is called, so it cannot briefly publish a resumable bad state.
The stored token count and train-sampler epoch/cursor must exactly equal the
checkpoint step multiplied by the pinned micro-batch and accumulation plan;
validation history must be finite, positive, ordered, and no newer than the
checkpoint.

The growth handoff uses the project's opaque pickle run state. A non-executing
preflight never deserializes it. Execution is permitted only for a trusted local
run-state file and requires the explicit `--trust-run-state-pickle` flag.

Validation reads the complete held-out split in a fixed order and reports a
supervised-token-weighted loss before and after each bounded training invocation.
It uses an independently capped validation batch to avoid allocating
training-sized vocabulary logits. Any non-finite validation result aborts before
a closing checkpoint can be published. The geometry remains fixed during SFT, but
every base and Lego parameter is trainable.

## Operator Sequence

Data preparation is safe to run without a GPU:

```bash
PYTHONPATH=experiments/sft_handoff/2026-07-19-hybrid-growth-sft/code \
~/.venvs/evolutionai-mamba/bin/python \
experiments/sft_handoff/2026-07-19-hybrid-growth-sft/code/prepare_sft_data.py \
  --source <messages.jsonl> \
  --output-dir <immutable-artifact-dir> \
  --seq-len <model-seq-len>
```

The training launcher is a preflight unless `--execute` is present:

```bash
PYTHONPATH=experiments/sft_handoff/2026-07-19-hybrid-growth-sft/code \
~/.venvs/evolutionai-mamba/bin/python \
experiments/sft_handoff/2026-07-19-hybrid-growth-sft/code/train_sft.py \
  --input-checkpoint <grown-run-state.pkl> \
  --data-dir <immutable-artifact-dir> \
  --run-dir <new-sft-run-dir> \
  --device cuda
```

Do not add `--execute` until the grown checkpoint, instruction corpus, training
budget, and GPU scheduling have separate operator approval.

For an approved trusted local run-state file, execution additionally requires
`--trust-run-state-pickle`. A restart first prefers the completed `ckpt.pt`; if
it does not exist, it resumes the newest periodic checkpoint and reuses the
checkpoint's exact batch plan rather than running VRAM autofit again.
Execution holds a non-blocking run-specific sibling lock, so two SFT writers
cannot interleave telemetry or checkpoints without mutating the run directory
before its manifest exists. Before that lock is acquired, the launcher rejects
overlap with the immutable data or input checkpoint and rejects any nonempty
directory without the exact matching SFT run manifest. It repeats that validation
after acquiring the lock and writes the manifest while still holding it, closing
the validation-to-lock adoption race.

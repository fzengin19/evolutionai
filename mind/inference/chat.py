"""Chat interface: list of role-tagged messages in, generated text out.

Uses the tokenizer's Jinja chat template (tokenizer/v2/chat_template.jinja)
to render system/user/assistant messages, then calls generate() for the
actual autoregressive decoding.
"""
from __future__ import annotations

import torch
from torch import nn

from mind.data.tokenizer import apply_chat, encode, decode
from mind.inference.generate import generate


def chat(
    model: nn.Module,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    add_generation_prompt: bool = True,
    eos_token_id: int | None = None,
) -> str:
    """Generate an assistant response from a list of role-tagged messages.

    Args:
        model: MindModel instance.
        messages: List of {"role": "system"|"user"|"assistant", "content": str}.
            System message is optional; if present it must be the first item.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature. 0.7 is a balanced default for
            natural-sounding responses.
        top_p: Nucleus sampling threshold. 0.9 balances diversity and quality.
        top_k: Top-k filtering value. 50 removes noisy tail tokens.
        add_generation_prompt: If True (default), the assistant role prefix
            is appended to the prompt so the model generates from the
            correct persona context.
        eos_token_id: Override EOS token for stopping. Defaults to tokenizer EOS.

    Returns:
        The generated assistant response as a raw string (post-processed,
        no special token noise).
    """
    if not messages:
        raise ValueError("messages list cannot be empty")

    # Step 1: Render the message list to a prompt string via the tokenizer's
    # Jinja chat template. Handles system prefix, role delimiters, and
    # generation prompt injection.
    prompt = apply_chat(messages, add_generation_prompt=add_generation_prompt)

    # Step 2: Encode prompt to token IDs.
    # We use the module-level encode() which prepends BOS when add_bos=True.
    input_ids = torch.tensor(
        [encode(prompt, add_bos=True)],
        device=next(model.parameters()).device,
    )

    # Step 3: Run autoregressive generation.
    output_ids = generate(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_token_id=eos_token_id,
    )

    # Step 4: Decode the full output (prompt + generated tokens).
    full_text = decode(output_ids[0].tolist(), skip_special_tokens=False)

    # Step 5: Strip the prompt prefix to isolate only the assistant's reply.
    # The prompt ends with "<|assistant|>\n" when add_generation_prompt=True.
    assistant_marker = "<|assistant|>\n"
    if assistant_marker in full_text:
        response = full_text.split(assistant_marker, 1)[1]
    elif full_text.startswith(prompt):
        # Fallback: prompt not found via marker (edge case with special tokens)
        response = full_text[len(prompt):]
    else:
        response = full_text

    # Step 6: Strip end-of-sequence markers and trailing whitespace.
    response = response.rstrip("<|end|>\n").rstrip("<|end|>").strip()

    return response

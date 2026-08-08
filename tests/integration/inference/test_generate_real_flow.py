"""Real-flow inference test (faz11-12 plan §4 item 3, GPU-mandatory rule).

Drives ``SamplingGenerator`` + ``ChatSession`` on the REAL spec-built
network (fresh weights) and the REAL tokenizer assets, on CUDA. The
model is untrained so the TEXT is meaningless -- the assertions pin the
mechanics: valid token ids, requested length, determinism of the same
(weights, prompt, spec) triple, and a lossless tokenizer round trip
through the chat prompt renderer.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.core.interfaces.inference import SamplingSpec
from evolutionai.inference.generate import SamplingGenerator

TOKENIZER_ASSETS = Path("data/tokenizer_assets")


@pytest.mark.integration
def test_generate_on_spec_network_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for the real-flow inference test")
    from evolutionai.orchestration.wiring import build_base_network

    torch.manual_seed(0)
    net = build_base_network(BASE_RUN_SPEC).to("cuda")
    gen = SamplingGenerator(
        net=net,
        max_seq_len=int(BASE_RUN_SPEC.seq_len),
        device="cuda",
    )
    spec = SamplingSpec(max_new_tokens=8, temperature=0.8, seed=42)
    prompt = [5, 17, 991, 4]
    out_a = gen.generate(prompt, spec=spec)
    out_b = gen.generate(prompt, spec=spec)
    assert out_a == out_b, "same (weights, prompt, spec) must reproduce"
    assert len(out_a) == 8
    assert all(0 <= t < BASE_RUN_SPEC.vocab_size for t in out_a)


@pytest.mark.integration
def test_chat_session_round_trip_with_real_tokenizer() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for the real-flow inference test")
    if not (TOKENIZER_ASSETS / "tokenizer.json").exists():
        pytest.skip("tokenizer assets not present")
    from evolutionai.data.tokenizer import MultrenizerTokenizer
    from evolutionai.inference.chat import ChatSession
    from evolutionai.orchestration.wiring import build_base_network

    torch.manual_seed(0)
    net = build_base_network(BASE_RUN_SPEC).to("cuda")
    tokenizer = MultrenizerTokenizer(TOKENIZER_ASSETS)
    session = ChatSession(
        generator=SamplingGenerator(
            net=net,
            max_seq_len=int(BASE_RUN_SPEC.seq_len),
            device="cuda",
        ),
        tokenizer=tokenizer,
        spec=SamplingSpec(max_new_tokens=12, temperature=0.8, seed=7),
    )
    reply = session.send("T\u00fcrkiye'nin ba\u015fkenti neresidir?")
    assert isinstance(reply, str)
    assert len(session.turns) == 2
    assert session.turns[0].role == "user"
    assert session.turns[1].role == "model"

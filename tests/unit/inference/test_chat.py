"""Unit tests for ``ChatSession`` (faz11-12 plan §4 item 3)."""

from __future__ import annotations

import pytest

from evolutionai.core.interfaces.inference import SamplingSpec
from evolutionai.inference.chat import MODEL_TAG, USER_TAG, ChatSession


class _FakeTokenizer:
    """Char-code tokenizer: lossless, dependency-free."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids) -> str:
        return "".join(chr(int(i)) for i in ids)


class _ScriptedGenerator:
    """Returns pre-scripted replies (as char ids); records prompts."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt_ids, *, spec=None) -> list[int]:
        self.prompts.append("".join(chr(int(i)) for i in prompt_ids))
        return [ord(c) for c in self._replies.pop(0)]


def _session(replies: list[str]) -> tuple[ChatSession, _ScriptedGenerator]:
    gen = _ScriptedGenerator(replies)
    session = ChatSession(
        generator=gen,
        tokenizer=_FakeTokenizer(),
        spec=SamplingSpec(max_new_tokens=8),
    )
    return session, gen


@pytest.mark.unit
def test_send_appends_history_and_returns_reply() -> None:
    session, gen = _session([" Ankara."])
    reply = session.send("Ba\u015fkent neresi?")
    assert reply == "Ankara."
    roles = [t.role for t in session.turns]
    assert roles == ["user", "model"]
    # The rendered prompt ends with an open model tag.
    assert gen.prompts[0].endswith(MODEL_TAG)
    assert gen.prompts[0].startswith(f"{USER_TAG} Ba\u015fkent neresi?")


@pytest.mark.unit
def test_reply_is_cut_at_next_user_turn() -> None:
    session, _ = _session(
        [f" Ankara. {USER_TAG} model kendi kendine soru yazd\u0131"],
    )
    assert session.send("Ba\u015fkent neresi?") == "Ankara."


@pytest.mark.unit
def test_multi_turn_prompt_carries_history() -> None:
    session, gen = _session([" Ankara.", " Evet."])
    session.send("Ba\u015fkent neresi?")
    session.send("Emin misin?")
    prompt = gen.prompts[1]
    assert f"{USER_TAG} Ba\u015fkent neresi?" in prompt
    assert f"{MODEL_TAG} Ankara." in prompt
    assert f"{USER_TAG} Emin misin?" in prompt
    assert prompt.endswith(MODEL_TAG)


@pytest.mark.unit
def test_reset_clears_history() -> None:
    session, _ = _session([" Ankara."])
    session.send("Ba\u015fkent neresi?")
    session.reset()
    assert session.turns == ()


@pytest.mark.unit
def test_empty_message_rejected() -> None:
    session, _ = _session([])
    with pytest.raises(ValueError):
        session.send("   ")

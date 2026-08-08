"""Multi-turn chat wrapper over a ``TextGenerator``.

The base model is a RAW language model (no instruction tuning), so the
"chat" here is deliberately thin: the session keeps the turn history,
renders it as a plain-text transcript with fixed role tags, asks the
generator to continue it, and cuts the continuation at the point where
the model starts writing the next user turn. DI per plan §3.8: the
generator and tokenizer are injected; the session owns only history +
rendering.
"""

from __future__ import annotations

from dataclasses import dataclass

from evolutionai.core.interfaces.inference import SamplingSpec, TextGenerator
from evolutionai.core.interfaces.tokenizer import Tokenizer

# Fixed transcript tags. Turkish words are DATA here (the model speaks
# Turkish); identifiers/comments stay English per plan §3.9-B.
USER_TAG = "Soru:"
MODEL_TAG = "Cevap:"


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" | "model"
    text: str


class ChatSession:
    """Transcript-managing chat over an injected generator."""

    def __init__(
        self,
        *,
        generator: TextGenerator,
        tokenizer: Tokenizer,
        spec: SamplingSpec | None = None,
    ) -> None:
        self._generator = generator
        self._tokenizer = tokenizer
        self._spec = spec if spec is not None else SamplingSpec()
        self._turns: list[ChatTurn] = []

    @property
    def turns(self) -> tuple[ChatTurn, ...]:
        return tuple(self._turns)

    def reset(self) -> None:
        self._turns.clear()

    def render_prompt(self) -> str:
        """The transcript the model continues, ending with an open
        model tag."""
        lines = [
            f"{USER_TAG if t.role == 'user' else MODEL_TAG} {t.text}"
            for t in self._turns
        ]
        lines.append(MODEL_TAG)
        return "\n".join(lines)

    def send(self, text: str) -> str:
        """Append a user turn, generate the model turn, return it."""
        if not text.strip():
            raise ValueError("ChatSession.send: empty user message")
        self._turns.append(ChatTurn(role="user", text=text.strip()))
        prompt_ids = self._tokenizer.encode(self.render_prompt())
        out_ids = self._generator.generate(prompt_ids, spec=self._spec)
        reply = self._tokenizer.decode(out_ids)
        # A raw LM happily writes the NEXT user turn too -- cut there.
        cut = reply.find(USER_TAG)
        if cut != -1:
            reply = reply[:cut]
        reply = reply.strip()
        self._turns.append(ChatTurn(role="model", text=reply))
        return reply

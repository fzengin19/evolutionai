"""MindAI inference package.

generate.py: autoregressive sampling loop — greedy / temperature / top-k / top-p.
chat.py:    chat template wrapper — system / user / assistant roles.

High-level API: ``from mind.inference import generate, chat``
"""
from mind.inference.generate import generate
from mind.inference.chat import chat

__all__ = ["generate", "chat"]

"""
Thin wrapper around the Anthropic API.

Centralizing the client here keeps model name / token limits in one place
and makes it trivial to swap models (e.g. for the eval harness's judge call).
"""
import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

_client: Anthropic | None = None

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-4-5")


def client() -> Anthropic:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = Anthropic(api_key=api_key)
    return _client


def complete(system: str, user: str, max_tokens: int = 500) -> str:
    """Single-turn text completion."""
    resp = client().messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in resp.content if block.type == "text").strip()

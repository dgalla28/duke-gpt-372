"""OpenAI chat client."""

import os
from dataclasses import dataclass
from typing import Iterable

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")


@dataclass
class Message:
    role: str  # "user", "assistant", or "system"
    content: str


class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, system: str | None = None):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY must be set. See SETUP.md.")
        base = os.environ.get("OPENAI_BASE_URL")  # optional, for proxy users
        self.client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
        self.model = model
        self.system = system

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": prompt})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""

    def chat(self, history: Iterable[Message], temperature: float = 0.2, max_tokens: int = 1024) -> str:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.extend({"role": m.role, "content": m.content} for m in history)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


def quick_test():
    llm = LLM()
    out = llm.complete("Reply with exactly: DukeGPT is online.")
    print(f"model: {llm.model}")
    print(f"response: {out!r}")


if __name__ == "__main__":
    quick_test()

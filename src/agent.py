"""Duke assistant agent: tool-calling router with guardrails and history mgmt."""

import json
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from src.eval.prompts import PROMPT_FEWSHOT
from src.guardrails import classify_unsafe, REFUSE_RESPONSE
from src.llm import LLM, DEFAULT_MODEL
from src.retrieve import Retriever, Hit


load_dotenv()


# Few-shot variant won the prompt eval in docs/prompt_eval.md (4.67 vs 4.62 base, 4.58 CoT)
SYSTEM_PROMPT = PROMPT_FEWSHOT


KB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": (
            "Search Duke's knowledge base for information on a topic. "
            "Use this for any question about Duke policies, services, or resources."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A focused natural-language query (5-15 words).",
                }
            },
            "required": ["query"],
        },
    },
}


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str
    sources: list[dict] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


def format_context(hits: list[Hit]) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] {h.source_title} ({h.source_url})\n{h.text}\n")
    return "\n".join(lines)


class DukeAgent:
    def __init__(
        self,
        retriever: Retriever | None = None,
        model: str = DEFAULT_MODEL,
        max_history: int = 6,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.retriever = retriever or Retriever()
        self.llm = LLM(model=model, system=system_prompt)
        self.max_history = max_history
        self.history: list[Turn] = []

    def _history_as_msgs(self) -> list[dict]:
        recent = self.history[-self.max_history * 2:]
        return [{"role": t.role, "content": t.content} for t in recent]

    def respond(self, user_msg: str) -> Turn:
        trace: dict = {"steps": []}
        t0 = time.time()

        blocked, reason = classify_unsafe(user_msg)
        trace["steps"].append({"step": "input_guardrail", "blocked": blocked, "reason": reason})
        if blocked:
            turn = Turn(role="assistant", content=REFUSE_RESPONSE, trace=trace)
            self.history.append(Turn(role="user", content=user_msg))
            self.history.append(turn)
            return turn

        msgs = [{"role": "system", "content": self.llm.system}]
        msgs.extend(self._history_as_msgs())
        msgs.append({"role": "user", "content": user_msg})

        first = self.llm.client.chat.completions.create(
            model=self.llm.model,
            messages=msgs,
            tools=[KB_SEARCH_TOOL],
            tool_choice="auto",
            temperature=0.2,
            max_tokens=600,
        )
        choice = first.choices[0].message
        trace["steps"].append({
            "step": "router",
            "tool_calls": [
                {"name": tc.function.name, "args": tc.function.arguments}
                for tc in (choice.tool_calls or [])
            ],
        })

        sources: list[dict] = []
        if choice.tool_calls:
            tc = choice.tool_calls[0]
            args = json.loads(tc.function.arguments or "{}")
            query = args.get("query", user_msg)
            hits = self.retriever.search(query, k=5)
            ctx = format_context(hits)
            trace["steps"].append({
                "step": "kb_search",
                "query": query,
                "n_hits": len(hits),
            })
            sources = [
                {"n": i + 1, "title": h.source_title, "url": h.source_url, "score": h.score}
                for i, h in enumerate(hits)
            ]

            second_msgs = msgs + [
                {
                    "role": "assistant",
                    "content": choice.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": ctx,
                },
            ]
            second = self.llm.client.chat.completions.create(
                model=self.llm.model,
                messages=second_msgs,
                temperature=0.2,
                max_tokens=700,
            )
            answer = second.choices[0].message.content or ""
        else:
            answer = choice.content or ""

        out_blocked, out_reason = classify_unsafe(answer)
        trace["steps"].append({"step": "output_guardrail", "blocked": out_blocked, "reason": out_reason})
        if out_blocked:
            answer = REFUSE_RESPONSE

        trace["latency_sec"] = round(time.time() - t0, 2)

        turn = Turn(role="assistant", content=answer, sources=sources, trace=trace)
        self.history.append(Turn(role="user", content=user_msg))
        self.history.append(turn)
        return turn

    def reset(self):
        self.history = []


def main():
    import sys
    a = DukeAgent()
    for q in sys.argv[1:] or [
        "What are the main graduation requirements for Trinity undergrads?",
        "Thanks. And how do I get a Duke Card replaced if I lose it?",
    ]:
        print(f"\n>>> {q}")
        r = a.respond(q)
        print(r.content)
        if r.sources:
            print("\nsources:")
            for s in r.sources:
                print(f"  [{s['n']}] {s['title']}: {s['url']}")
        print(f"\n(latency: {r.trace['latency_sec']}s)")


if __name__ == "__main__":
    main()

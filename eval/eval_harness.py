"""
Eval harness for the multi-agent platform.

Runs a fixed test set through the graph and measures two things:
  1. Routing accuracy   - did the router pick the expected specialist?
  2. Answer quality      - LLM-as-judge score (1-5) for helpfulness/correctness
     of the final synthesized reply, given the specialist's tool trace.

Logs every case to eval/eval_log.jsonl and prints a summary. This is the
artifact that makes "built an eval harness for a multi-agent system" a
true, demonstrable line on a resume rather than an aspirational one.

Run with:
    python -m eval.eval_harness
(requires ANTHROPIC_API_KEY set, same as the app)
"""
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.graph import run_turn
from agent.llm import complete

LOG_PATH = Path(__file__).parent / "eval_log.jsonl"

TEST_CASES = [
    {"input": "Add a task to review the Q3 report, high priority", "expected_route": "task"},
    {"input": "What tasks do I still have open?", "expected_route": "task"},
    {"input": "Save a note titled 'RAG tips' about using hybrid search and rerankers", "expected_route": "notes"},
    {"input": "Search my notes for anything about hybrid search", "expected_route": "notes"},
    {"input": "What's the weather like in Corpus Christi today?", "expected_route": "weather"},
    {"input": "Will I need an umbrella in New York?", "expected_route": "weather"},
    {"input": "Who is Marie Curie?", "expected_route": "search"},
    {"input": "What is the Eiffel Tower?", "expected_route": "search"},
    {"input": "What's the capital of France?", "expected_route": "general"},
    {"input": "Can you explain what RAG means in plain English?", "expected_route": "general"},
]

JUDGE_SYSTEM = (
    "You are an evaluation judge for an AI assistant's response. Score the "
    "response's helpfulness and correctness on a 1-5 integer scale given the "
    "user's question and the raw specialist output it was based on. "
    "Respond with ONLY the digit, nothing else."
)


def judge_quality(user_input: str, specialist_raw: str, final_reply: str) -> int:
    prompt = (
        f"User question: {user_input}\n\n"
        f"Specialist raw output: {specialist_raw}\n\n"
        f"Final reply given to user: {final_reply}\n\n"
        "Score 1-5:"
    )
    raw = complete(JUDGE_SYSTEM, prompt, max_tokens=5)
    digits = "".join(c for c in raw if c.isdigit())
    return int(digits[0]) if digits else 0


async def run_eval():
    results = []
    for case in TEST_CASES:
        t0 = time.time()
        state = await run_turn(case["input"])
        latency = time.time() - t0

        route = state.get("route", "general")
        final = state.get("final", "")
        specialist_raw = state.get("specialist_text", "")
        route_correct = route == case["expected_route"]
        quality = judge_quality(case["input"], specialist_raw, final)

        record = {
            "input": case["input"],
            "expected_route": case["expected_route"],
            "actual_route": route,
            "route_correct": route_correct,
            "quality_score": quality,
            "final_reply": final,
            "tool_calls": [t for t in state.get("trace", []) if "tool" in t],
            "latency_sec": round(latency, 2),
        }
        results.append(record)
        status = "✓" if route_correct else "✗"
        print(f"{status} [{route:8s}] q={quality}  {latency:5.1f}s  {case['input'][:60]}")

    with open(LOG_PATH, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = len(results)
    routing_acc = sum(r["route_correct"] for r in results) / n
    avg_quality = sum(r["quality_score"] for r in results) / n
    avg_latency = sum(r["latency_sec"] for r in results) / n

    print("\n--- Summary ---")
    print(f"Routing accuracy : {routing_acc:.0%}")
    print(f"Avg quality (1-5): {avg_quality:.2f}")
    print(f"Avg latency      : {avg_latency:.2f}s")
    print(f"Full log written to {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(run_eval())

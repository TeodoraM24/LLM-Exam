"""
Optional extension: a small tool-using agent on top of the RAG core.

Agent = an LLM in a loop that can choose actions (tools), observe the results,
and decide when to stop.  Components, all visible below:

  * Tools     search_notes(query), list_note_files() and, when the car index
              exists, estimate_mpg(specs) which RETRIEVES similar training cars
              (the LLM does the estimating; no regression model is involved)
  * Loop      ask the model -> if it requests tools, run them and feed the
              results back -> repeat until it answers or MAX_STEPS is reached
  * Guardrail the agent must call a tool before answering (one nudge)
  * Reviewer  a second role (fact-checker) verifies the answer against the
              retrieved excerpts; on FAIL the agent revises once
  * Memory    the running `messages` list (short-term, per question)

Plain RAG always retrieves once with the user's question. Here the agent
decides whether to retrieve, what to search for, which knowledge source to
use (course notes or car data), and whether to search again.

Leakage safety: estimate_mpg uses the experiment index, which is built from
data/mpg_train.csv only, so test cars can never be retrieved.
"""

from pathlib import Path

import config
import prompts
import rag

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search the course notes and return the most relevant excerpts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for in the notes"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_note_files",
            "description": "List the note files (topics) that exist in the knowledge base.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _key(feature: str) -> str:
    """'model year' -> 'model_year' (tool argument names cannot contain spaces)."""
    return feature.replace(" ", "_")


CAR_TOOL = {
    "type": "function",
    "function": {
        "name": "estimate_mpg",
        "description": (
            "Find known cars similar to the one described, to help estimate its "
            "fuel economy (mpg). All specs are required. Model year is two digits, "
            "e.g. 76 for 1976."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                _key(f): {
                    "type": "number",
                    "description": f"Value of '{f}'" + (
                        f" (unit:{config.FEATURE_UNITS[f]})" if config.FEATURE_UNITS.get(f, "").strip() else ""
                    ),
                }
                for f in config.FEATURES
            },
            "required": [_key(f) for f in config.FEATURES],
        },
    },
}


def load_car_index() -> rag.Index | None:
    """The training-rows-only index from `python experiment_llm.py --build`,
    or None if it has not been built (the car tool is then simply not offered)."""
    path = Path(config.EXPERIMENT_INDEX_PATH)
    return rag.Index(str(path)) if path.exists() else None


def _describe(values: dict) -> str:
    """Same text format the experiment script uses for training rows, so the
    query embeds close to the indexed rows."""
    return ", ".join(f"{f}: {values[f]:g}{config.FEATURE_UNITS.get(f, '')}" for f in config.FEATURES)


def _estimate_mpg(args: dict, car_index: rag.Index, found: list[dict]) -> str:
    values, missing = {}, []
    for f in config.FEATURES:
        raw = args.get(_key(f), args.get(f))
        try:
            values[f] = float(raw)
        except (TypeError, ValueError):
            missing.append(_key(f))
    if missing:
        return "Missing or invalid values: " + ", ".join(missing) + ". Ask the user for them."
    if values.get("model year", 0) > 1900:       # accept 1976, store as 76 like the data
        values["model year"] -= 1900
    results = car_index.retrieve(_describe(values), config.EXPERIMENT_TOP_K)
    found.extend(results)
    lines = "\n".join(f"- {r['text']}" for r in results)
    return f"Similar known cars (training data):\n{lines}"


def _run_tool(name: str, args: dict, index: rag.Index, car_index: rag.Index | None,
              found: list[dict]) -> str:
    """Execute one tool call and return its result as text for the model."""
    if name == "search_notes":
        results = index.retrieve(str(args.get("query", "")), config.TOP_K)
        found.extend(results)
        return prompts.format_context(results)
    if name == "list_note_files":
        return "\n".join(sorted({r["source"] for r in index.records}))
    if name == "estimate_mpg" and car_index is not None:
        return _estimate_mpg(args, car_index, found)
    return f"Unknown tool: {name}"


def _review(answer: str, found: list[dict]) -> str:
    """Second role: check the answer against what was actually retrieved."""
    user = f"EXCERPTS:\n{prompts.format_context(found)}\n\nANSWER:\n{answer}"
    return rag.chat(prompts.REVIEWER_SYSTEM_PROMPT, user, config.AGENT_TEMPERATURE)


def run_agent(question: str, index: rag.Index, car_index: rag.Index | None = None) -> dict:
    """Run the agent on one question.
    Returns {answer, review, chunks, trace}; trace is a list of event strings."""
    tools = SEARCH_TOOLS + ([CAR_TOOL] if car_index is not None else [])
    tool_names = ", ".join(t["function"]["name"] for t in tools)
    system = prompts.AGENT_SYSTEM_PROMPT + (prompts.AGENT_CAR_ADDENDUM if car_index is not None else "")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    found: list[dict] = []
    trace: list[str] = []
    tool_used = False
    nudged = False
    revisions = 0
    review = "not run"
    answer = ""

    for step in range(1, config.AGENT_MAX_STEPS + 1):
        reply = rag.chat_with_tools(messages, tools, config.AGENT_TEMPERATURE)
        messages.append(reply)
        calls = reply.get("tool_calls") or []

        if calls:                                        # act + observe
            tool_used = True
            for call in calls:
                fn = call["function"]
                args = fn.get("arguments") or {}
                trace.append(f"step {step}: tool {fn['name']}({args})")
                result = _run_tool(fn["name"], args, index, car_index, found)
                messages.append({"role": "tool", "tool_name": fn["name"], "content": result})
            continue

        answer = (reply.get("content") or "").strip()

        if not tool_used and not nudged:                 # guardrail: must use a tool first
            nudged = True
            trace.append(f"step {step}: answered without a tool -> nudged to call one")
            messages.append({"role": "user",
                             "content": f"You must call a tool ({tool_names}) before answering. Do it now."})
            continue

        review = _review(answer, found) if found else "skipped (nothing retrieved)"
        trace.append(f"step {step}: reviewer says {review}")
        if review.upper().startswith("FAIL") and revisions < config.AGENT_MAX_REVISIONS:
            revisions += 1
            messages.append({"role": "user",
                             "content": f"A fact-checker rejected your answer: {review} "
                                        "Revise it using only what the tools returned."})
            continue
        break
    else:
        trace.append(f"stopped: reached AGENT_MAX_STEPS={config.AGENT_MAX_STEPS}")
        if not answer:
            answer = "The agent could not finish within its step limit. Please rephrase."

    return {"answer": answer, "review": review, "chunks": found, "trace": trace}


if __name__ == "__main__":
    import sys

    idx = rag.Index(config.INDEX_PATH)
    q = " ".join(sys.argv[1:]) or "What is cosine similarity and why is it used in RAG?"
    out = run_agent(q, idx, load_car_index())
    print("\n".join(out["trace"]))
    print("\nANSWER:\n" + out["answer"])
    print("\nREVIEW:", out["review"])

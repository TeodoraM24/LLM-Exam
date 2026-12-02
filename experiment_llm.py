"""
LLM + RAG side of the comparison exercise (predict mpg from numeric inputs).

Data layout (from the regression side):
  data/mpg_train.csv         training rows: inputs + mpg
  data/mpg_test_inputs.csv   held-out cars: id + inputs only
  data/mpg_test_targets.csv  held-out answers: id + mpg

Rules this script enforces:
  * The RAG index contains ONLY training rows plus a short background note.
    Test rows and test targets are never indexed.
  * The prompt for a test car contains its input values only. The true mpg is
    read from the targets file AFTER the model has answered, purely to score it.
  * The LLM never calls the regression model or runs code; it only sees the
    retrieved text and must answer with a number.
  * There is no car-name column, so the model cannot recognise a car from memory.

Usage:
    python experiment_llm.py --build      # embed training rows once
    python experiment_llm.py              # predict test cars WITH RAG
    python experiment_llm.py --no-rag     # same cars, no retrieval (baseline)
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

import config
import rag

SYSTEM = (
    "TRAITS: You are a careful automotive data analyst.\n"
    f"TASK: Estimate the value of '{config.TARGET}' for the car described by "
    "the user. Use the similar example cars and background notes provided, if "
    "any. Reply with ONE number only (no unit, no explanation).\n"
    "TONE: Terse and numeric.\n"
    "TARGET: The reply is parsed by a program that expects a single number."
)


def describe(row: pd.Series, with_target: bool) -> str:
    parts = [f"{f}: {row[f]:g}{config.FEATURE_UNITS.get(f, '')}" for f in config.FEATURES]
    text = ", ".join(parts)
    return f"{text} -> {config.TARGET}: {row[config.TARGET]:g}" if with_target else text


def load_numeric(path: str, columns: list[str]) -> pd.DataFrame:
    """Read a CSV, drop rows with '?' or missing values in `columns`, make them numeric."""
    df = pd.read_csv(path)
    before = len(df)
    df = df.replace("?", pd.NA).dropna(subset=columns)
    for c in columns:
        df[c] = pd.to_numeric(df[c])
    if len(df) < before:
        print(f"  note: dropped {before - len(df)} rows with missing values from {path}")
    return df.reset_index(drop=True)


def build() -> None:
    train = load_numeric(config.TRAIN_CSV, config.FEATURES + [config.TARGET])
    records = [
        {"source": Path(config.TRAIN_CSV).name, "chunk_id": int(i),
         "text": describe(r, with_target=True)}
        for i, r in train.iterrows()
    ]
    for path in sorted(Path(config.EXPERIMENT_BACKGROUND_DIR).glob("*.md")):
        records.append({"source": path.name, "chunk_id": 0,
                        "text": path.read_text(encoding="utf-8").strip()})
    rag.build_index(records, config.EXPERIMENT_INDEX_PATH)


def parse_number(reply: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", reply)
    return float(match.group()) if match else None


def predict(use_rag: bool) -> None:
    inputs = load_numeric(config.TEST_INPUTS_CSV, config.FEATURES)
    targets = pd.read_csv(config.TEST_TARGETS_CSV).set_index(config.ID_COLUMN)[config.TARGET]
    missing = set(inputs[config.ID_COLUMN]) - set(targets.index)
    if missing:
        raise SystemExit(f"No target found for test ids: {sorted(missing)}")

    index = rag.Index(config.EXPERIMENT_INDEX_PATH) if use_rag else None
    rows = []
    for _, car in inputs.iterrows():
        query = describe(car, with_target=False)       # features only, never the target
        retrieved = index.retrieve(query, config.EXPERIMENT_TOP_K) if index else []
        context = "\n".join(f"- {c['text']}" for c in retrieved)
        user = (f"Similar known cars and notes:\n{context}\n\n" if context else "") + \
               f"Car to estimate: {query}\nEstimated {config.TARGET}:"
        reply = rag.chat(SYSTEM, user, config.EXPERIMENT_TEMPERATURE)
        pred = parse_number(reply)

        actual = float(targets[car[config.ID_COLUMN]])   # read only now, for scoring
        rows.append({
            "test_id": car[config.ID_COLUMN],
            "inputs": query,
            "actual": actual,
            "llm_prediction": pred,
            "abs_error": abs(pred - actual) if pred is not None else None,
            "raw_reply": reply,
            "retrieved": json.dumps([c["text"] for c in retrieved]),
        })
        print(f"{car[config.ID_COLUMN]}: actual={actual:g} llm={pred}")

    out = pd.DataFrame(rows)
    suffix = "" if use_rag else "_norag"
    out_path = Path(config.EXPERIMENT_OUTPUT.replace(".csv", f"{suffix}.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    failed = int(out["llm_prediction"].isna().sum())
    if failed:
        print(f"\nWARNING: {failed} replies had no parsable number (MAE ignores them)")
    print(f"\nMAE ({'RAG' if use_rag else 'no RAG'}): {out['abs_error'].mean():.3f}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="embed training rows")
    parser.add_argument("--no-rag", action="store_true", help="baseline without retrieval")
    args = parser.parse_args()
    build() if args.build else predict(use_rag=not args.no_rag)
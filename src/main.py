# src/main.py
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.tables import load_tables
from src.qa_engine import TabularQAEngine


def run_demo(engine: TabularQAEngine):
    questions = [
        # key_figures
        "What was EBITDA pre in 2024?",
        "How much did net sales change from 2023 to 2024?",
        "What is the EBITDA pre margin (% of net sales) in 2024?",

        # income_statement
        "What was profit after tax in 2023?",
        "What was operating result (EBIT) in 2024?",
        "What were finance costs in 2023?",

        # balance_sheet
        "What were total assets in 2024?",
        "What were cash and cash equivalents in 2023?",
        "What was goodwill in 2024?",
    ]

    for q in questions:
        r = engine.answer(q)  # auto routing
        print("\n" + "=" * 80)
        print("Q:", r.question)

        if r.route is not None:
            print("Routed table:", r.route.table)
            print("Routing reason:", r.route.reason)
            print("Routing scores:", r.route.scores)
        else:
            print("Table:", r.table)

        if r.evidence:
            print("Evidence:", r.evidence)

        print("\nGenerated code:\n", r.code)
        print("\nAnswer:", r.answer)
        print("Usage:", r.usage)

    print("\nDone.")


def run_golden(engine: TabularQAEngine, project_root: Path, golden_path: str):
    path = project_root / golden_path
    if not path.exists():
        raise FileNotFoundError(f"Golden file not found: {path}")

    df = pd.read_csv(path)
    if "question" not in df.columns:
        raise ValueError("golden.csv must contain a 'question' column")

    for i, row in df.iterrows():
        q = str(row["question"])
        r = engine.answer(q)

        print("\n" + "=" * 80)
        print(f"[{i}] Q:", r.question)
        if r.route is not None:
            print("Routed table:", r.route.table, "| reason:", r.route.reason)
        print("Answer:", r.answer)
        print("Code:", r.code)

    print("\nGolden run complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "golden"], default="demo")
    parser.add_argument("--golden", default="eval/golden.csv", help="Path to golden CSV")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    tables = load_tables(project_root)
    engine = TabularQAEngine(tables)

    if args.mode == "demo":
        run_demo(engine)
    else:
        run_golden(engine, project_root, args.golden)


if __name__ == "__main__":
    main()

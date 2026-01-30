# src/evaluate.py
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.tables import load_tables
from src.qa_engine import TabularQAEngine


def parse_expected(x: str) -> Any:
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"none", "null", "nan"}:
        return None
    try:
        if "." not in s:
            return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def to_float_if_possible(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, str) and x.startswith("ERROR:"):
        return None
    try:
        return float(str(x).strip())
    except Exception:
        return None


def numeric_match(pred: Any, exp: Any, atol: float = 1e-6, rtol: float = 1e-3) -> bool:
    p = to_float_if_possible(pred)
    e = to_float_if_possible(exp)
    if p is None or e is None:
        return False
    return bool(np.isclose(p, e, atol=atol, rtol=rtol))


def exact_or_numeric_match(pred: Any, exp: Any, atol: float, rtol: float) -> bool:
    if isinstance(exp, (int, float, np.integer, np.floating)):
        return numeric_match(pred, exp, atol=atol, rtol=rtol)
    return str(pred).strip() == str(exp).strip()


def safe_usage(usage: Dict[str, Any]) -> Tuple[int, int, int]:
    if not isinstance(usage, dict):
        return (0, 0, 0)
    inp = usage.get("input_tokens") or 0
    out = usage.get("output_tokens") or 0
    tot = usage.get("total_tokens") or (inp + out)
    return (int(inp), int(out), int(tot))


def print_block(
    idx: int,
    question: str,
    expected_table: str,
    expected_answer: Any,
    pred_table: str,
    pred_answer: Any,
    route_ok: bool,
    match: bool,
    exec_ok: bool,
    code: str,
    usage: Dict[str, Any],
    routing_reason: Optional[str],
    routing_scores: Optional[Dict[str, int]],
):
    print("\n" + "=" * 90)
    print(f"[{idx}] Q: {question}")
    print(f"Expected table: {expected_table} | Pred table: {pred_table} | route_ok: {route_ok}")
    if routing_reason is not None:
        print(f"Routing reason: {routing_reason}")
    if routing_scores is not None:
        print(f"Routing scores: {routing_scores}")

    print("\nGenerated code:")
    print(code)

    print("\nPred answer:", pred_answer)
    print("Exp answer :", expected_answer)
    print(f"match: {match} | exec_ok: {exec_ok}")

    inp, out, tot = safe_usage(usage)
    print(f"Tokens: input={inp}, output={out}, total={tot}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-table tabular QA")
    parser.add_argument("--golden", default="eval/golden.csv", help="Path to golden CSV")
    parser.add_argument("--out", default="eval/results.csv", help="Where to write detailed results CSV")
    parser.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance for numeric match")
    parser.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance for numeric match")
    parser.add_argument("--verbose", action="store_true", help="Print per-question details like main.py")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    golden_path = project_root / args.golden
    out_path = project_root / args.out

    if not golden_path.exists():
        raise FileNotFoundError(f"Golden file not found: {golden_path}")

    gold = pd.read_csv(golden_path)
    required_cols = {"question", "expected_answer", "expected_table"}
    missing = required_cols - set(gold.columns)
    if missing:
        raise ValueError(f"Golden CSV missing columns: {missing}. Required: {required_cols}")

    gold["expected_answer_parsed"] = gold["expected_answer"].apply(parse_expected)

    tables = load_tables(project_root)
    engine = TabularQAEngine(tables)

    rows = []
    total = len(gold)

    routed_correct = 0
    executed_ok = 0
    matched = 0
    oracle_total = 0
    oracle_matched = 0

    sum_inp = sum_out = sum_tot = 0

    for idx, r in gold.iterrows():
        q = str(r["question"])
        exp_table = str(r["expected_table"]).strip()
        exp_ans = r["expected_answer_parsed"]

        qa = engine.answer(q)

        pred_table = qa.table
        pred_ans = qa.answer

        route_ok = (pred_table == exp_table)
        if route_ok:
            routed_correct += 1

        exec_ok = not (isinstance(pred_ans, str) and pred_ans.startswith("ERROR:")) and pred_ans is not None
        if exec_ok:
            executed_ok += 1

        match = exact_or_numeric_match(pred_ans, exp_ans, atol=args.atol, rtol=args.rtol)
        if match:
            matched += 1

        # Oracle accuracy = accuracy when routing is correct
        if route_ok:
            oracle_total += 1
            if match:
                oracle_matched += 1

        inp, out, tot = safe_usage(qa.usage)
        sum_inp += inp
        sum_out += out
        sum_tot += tot

        routing_reason = getattr(qa.route, "reason", None) if qa.route else None
        routing_scores = getattr(qa.route, "scores", None) if qa.route else None

        if args.verbose:
            print_block(
                idx=idx,
                question=q,
                expected_table=exp_table,
                expected_answer=exp_ans,
                pred_table=pred_table,
                pred_answer=pred_ans,
                route_ok=route_ok,
                match=match,
                exec_ok=exec_ok,
                code=qa.code,
                usage=qa.usage,
                routing_reason=routing_reason,
                routing_scores=routing_scores,
            )

        rows.append({
            "idx": idx,
            "question": q,
            "expected_table": exp_table,
            "pred_table": pred_table,
            "route_ok": route_ok,

            "expected_answer": r["expected_answer"],
            "expected_answer_parsed": exp_ans,
            "pred_answer": pred_ans,
            "match": match,

            "exec_ok": exec_ok,
            "code": qa.code,

            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": tot,

            "routing_reason": routing_reason,
            "routing_scores": routing_scores,
            "evidence": qa.evidence,
        })

    results = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)

    routing_acc = routed_correct / total if total else 0.0
    exec_rate = executed_ok / total if total else 0.0
    ans_acc = matched / total if total else 0.0
    oracle_acc = (oracle_matched / oracle_total) if oracle_total else 0.0

    avg_inp = sum_inp / total if total else 0.0
    avg_out = sum_out / total if total else 0.0
    avg_tot = sum_tot / total if total else 0.0

    print("\n" + "=" * 90)
    print("=== Evaluation Summary ===")
    print(f"Total questions: {total}")
    print(f"Routing accuracy: {routing_acc:.3f} ({routed_correct}/{total})")
    print(f"Execution success rate: {exec_rate:.3f} ({executed_ok}/{total})")
    print(f"Answer accuracy: {ans_acc:.3f} ({matched}/{total})")
    print(f"Oracle answer accuracy (when route_ok): {oracle_acc:.3f} ({oracle_matched}/{oracle_total})")
    print(f"Avg tokens: input={avg_inp:.1f}, output={avg_out:.1f}, total={avg_tot:.1f}")
    print(f"Detailed results saved to: {out_path}")


if __name__ == "__main__":
    main()

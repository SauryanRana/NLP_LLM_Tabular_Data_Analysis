from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import re

import pandas as pd
from src.llm_client import OpenAICodeGen


@dataclass
class RouteDecision:
    table: str
    scores: Dict[str, int]
    reason: str


class HybridRouter:
    def __init__(self, tables: Dict[str, pd.DataFrame], llm: Optional[OpenAICodeGen] = None):
        self.tables = tables
        self.llm = llm or OpenAICodeGen()

        # keywords tuned for your 3 tables
        self.keywords = {
            "balance_sheet": [
                "balance sheet", "assets", "liabilities", "equity",
                "goodwill", "intangible", "inventories", "cash and cash equivalents",
                "retained earnings", "capital reserves", "deferred tax",
                "total assets", "total equity", "non-current", "current liabilities",
                "trade and other current receivables", "deferred tax liabilities",
            ],
            "income_statement": [
                "income statement", "profit", "loss", "net sales", "cost of sales",
                "gross profit", "operating result", "ebit", "finance costs",
                "income tax", "profit after tax", "profit before income tax",
                "earnings per share", "diluted", "basic",
            ],
            "key_figures": [
                "key figures", "change", "change_abs", "change_pct", "yoy",
                "ebitda", "ebitda pre", "eps pre", "operating cash flow", "margin",
                # IMPORTANT: fix EPS pre routing
                "pre", "per share pre", "earnings per share pre",
            ],
        }

    def _score(self, question: str) -> Dict[str, int]:
        q = question.lower()
        scores = {name: 0 for name in self.tables.keys()}

        # ---- Special disambiguation rules (very important) ----
        # 1) If question explicitly asks for "pre" metrics, prefer key_figures
        # (fixes: "earnings per share pre (€) in 2024?")
        if "earnings per share pre" in q or "per share pre" in q or "eps pre" in q or re.search(r"\bpre\b", q):
            if "key_figures" in scores:
                scores["key_figures"] += 6

        # 2) If question asks "earnings per share" BUT not "pre", prefer income_statement
        if "earnings per share" in q and "pre" not in q and "eps pre" not in q:
            if "income_statement" in scores:
                scores["income_statement"] += 4

        # 3) Strong preference for Key Figures when question asks about change/YoY
        change_terms = [
            "change", "changed", "increase", "increased", "decrease", "decreased",
            "yoy", "year over year", "percent change", "percentage change", "%", "growth"
        ]
        if any(t in q for t in change_terms):
            if "key_figures" in scores:
                scores["key_figures"] += 4

        # ---- Keyword + metric scoring ----
        for table, kws in self.keywords.items():
            df = self.tables[table]

            # Keyword scoring
            for kw in kws:
                kw_l = kw.lower()
                if len(kw_l) <= 3:
                    if re.search(rf"\b{re.escape(kw_l)}\b", q):
                        scores[table] += 2
                else:
                    if kw_l in q:
                        scores[table] += 2

            # Bonus: if question is about change and the table has explicit change columns
            if any(t in q for t in change_terms):
                cols = {c.lower() for c in df.columns}
                if "change_abs" in cols or "change_pct" in cols:
                    scores[table] += 3

            # Metric match bonus (lightweight)
            if "metric" in df.columns:
                metrics = df["metric"].dropna().astype(str).str.lower().tolist()
                for m in metrics[:250]:  # slightly higher cap for balance sheet
                    if m and m in q:
                        scores[table] += 1
                        break

        return scores

    def route(self, question: str) -> RouteDecision:
        scores = self._score(question)
        best_table, best_score = max(scores.items(), key=lambda x: x[1])

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top, second = sorted_scores[0], sorted_scores[1]

        # If confident, return
        if top[1] >= 3 and (top[1] - second[1]) >= 2:
            return RouteDecision(table=top[0], scores=scores, reason="rule-based confident")

        # Otherwise use LLM fallback
        table_names = list(self.tables.keys())
        prompt = f"""You are a router for tabular QA.
Choose the single best table for the question.

Tables:
{table_names}

Question: {question}

Return ONLY the table name."""
        code, _usage = self.llm.generate_pandas_code(
            question=prompt,
            columns=["(not applicable)"],
            metrics=table_names,
            return_usage=True,
        )

        chosen = code.strip().splitlines()[-1].strip().strip('"').strip("'")
        if chosen not in self.tables:
            chosen = best_table

        return RouteDecision(table=chosen, scores=scores, reason="llm fallback")

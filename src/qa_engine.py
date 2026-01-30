# src/qa_engine.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import pandas as pd

from src.llm_client import OpenAICodeGen
from src.code_executor import safe_exec
from src.router import HybridRouter, RouteDecision


@dataclass
class QAResult:
    question: str
    table: str
    code: str
    answer: Any
    usage: Dict[str, Any]
    evidence: Dict[str, Any]
    route: Optional[RouteDecision] = None


class TabularQAEngine:
    """
    Multi-table QA engine:
      - routes question to the best table (HybridRouter) unless table_name is provided
      - asks LLM to generate pandas code over that table
      - safely executes code and returns answer + evidence + token usage
    """

    def __init__(self, tables: Dict[str, pd.DataFrame], llm: Optional[OpenAICodeGen] = None):
        if not tables:
            raise ValueError("tables dict is empty")

        self.tables = tables
        self.llm = llm or OpenAICodeGen()
        self.router = HybridRouter(tables, llm=self.llm)

    @staticmethod
    def _extract_evidence(code: str) -> Dict[str, Any]:
        """
        Best-effort evidence extraction from common generated patterns like:
          df.loc[df['metric'] == 'X', '2024']
        Returns {"metric": "...", "column": "..."} when found.
        """
        import re

        m = re.search(
            r"df\.loc\[\s*df\[['\"]metric['\"]\]\s*==\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\]",
            code,
        )
        if m:
            return {"metric": m.group(1), "column": m.group(2)}
        return {}

    def answer(self, question: str, table_name: Optional[str] = None) -> QAResult:
        # 1) route if table not specified
        route_decision: Optional[RouteDecision] = None
        if table_name is None:
            route_decision = self.router.route(question)
            table_name = route_decision.table

        if table_name not in self.tables:
            raise KeyError(f"Unknown table '{table_name}'. Available: {list(self.tables.keys())}")

        df = self.tables[table_name]

        # 2) schema info for the LLM
        columns = list(df.columns)
        metrics = df["metric"].dropna().astype(str).tolist() if "metric" in df.columns else []

        # 3) generate code + usage
        code, usage = self.llm.generate_pandas_code(
            question=question,
            columns=columns,
            metrics=metrics,
            return_usage=True,
        )

        # 4) execute safely
        try:
            answer = safe_exec(code, df)
        except Exception as e:
            # You can choose to re-raise instead; for now return error string as answer
            answer = f"ERROR: {type(e).__name__}: {e}"

        # 5) evidence
        evidence = self._extract_evidence(code)

        return QAResult(
            question=question,
            table=table_name,
            code=code,
            answer=answer,
            usage=usage,
            evidence=evidence,
            route=route_decision,
        )

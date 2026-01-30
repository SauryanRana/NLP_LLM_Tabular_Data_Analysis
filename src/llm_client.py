import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SYSTEM_RULES = """You are a careful data analyst.
You will be given a pandas DataFrame named df.

Return ONLY Python pandas code (no backticks, no explanation).
The code must:
- assign the final answer to a variable named result
- not import anything
- not read/write files
- not call network/system
- not print anything


Use ONLY these columns: {columns}
Use ONLY metrics from df['metric'] list provided.
When selecting a single value, use .iloc[0] (not .sum()).
If the question cannot be answered from df, set result = None.
"""

@dataclass
class CodeGenConfig:
    model: str = "gpt-4o-mini"
    temperature: float = 0.0

class OpenAICodeGen:
    def __init__(self, config: Optional[CodeGenConfig] = None):
        self.config = config or CodeGenConfig()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found. Put it in .env")
        self.client = OpenAI(api_key=api_key)

    def generate_pandas_code(
        self,
        question: str,
        columns: List[str],
        metrics: List[str],
        return_usage: bool = False,
    ) -> str | Tuple[str, Dict[str, Any]]:
        prompt = f"""Question: {question}

df columns: {columns}

Valid df['metric'] values (use exact match):
{metrics}
"""

        resp = self.client.responses.create(
            model=self.config.model,
            input=[
                {"role": "system", "content": SYSTEM_RULES.format(columns=columns)},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
        )

        code = resp.output_text.strip()

        # Usage metadata (may be None depending on SDK/version)
        usage_obj = getattr(resp, "usage", None)
        usage = {}
        if usage_obj is not None:
            # These attribute names are used by the OpenAI SDK for Responses usage
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", None),
                "output_tokens": getattr(usage_obj, "output_tokens", None),
                "total_tokens": getattr(usage_obj, "total_tokens", None),
            }

        if return_usage:
            return code, usage
        return code

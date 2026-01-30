import pandas as pd
from pathlib import Path

def _load_parquet(project_root: Path, filename: str) -> pd.DataFrame:
    path = project_root / "data" / "processed" / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return pd.read_parquet(path)

def load_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "key_figures": _load_parquet(project_root, "key_figures.parquet"),
        "income_statement": _load_parquet(project_root, "income_statement.parquet"),
        "balance_sheet": _load_parquet(project_root, "balance_sheet.parquet"),
    }

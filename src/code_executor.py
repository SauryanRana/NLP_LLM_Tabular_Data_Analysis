import ast
from typing import Any, Dict
import pandas as pd

class UnsafeCodeError(Exception):
    pass

BANNED_NODES = (
    ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.Raise,
    ast.Global, ast.Nonlocal, ast.Lambda,
    ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
)

BANNED_NAMES = {
    "__import__", "open", "exec", "eval", "compile", "input",
    "os", "sys", "subprocess", "pathlib", "socket", "requests",
}

def validate_code(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCodeError(f"Syntax error: {e}") from e

    assigns_result = False

    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            raise UnsafeCodeError(f"Banned syntax: {type(node).__name__}")

        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise UnsafeCodeError(f"Banned name: {node.id}")

        if isinstance(node, ast.Attribute) and "__" in node.attr:
            raise UnsafeCodeError(f"Banned dunder attribute: {node.attr}")

        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "result":
                    assigns_result = True

    if not assigns_result:
        raise UnsafeCodeError("Code must assign to variable `result`.")

def safe_exec(code: str, df: pd.DataFrame) -> Any:
    validate_code(code)
    safe_globals: Dict[str, Any] = {"__builtins__": {}}
    safe_locals: Dict[str, Any] = {"df": df}
    exec(code, safe_globals, safe_locals)
    return safe_locals.get("result", None)

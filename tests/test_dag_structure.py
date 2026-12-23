"""
tests/test_dag_structure.py

Static AST validation for Airflow DAG files (no airflow import).
"""

from __future__ import annotations

import ast
from pathlib import Path

DAGS_DIR = Path(__file__).resolve().parents[1] / "dags"
EXPECTED_DAG_FILES = ("nse_daily_pipeline.py", "nifty_premarket.py")
ALLOWED_SHORT_CIRCUIT_TASKS = {"check_trading_day"}


def _is_short_circuit_expr(expr: ast.expr) -> bool:
    """Return True if an expression references short_circuit or ShortCircuitOperator."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    if isinstance(target, ast.Attribute):
        return target.attr == "short_circuit"
    if isinstance(target, ast.Name):
        return target.id in {"short_circuit", "ShortCircuitOperator"}
    return False


def _task_id_from_call(call: ast.Call, fallback: str) -> str:
    """Extract literal task_id keyword argument from a Call node, if present."""
    for kw in call.keywords:
        if kw.arg == "task_id" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return fallback


def _find_short_circuit_tasks(path: Path) -> list[str]:
    """Parse a DAG file with ast and return task IDs using short_circuit."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    decorator_nodes: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if _is_short_circuit_expr(dec):
                    decorator_nodes.add(id(dec))
                    task_id = _task_id_from_call(dec, node.name) if isinstance(dec, ast.Call) else node.name
                    found.append(task_id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and id(node) not in decorator_nodes and _is_short_circuit_expr(node):
            found.append(_task_id_from_call(node, "<call>"))

    return found


def test_only_check_trading_day_uses_short_circuit() -> None:
    dag_files = sorted(p for p in DAGS_DIR.glob("*.py") if p.name != "__init__.py")
    dag_names = {p.name for p in dag_files}
    for expected in EXPECTED_DAG_FILES:
        assert expected in dag_names, f"Missing expected DAG file: {expected}"

    disallowed: list[tuple[str, str]] = []
    for path in dag_files:
        for task_id in _find_short_circuit_tasks(path):
            if task_id not in ALLOWED_SHORT_CIRCUIT_TASKS:
                disallowed.append((path.name, task_id))

    assert not disallowed, f"Only {sorted(ALLOWED_SHORT_CIRCUIT_TASKS)} may use short_circuit; found: {disallowed}"


def _resolve_task_ids(expr: ast.expr, var_to_task: dict[str, str], fn_to_task: dict[str, str]) -> set[str]:
    """Resolve an AST expression (variable, list/tuple, or task call) to task IDs."""
    if isinstance(expr, ast.Name) and expr.id in var_to_task:
        return {var_to_task[expr.id]}
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: set[str] = set()
        for elt in expr.elts:
            out.update(_resolve_task_ids(elt, var_to_task, fn_to_task))
        return out
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in fn_to_task:
        return {fn_to_task[expr.func.id]}
    return set()


def _extract_dag_edges(path: Path, dag_fn_name: str) -> set[tuple[str, str]]:
    """Extract directed task dependency edges inside a @dag function using AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    dag_fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == dag_fn_name),
        None,
    )
    assert dag_fn is not None, f"Could not find DAG function {dag_fn_name!r} in {path.name}"

    fn_to_task: dict[str, str] = {}
    for node in dag_fn.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    fn_to_task[node.name] = _task_id_from_call(dec, node.name)
                elif isinstance(dec, ast.Attribute) and dec.attr == "task":
                    fn_to_task[node.name] = node.name
                elif isinstance(dec, ast.Name) and dec.id == "task":
                    fn_to_task[node.name] = node.name

    var_to_task: dict[str, str] = {}
    edges: set[tuple[str, str]] = set()

    def _handle_call(call: ast.Call) -> str | None:
        if not isinstance(call.func, ast.Name) or call.func.id not in fn_to_task:
            return None
        downstream = fn_to_task[call.func.id]
        for arg in call.args:
            for upstream in _resolve_task_ids(arg, var_to_task, fn_to_task):
                edges.add((upstream, downstream))
        for kw in call.keywords:
            for upstream in _resolve_task_ids(kw.value, var_to_task, fn_to_task):
                edges.add((upstream, downstream))
        return downstream

    def _handle_binop(expr: ast.BinOp) -> set[str]:
        left_tasks = _handle_binop(expr.left) if isinstance(expr.left, ast.BinOp) else _resolve_task_ids(expr.left, var_to_task, fn_to_task)
        right_tasks = _handle_binop(expr.right) if isinstance(expr.right, ast.BinOp) else _resolve_task_ids(expr.right, var_to_task, fn_to_task)
        if isinstance(expr.op, ast.RShift):
            for u in left_tasks:
                for v in right_tasks:
                    edges.add((u, v))
            return right_tasks
        if isinstance(expr.op, ast.LShift):
            for u in right_tasks:
                for v in left_tasks:
                    edges.add((u, v))
            return left_tasks
        return set()

    for stmt in dag_fn.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            task_id = _handle_call(stmt.value)
            if task_id is not None:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        var_to_task[target.id] = task_id
        elif isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call):
                _handle_call(stmt.value)
            elif isinstance(stmt.value, ast.BinOp):
                _handle_binop(stmt.value)

    return edges


def _is_reachable(edges: set[tuple[str, str]], src: str, dst: str) -> bool:
    seen: set[str] = set()
    stack = [src]
    while stack:
        cur = stack.pop()
        for u, v in edges:
            if u == cur:
                if v == dst:
                    return True
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    return False


def test_nse_daily_pipeline_downstream_order() -> None:
    edges = _extract_dag_edges(DAGS_DIR / "nse_daily_pipeline.py", "nse_daily_pipeline")
    required_edges = {
        ("update_redis", "refresh_index"),
        ("refresh_index", "score_news"),
        ("score_news", "aggregate_sentiment"),
        ("aggregate_sentiment", "generate_signals"),
        ("fetch_fii_dii", "generate_signals"),
        ("aggregate_sentiment", "predict_prices"),
        ("aggregate_sentiment", "index_news"),
        ("generate_signals", "analyze_all"),
        ("predict_prices", "analyze_all"),
        ("index_news", "analyze_all"),
        ("fetch_ohlcv", "store"),
        ("compute_indicators", "store"),
        ("fetch_fundamentals", "store_fundamentals"),
        ("fetch_news", "store_news"),
    }
    missing = sorted(required_edges - edges)
    assert not missing, f"Missing required nse_daily_pipeline edges: {missing}; got: {sorted(edges)}"
    assert not _is_reachable(edges, "index_news", "generate_signals")
    assert not _is_reachable(edges, "generate_signals", "index_news")
    # Optional branches must never block core OHLCV storage or price predictions
    assert not _is_reachable(edges, "fetch_fundamentals", "store")
    assert not _is_reachable(edges, "fetch_news", "store")
    assert not _is_reachable(edges, "generate_signals", "predict_prices")

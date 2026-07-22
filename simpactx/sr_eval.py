"""Minimal SR expression evaluator for simpactx.

simpactx needs to call a SR model's predict function (for SHAP) without
importing from the symex package.  This module provides a self-contained
evaluator that works on expression strings via SymPy + NumPy lambdify.

When simpactx becomes its own repo, this file travels with it unchanged.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def evaluate_expression(
    expression_str: str,
    X: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """Evaluate a SymPy-compatible expression string over a data matrix X.

    Parameters
    ----------
    expression_str : str
        SymPy-parseable expression using feature_names as variable names.
    X : np.ndarray, shape (n_samples, n_features)
    feature_names : list[str]
        Column names for X in order.

    Returns
    -------
    np.ndarray, shape (n_samples,)
    """
    symbols = {name: sp.Symbol(name) for name in feature_names}
    # Also add positional aliases x0..xN for robustness.
    for i, name in enumerate(feature_names):
        symbols[f"x{i}"] = symbols[name]

    expr = sp.sympify(expression_str, locals=symbols)
    sym_list = [symbols[name] for name in feature_names]
    f = sp.lambdify(sym_list, expr, modules="numpy")
    cols = [X[:, i] for i in range(len(feature_names))]
    result = f(*cols)
    return np.asarray(result, dtype=float).flatten() if np.ndim(result) == 0 \
        else np.asarray(result, dtype=float)

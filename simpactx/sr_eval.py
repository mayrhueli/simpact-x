from __future__ import annotations

import numpy as np
import sympy as sp


def evaluate_expression(expression_str: str, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Evaluate an SR expression string on the rows of X.

    Variables may be written as feature names or as x0..xN.
    """
    symbols = {name: sp.Symbol(name) for name in feature_names}
    for i, name in enumerate(feature_names):
        symbols[f"x{i}"] = symbols[name]

    expr = sp.sympify(expression_str, locals=symbols)
    f = sp.lambdify([symbols[name] for name in feature_names], expr, modules="numpy")
    result = np.asarray(f(*[X[:, i] for i in range(len(feature_names))]), dtype=float)
    # a constant expression gives a scalar; return it as a length-1 array
    return result.flatten() if result.ndim == 0 else result
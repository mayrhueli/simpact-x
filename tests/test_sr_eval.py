import numpy as np

from simpactx.sr_eval import evaluate_expression

X = np.array([[1.0, 2.0], [3.0, 4.0]])


def test_feature_names_and_positions_both_work():
    assert evaluate_expression("age * x1 + 1", X, ["age", "bmi"]).tolist() == [3.0, 13.0]


def test_constant_expression_gives_one_value():
    assert evaluate_expression("2.5", X, ["age", "bmi"]).tolist() == [2.5]
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluation import calculate_ks_statistic


def test_ks_statistic_between_zero_and_one():
    y_true = pd.Series([0, 0, 1, 1])
    y_probability = pd.Series([0.1, 0.2, 0.8, 0.9])

    ks = calculate_ks_statistic(y_true, y_probability)

    assert 0 <= ks <= 1


def test_ks_statistic_perfect_separation():
    y_true = pd.Series([0, 0, 1, 1])
    y_probability = pd.Series([0.1, 0.2, 0.8, 0.9])

    ks = calculate_ks_statistic(y_true, y_probability)

    assert ks == 1.0
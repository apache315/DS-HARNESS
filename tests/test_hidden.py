import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from benchmarks.make_hidden import POSITIVE, TARGET, leak_late, leak_pair

N = 3000


@pytest.fixture(scope="module")
def source():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"duration": rng.integers(4, 60, N),
                         "class": rng.choice(["good", "bad"], N, p=[0.7, 0.3])})  # fmt: skip


def auc(df, values):
    a = roc_auc_score(df[TARGET] == POSITIVE, values)
    return max(a, 1 - a)


def test_leak_pair_is_hidden_in_each_column_and_revealed_by_the_ratio(source):
    df = leak_pair(source, np.random.default_rng(1))
    assert auc(df, df["totale"]) < 0.6 and auc(df, df["netto"]) < 0.7  # sotto lo screening (0,9)
    assert auc(df, df["netto"] / df["totale"]) > 0.95


def test_leak_late_is_below_the_single_column_screen(source):
    df = leak_late(source, np.random.default_rng(1))
    assert 0.7 < auc(df, df["giorni_ritardo"]) < 0.9

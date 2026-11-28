"""Turbine-level split and class balancing (no dataset needed)."""

import pandas as pd
import pytest

import data_preparation as dp


@pytest.fixture
def catalog():
    # 30 turbines, 6 fragments each, alternating labels.
    rows = [{"Turbine": t, "label": "TTP" if i % 2 else "Normal"} for t in range(1, 31) for i in range(6)]
    return pd.DataFrame(rows)


def test_split_is_turbine_disjoint(catalog):
    train, val, test = dp.split_by_turbine(catalog)
    t_train, t_val, t_test = set(train.Turbine), set(val.Turbine), set(test.Turbine)
    assert not (t_train & t_val or t_train & t_test or t_val & t_test)
    assert t_train | t_val | t_test == set(catalog.Turbine)
    assert len(train) + len(val) + len(test) == len(catalog)


def test_split_is_deterministic(catalog):
    first = [set(d.Turbine) for d in dp.split_by_turbine(catalog)]
    second = [set(d.Turbine) for d in dp.split_by_turbine(catalog)]
    assert first == second


def test_leak_is_rejected(catalog):
    train, val, _ = dp.split_by_turbine(catalog)
    with pytest.raises(ValueError, match="leakage"):
        dp.check_turbine_disjoint(train, val, train.head(1))


@pytest.mark.parametrize("nsample", [2, 50])  # without / with replacement
def test_resample_to_balance(catalog, nsample):
    out = dp.resample_to_balance(catalog, "label", nsample)
    assert out["label"].value_counts().to_dict() == {"Normal": nsample, "TTP": nsample}

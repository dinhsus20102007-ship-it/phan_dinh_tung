import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_pilot_manifest as m  # noqa: E402


def _fake_ct(n_patients: int = 200, multi: tuple = (5, 50, 120)) -> pd.DataFrame:
    rows = []
    for i in range(1, n_patients + 1):
        pid = f"LIDC-IDRI-{i:04d}"
        for k in range(2 if i in multi else 1):
            rows.append({m.COL_SUBJECT: pid, m.COL_SERIES: f"{pid}.{k}"})
    return pd.DataFrame(rows)


def test_size_unique_sorted():
    out = m.choose_patients(_fake_ct(), n=30, seed=1)
    assert len(out) == 30 and len(set(out)) == 30 and out == sorted(out)


def test_reproducible_and_seed_matters():
    ct = _fake_ct()
    assert m.choose_patients(ct, 30, 1) == m.choose_patients(ct, 30, 1)
    assert m.choose_patients(ct, 30, 1) != m.choose_patients(ct, 30, 2)


def test_contains_anchors():
    out = m.choose_patients(_fake_ct(), n=30, seed=1)
    first10 = [f"LIDC-IDRI-{i:04d}" for i in range(1, 11)]
    multi = [f"LIDC-IDRI-{i:04d}" for i in (5, 50, 120)]
    assert set(first10) <= set(out) and set(multi) <= set(out)


def test_small_n_takes_first_ids():
    assert m.choose_patients(_fake_ct(), n=3, seed=1) == [
        "LIDC-IDRI-0001", "LIDC-IDRI-0002", "LIDC-IDRI-0003"]


def test_n_too_large():
    with pytest.raises(ValueError):
        m.choose_patients(_fake_ct(n_patients=50), n=51, seed=1)
import pandas as pd

from scripts.lidc_manifest import patient_splits, write_split_manifest
from scripts.extract_pylidc_masks import strict_majority


def test_patient_split_is_reproducible_grouped_and_approximately_80_10_10(tmp_path):
    patients = [f"P{i:03}" for i in range(100)]
    one = patient_splits(patients, seed=42)
    assert one == patient_splits(reversed(patients), seed=42)
    assert len({one[p] for p in patients}) == 3
    assert sum(v == "train" for v in one.values()) == 80
    assert sum(v == "validation" for v in one.values()) == 10
    assert sum(v == "test" for v in one.values()) == 10

    source = pd.DataFrame({"patient_id": ["P1", "P1", "P2", "P3"], "series_uid": ["a", "b", "c", "d"]})
    source.to_csv(tmp_path / "index.csv", index=False)
    output = write_split_manifest(tmp_path / "index.csv", tmp_path / "split.csv", seed=42)
    assert output.groupby("patient_id").split.nunique().max() == 1
    assert output.split_seed.eq(42).all()


def test_reader_vote_requires_strictly_more_than_half():
    masks = [[[1, 1, 0]], [[1, 0, 1]], [[0, 0, 1]], [[0, 1, 0]]]
    # 2/4 is a tie and stays out; 3/4 is included.
    assert strict_majority(masks).tolist() == [[False, False, False]]
    assert strict_majority(masks[:3]).tolist() == [[True, False, True]]

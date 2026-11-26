"""Regression checks for full-cohort LIDC manifest integrity."""

import pytest

from build_lidc_input_manifest import exact_uid_map, require_exact_uids, resolve_patient_split, validate_full_manifest, validate_qc_rows
from extract_pylidc_masks import xml_roi_contour_counts
from lidc_manifest import classify_sop_reference
from lidc_raw_inventory import classify_availability
from xml.etree import ElementTree as ET


def test_missing_duplicate_and_unexpected_uids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        exact_uid_map([{"series_uid": "a"}, {"series_uid": "a"}], "series_uid", "test")
    with pytest.raises(ValueError, match="coverage mismatch"):
        require_exact_uids({"a", "unexpected"}, {"a", "missing"}, "test")


def test_qc_schema_without_version_and_provenance_is_rejected():
    uid = "series-a"
    row = {"series_uid": uid, "patient_id": "patient-a", "preprocessing_version": "",
           "cache_schema_version": "", "qc_status": "PASS", "qc_reason": "",
           "padding_status": "verified", "hu_transform_status": "verified", "n_sampled": "1"}
    with pytest.raises(ValueError, match="lacks pre9_schema3 provenance"):
        validate_qc_rows([row], {uid: {"ok": "true"}}, {uid}, {uid: {"patient_id": "patient-a"}})


def test_wrong_qc_version_is_rejected():
    uid = "series-a"
    row = {"series_uid": uid, "patient_id": "patient-a", "preprocessing_version": "6",
           "cache_schema_version": "1", "qc_status": "PASS", "qc_reason": "",
           "padding_status": "verified", "hu_transform_status": "verified", "n_sampled": "1"}
    with pytest.raises(ValueError, match="wrong QC version/schema"):
        validate_qc_rows([row], {uid: {"ok": "true"}}, {uid}, {uid: {"patient_id": "patient-a"}})


def test_subset_and_changed_split_are_rejected():
    approved = {"a": {"patient_id": "patient-a", "split": "train"},
                "b": {"patient_id": "patient-b", "split": "validation"}}
    row_a = {"series_uid": "a", "patient_id": "patient-a", "split": "train",
             "cohort_uid_sha256": "digest", "cohort_source_uid_count": "2"}
    with pytest.raises(ValueError, match="subset"):
        validate_full_manifest([row_a], 2, "digest", approved)
    row_b = {"series_uid": "b", "patient_id": "patient-b", "split": "train",
             "cohort_uid_sha256": "digest", "cohort_source_uid_count": "2"}
    with pytest.raises(ValueError, match="split changed"):
        validate_full_manifest([row_a, row_b], 2, "digest", approved)


def test_left_only_report_with_complete_raw_uid_evidence_is_available():
    assert classify_availability(actual=138, unique_sops=138, expected=138,
                                 patient_ok=True, study_ok=True, modality_ok=True) == "complete_count_uid_unique"


def test_partial_raw_series_is_not_available():
    assert classify_availability(actual=137, unique_sops=137, expected=138,
                                 patient_ok=True, study_ok=True, modality_ok=True) == "partial"


def test_sop_existing_only_under_other_series_is_separate_from_missing():
    pairs = {("series-a", "sop-1"), ("series-b", "sop-2")}
    assert classify_sop_reference("series-a", "sop-1", pairs) == "matched"
    assert classify_sop_reference("series-a", "sop-2", pairs) == "sop_uid_found_in_other_series"
    assert classify_sop_reference("series-a", "sop-3", pairs) == "sop_uid_missing_in_series"
    assert classify_sop_reference("series-c", "sop-3", pairs) == "series_uid_absent_local"


def test_point_only_xml_is_not_a_contour_and_does_not_make_mask():
    xml = ET.fromstring("""<root><unblindedReadNodule><roi><edgeMap><xCoord>10</xCoord><yCoord>12</yCoord></edgeMap></roi></unblindedReadNodule></root>""")
    assert xml_roi_contour_counts(xml) == (1, 1, 0)


def test_polygon_xml_roi_is_detected_as_contour_candidate():
    xml = ET.fromstring("""<root><unblindedReadNodule><roi>
      <edgeMap><xCoord>10</xCoord><yCoord>12</yCoord></edgeMap>
      <edgeMap><xCoord>11</xCoord><yCoord>12</yCoord></edgeMap>
      <edgeMap><xCoord>11</xCoord><yCoord>13</yCoord></edgeMap>
    </roi></unblindedReadNodule></root>""")
    assert xml_roi_contour_counts(xml) == (1, 0, 1)


def test_patient_missing_from_split_is_not_assigned():
    assert resolve_patient_split("patient-unassigned", {"patient-a": "train"}) == ""

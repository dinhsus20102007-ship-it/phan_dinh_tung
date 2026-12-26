"""Select N CT patients (1..1010) from LIDC-IDRI and download any missing DICOM series from TCIA.

Features:
  - Filters official TCIA LIDC-IDRI digest strictly to Modality == 'CT' (1,010 patients / 1,018 series).
  - Deterministic nested selection: n=100 (seed=42) matches pilot_100.tcia 100%, and any n > 100
    is a strict superset so already-downloaded local DICOM series are reused with zero re-download.
  - Automatically extracts LIDC-XML-only.zip if data/raw/LIDC-XML is absent.
  - Verifies local DICOM series by header (SeriesInstanceUID, unique SOPInstanceUID count == Image Count, Modality == CT).
  - Downloads only missing/incomplete series via TCIA's public NBIA REST v1 API (pure Python stdlib,
    parallel threads + retries + atomic extraction) or via an optional NBIA Data Retriever CLI binary.
  - Emits self-contained `selected_cohort.tcia` and `selected_series_metadata.csv` so downstream
    pipeline steps require zero pilot-specific files in `metadata/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIGEST = ROOT / "data/manifests/TCIA_LIDC-IDRI_20200921-nbia-digest.xlsx"
DEFAULT_FULL_TCIA = ROOT / "data/manifests/TCIA_LIDC-IDRI_20200921.tcia"
DEFAULT_XML_ZIP = ROOT / "data/manifests/LIDC-XML-only.zip"
TCIA_GET_IMAGE_URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"
TCIA_XML_ZIP_URL = (
    "https://wiki.cancerimagingarchive.net/download/attachments/1966254/"
    "LIDC-XML-only.zip"
)
HEADER_TAGS = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "Modality"]


def read_tcia_header_and_uids(path: Path) -> tuple[list[str], list[str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    marker = next(i for i, ln in enumerate(lines) if ln.strip().startswith("ListOfSeriesToDownload"))
    header = lines[: marker + 1]
    uids = [ln.strip() for ln in lines[marker + 1 :] if ln.strip()]
    return header, uids


def write_tcia_manifest(header: list[str], uids: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header + list(uids)) + "\n", encoding="utf-8", newline="\n")


def select_ct_patients(ct_df: pd.DataFrame, n_patients: int, seed: int = 42, n_first: int = 10) -> list[str]:
    """Deterministically select `n_patients` CT Patient IDs with nested reuse of the 100-patient pilot."""
    all_ids = sorted(ct_df["Patient ID"].astype(str).unique())
    total = len(all_ids)
    if not (1 <= n_patients <= total):
        raise ValueError(f"n_patients={n_patients} must be between 1 and {total}")
    if n_patients == total:
        return all_ids

    scans_per_patient = ct_df.groupby("Patient ID").size()
    multi_scan = sorted(scans_per_patient[scans_per_patient > 1].index.astype(str))
    anchors = list(dict.fromkeys(all_ids[:n_first] + multi_scan))

    # Build the exact 100-patient pilot base so n=100 (seed=42) matches pilot_100.tcia 100%,
    # and n < 100 or n > 100 nests cleanly with existing local downloads.
    pilot_target = min(100, total)
    base_anchors = anchors[:pilot_target]
    anchor_set = set(base_anchors)
    pool = [pid for pid in all_ids if pid not in anchor_set]
    rng_base = np.random.default_rng(seed)
    base_random = rng_base.choice(pool, size=max(0, pilot_target - len(base_anchors)), replace=False).tolist()
    pilot_ordered = base_anchors + base_random  # exact 100 patients when total >= 100

    if n_patients <= len(pilot_ordered):
        if n_patients == len(pilot_ordered):
            return sorted(pilot_ordered)
        return sorted(pilot_ordered[:n_patients])

    pilot_set = set(pilot_ordered)
    remaining_pool = [pid for pid in all_ids if pid not in pilot_set]
    rng_extra = np.random.default_rng(seed + 1000)
    extra = rng_extra.choice(remaining_pool, size=n_patients - len(pilot_ordered), replace=False).tolist()
    return sorted(pilot_ordered + extra)


def ensure_xml_extracted(raw_xml_dir: Path, xml_zip_path: Path = DEFAULT_XML_ZIP, download_if_missing: bool = True) -> int:
    """Ensure LIDC XML annotations exist under `raw_xml_dir`, extracting from `xml_zip_path` if needed."""
    existing = list(raw_xml_dir.rglob("*.xml")) if raw_xml_dir.is_dir() else []
    if existing:
        return len(existing)
    if not xml_zip_path.is_file():
        if not download_if_missing:
            raise FileNotFoundError(f"LIDC XML directory {raw_xml_dir} is empty and {xml_zip_path} does not exist")
        xml_zip_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(TCIA_XML_ZIP_URL, headers={"User-Agent": "LIDC-Pipeline/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            xml_zip_path.write_bytes(resp.read())
    raw_xml_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(xml_zip_path, "r") as zf:
        zf.extractall(raw_xml_dir)
    return len(list(raw_xml_dir.rglob("*.xml")))


SKIP_DIRS = {"venv", ".venv", ".git", ".downloading", "__pycache__"}


def _iter_dicom_files(raw_dicom_root: Path) -> list[Path]:
    """List *.dcm files under raw_dicom_root while skipping virtualenvs and hidden cache dirs."""
    if not raw_dicom_root.is_dir():
        return []
    files: list[Path] = []
    for path in raw_dicom_root.rglob("*.dcm"):
        try:
            rel_parts = path.relative_to(raw_dicom_root).parts[:-1]
        except ValueError:
            rel_parts = path.parts[:-1]
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        files.append(path)
    return sorted(files)


def _read_dcm_quick(path: Path) -> tuple[str, str, str, str] | None:
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True, specific_tags=HEADER_TAGS)
        return (
            str(getattr(ds, "SeriesInstanceUID", "")),
            str(getattr(ds, "SOPInstanceUID", "")),
            str(getattr(ds, "PatientID", "")),
            str(getattr(ds, "Modality", "")),
        )
    except Exception:
        return None


def discover_local_ct_series(raw_dicom_root: Path, ct_df: pd.DataFrame) -> tuple[list[str], pd.DataFrame, dict[str, Any]]:
    """Scan local DICOM directory and keep only valid LIDC-IDRI lung CT series present on disk."""
    dcm_files = _iter_dicom_files(raw_dicom_root)
    if not dcm_files:
        raise FileNotFoundError(f"No .dcm files found under {raw_dicom_root}")

    valid_ct_uids = set(ct_df["Series Instance UID"].astype(str).str.strip())
    by_series: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    skipped_non_ct: set[str] = set()
    skipped_not_in_digest: set[str] = set()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_read_dcm_quick, dcm_files):
            if res is None:
                continue
            series_uid, sop_uid, patient_id, modality = res
            if not series_uid:
                continue
            if modality != "CT":
                skipped_non_ct.add(series_uid)
                continue
            if series_uid not in valid_ct_uids:
                skipped_not_in_digest.add(series_uid)
                continue
            if sop_uid:
                by_series[series_uid].append((sop_uid, patient_id, modality))

    if not by_series:
        raise ValueError(
            f"Found {len(dcm_files)} .dcm files under {raw_dicom_root}, but 0 matched LIDC-IDRI CT series "
            f"(non_ct={len(skipped_non_ct)}, not_in_digest={len(skipped_not_in_digest)})"
        )

    matched_uids = sorted(by_series.keys())
    sel_df = ct_df[ct_df["Series Instance UID"].astype(str).isin(matched_uids)].sort_values(
        ["Patient ID", "Series Instance UID"]
    )
    selected_patients = sorted(sel_df["Patient ID"].astype(str).unique().tolist())
    filter_report = {
        "scanned_dcm_files": len(dcm_files),
        "matched_ct_series": len(matched_uids),
        "matched_ct_patients": len(selected_patients),
        "skipped_non_ct_series": sorted(skipped_non_ct),
        "skipped_not_in_lidc_ct_digest_series": sorted(skipped_not_in_digest),
    }
    return selected_patients, sel_df, filter_report


def scan_local_complete_series(raw_dicom_root: Path, expected_by_uid: dict[str, dict[str, Any]]) -> set[str]:
    """Return Series UIDs in `expected_by_uid` that are already complete and valid under `raw_dicom_root`."""
    dcm_files = _iter_dicom_files(raw_dicom_root)
    if not dcm_files:
        return set()

    by_series: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    bad_series: set[str] = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_read_dcm_quick, dcm_files):
            if res is None:
                continue
            series_uid, sop_uid, patient_id, modality = res
            if series_uid in expected_by_uid:
                if not sop_uid:
                    bad_series.add(series_uid)
                else:
                    by_series[series_uid].append((sop_uid, patient_id, modality))

    complete: set[str] = set()
    for uid, exp in expected_by_uid.items():
        if uid in bad_series:
            continue
        obs = by_series.get(uid, [])
        if not obs:
            continue
        sops = {x[0] for x in obs}
        patients = {x[1] for x in obs}
        modalities = {x[2] for x in obs}
        expected_count = int(exp["ImageCount"])
        if (
            len(obs) == expected_count
            and len(sops) == expected_count
            and patients == {exp["PatientID"]}
            and modalities == {"CT"}
        ):
            complete.add(uid)
    return complete


def _download_one_series_rest(
    series_meta: dict[str, Any],
    raw_dicom_root: Path,
    max_retries: int = 4,
    timeout_sec: int = 300,
) -> tuple[str, bool, str]:
    """Download one CT series ZIP from TCIA public REST API, verify headers, and place atomically."""
    uid = series_meta["SeriesInstanceUID"]
    patient_id = series_meta["PatientID"]
    study_uid = series_meta["StudyInstanceUID"]
    expected_count = int(series_meta["ImageCount"])

    target_dir = raw_dicom_root / patient_id / study_uid[-12:] / uid[-12:]
    temp_dir = raw_dicom_root / ".downloading" / uid
    url = f"{TCIA_GET_IMAGE_URL}?{urllib.parse.urlencode({'SeriesInstanceUID': uid})}"

    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            temp_dir.mkdir(parents=True, exist_ok=True)

            req = urllib.request.Request(url, headers={"User-Agent": "LIDC-Pipeline/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                payload = resp.read()

            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                dcm_members = [m for m in zf.namelist() if m.lower().endswith(".dcm")]
                if not dcm_members:
                    raise ValueError("ZIP archive from TCIA contained zero .dcm files")
                for idx, member in enumerate(dcm_members):
                    out_file = temp_dir / f"{idx:06d}.dcm"
                    with zf.open(member) as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

            # Verify extracted DICOM count and unique SOPInstanceUIDs before committing
            extracted = sorted(temp_dir.glob("*.dcm"))
            sops = set()
            for f in extracted:
                info = _read_dcm_quick(f)
                if info is None or info[0] != uid or info[3] != "CT" or not info[1]:
                    raise ValueError(f"corrupt or mismatched DICOM slice in downloaded series {uid}")
                sops.add(info[1])
            if len(extracted) != expected_count or len(sops) != expected_count:
                raise ValueError(
                    f"downloaded count mismatch for {uid}: got {len(extracted)} files ({len(sops)} SOPs), expected {expected_count}"
                )

            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(temp_dir), str(target_dir))
            return uid, True, ""
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 15))
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
    return uid, False, last_err


def prepare_and_download_cohort(
    *,
    out_dir: Path,
    raw_dicom_root: Path,
    raw_xml_dir: Path,
    digest_path: Path = DEFAULT_DIGEST,
    full_tcia_path: Path = DEFAULT_FULL_TCIA,
    xml_zip_path: Path = DEFAULT_XML_ZIP,
    n_patients: int | None = 100,
    seed: int = 42,
    skip_download: bool = False,
    use_local_only: bool = False,
    backend: str = "rest",
    nbia_cli: Path | None = None,
    download_workers: int = 4,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    raw_dicom_root = raw_dicom_root.resolve()
    raw_xml_dir = raw_xml_dir.resolve()

    header, full_uids = read_tcia_header_and_uids(full_tcia_path)
    df = pd.read_excel(digest_path, sheet_name="Metadata")
    ct = df[df["Modality"] == "CT"].copy()
    total_ct_patients = int(ct["Patient ID"].nunique())

    local_filter_report: dict[str, Any] | None = None
    if use_local_only:
        skip_download = True
        selected_patients, sel_df, local_filter_report = discover_local_ct_series(raw_dicom_root, ct)
    else:
        target_n = total_ct_patients if n_patients is None else int(n_patients)
        selected_patients = select_ct_patients(ct, target_n, seed=seed)
        sel_df = ct[ct["Patient ID"].isin(selected_patients)].sort_values(["Patient ID", "Series Instance UID"])

    missing_in_master = set(sel_df["Series Instance UID"]) - set(full_uids)
    if missing_in_master:
        raise ValueError(f"{len(missing_in_master)} selected CT Series UIDs absent from master .tcia manifest")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / "selected_cohort.tcia"
    metadata_out = out_dir / "selected_series_metadata.csv"

    selected_uids = sel_df["Series Instance UID"].astype(str).tolist()
    write_tcia_manifest(header, selected_uids, manifest_out)

    meta_rows: list[dict[str, Any]] = []
    expected_by_uid: dict[str, dict[str, Any]] = {}
    for rec in sel_df.to_dict("records"):
        uid = str(rec["Series Instance UID"]).strip()
        annot_raw = rec.get("Annotations Flag")
        annot_str = "" if pd.isna(annot_raw) else str(annot_raw)
        item = {
            "PatientID": str(rec["Patient ID"]).strip(),
            "StudyInstanceUID": str(rec["Study Instance UID"]).strip(),
            "SeriesInstanceUID": uid,
            "Modality": str(rec["Modality"]).strip(),
            "ImageCount": int(rec["Image Count"]),
            "FileSize": int(rec["File Size"]) if pd.notna(rec.get("File Size")) else 0,
            "AnnotationsFlag": annot_str,
            "Manufacturer": "" if pd.isna(rec.get("Manufacturer")) else str(rec.get("Manufacturer")).strip(),
        }
        meta_rows.append(item)
        expected_by_uid[uid] = item

    with metadata_out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(meta_rows[0]))
        writer.writeheader()
        writer.writerows(meta_rows)

    xml_count = ensure_xml_extracted(
        raw_xml_dir,
        xml_zip_path=xml_zip_path,
        download_if_missing=use_local_only or (not skip_download),
    )
    already_complete = scan_local_complete_series(raw_dicom_root, expected_by_uid)
    missing_uids = [uid for uid in selected_uids if uid not in already_complete]

    downloaded_now: list[str] = []
    failures: list[dict[str, str]] = []

    if missing_uids and not skip_download:
        raw_dicom_root.mkdir(parents=True, exist_ok=True)
        if backend == "nbia-cli" or nbia_cli is not None:
            if nbia_cli is None or not nbia_cli.is_file():
                raise FileNotFoundError(f"NBIA CLI executable not found: {nbia_cli}")
            missing_tcia = out_dir / "missing_to_download.tcia"
            write_tcia_manifest(header, missing_uids, missing_tcia)
            subprocess.run(
                [str(nbia_cli), "--cli", "-i", str(missing_tcia), "-d", str(raw_dicom_root.parent), "-f"],
                check=True,
            )
            post_complete = scan_local_complete_series(raw_dicom_root, expected_by_uid)
            downloaded_now = sorted(post_complete - already_complete)
            for uid in missing_uids:
                if uid not in post_complete:
                    failures.append({"series_uid": uid, "patient_id": expected_by_uid[uid]["PatientID"], "error": "incomplete_after_nbia_cli"})
        else:
            print(f"Downloading {len(missing_uids)} missing CT series from TCIA REST API ({download_workers} workers)...")
            with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
                future_map = {
                    pool.submit(_download_one_series_rest, expected_by_uid[uid], raw_dicom_root): uid
                    for uid in missing_uids
                }
                for idx, fut in enumerate(as_completed(future_map), 1):
                    uid, ok, err = fut.result()
                    pid = expected_by_uid[uid]["PatientID"]
                    if ok:
                        downloaded_now.append(uid)
                        print(f"  [{idx}/{len(missing_uids)}] OK   {pid} ({uid[-12:]})")
                    else:
                        failures.append({"series_uid": uid, "patient_id": pid, "error": err})
                        print(f"  [{idx}/{len(missing_uids)}] FAIL {pid} ({uid[-12:]}): {err}")

            shutil.rmtree(raw_dicom_root / ".downloading", ignore_errors=True)

    summary = {
        "selected_patients": len(selected_patients),
        "selected_series": len(selected_uids),
        "expected_total_images": int(sel_df["Image Count"].sum()),
        "expected_total_gb": round(float(sel_df["File Size"].sum()) / 1e9, 3),
        "xml_files_available": xml_count,
        "already_complete_local_series": len(already_complete),
        "missing_before_download_series": len(missing_uids),
        "downloaded_now_series": len(downloaded_now),
        "failed_download_series": len(failures),
        "skip_download": bool(skip_download),
        "use_local_only": bool(use_local_only),
        "local_filter_report": local_filter_report,
        "tcia_manifest": str(manifest_out),
        "series_metadata_csv": str(metadata_out),
        "failures": failures,
    }
    (out_dir / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(
            f"{len(failures)} series failed to download from TCIA; re-run the same command to resume."
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--raw-dicom", type=Path, default=ROOT / "data/raw/LIDC-IDRI/lidc_idri")
    ap.add_argument("--raw-xml", type=Path, default=ROOT / "data/raw/LIDC-XML")
    ap.add_argument("--digest", type=Path, default=DEFAULT_DIGEST)
    ap.add_argument("--full-tcia", type=Path, default=DEFAULT_FULL_TCIA)
    ap.add_argument("--xml-zip", type=Path, default=DEFAULT_XML_ZIP)
    ap.add_argument("--n-patients", type=int, default=100, help="Number of CT patients to select (1..1010).")
    ap.add_argument("--all-patients", action="store_true", help="Select all 1,010 CT patients in LIDC-IDRI.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-download", action="store_true", help="Select cohort and check disk without network download.")
    ap.add_argument("--use-local-only", action="store_true", help="Discover and filter only valid LIDC-IDRI lung CT series already present in --raw-dicom (implies --skip-download).")
    ap.add_argument("--backend", choices=("rest", "nbia-cli"), default="rest")
    ap.add_argument("--nbia-cli", type=Path, default=None)
    ap.add_argument("--download-workers", type=int, default=4)
    args = ap.parse_args(argv)

    summary = prepare_and_download_cohort(
        out_dir=args.out_dir,
        raw_dicom_root=args.raw_dicom,
        raw_xml_dir=args.raw_xml,
        digest_path=args.digest,
        full_tcia_path=args.full_tcia,
        xml_zip_path=args.xml_zip,
        n_patients=None if args.all_patients else args.n_patients,
        seed=args.seed,
        skip_download=args.skip_download,
        use_local_only=args.use_local_only,
        backend=args.backend,
        nbia_cli=args.nbia_cli,
        download_workers=args.download_workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

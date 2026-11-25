"""Backward-compatible entry point for the canonical-manifest LIDC exporter.

All input paths are explicit CLI arguments; the exporter requires a verified
full-cohort manifest and refuses output outside a dedicated staging root.
"""

from lidc_nifti_exporter import main


if __name__ == "__main__":
    main()

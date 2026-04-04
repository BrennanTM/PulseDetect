# SPDX-License-Identifier: MIT
"""Main pipeline orchestrator: load EDFs -> detect -> cluster -> classify -> export."""

import logging
import sys
from pathlib import Path
from typing import Optional

from .io import load_multi_edf

try:
    from pulse_labeling_qc import generate_pulse_labeling_qc_detailed
except ImportError:
    generate_pulse_labeling_qc_detailed = None

from .detect import detect_pulses_dc
from .cluster import (
    cluster_into_blocks,
    gap_first_split,
    classify_block_types,
    assign_block_ids,
)
from .export import blocks_to_dataframe, pulses_to_dataframe

logger = logging.getLogger("pulse_detector")


def detect_session(
    edf_dir: Path,
    subject: Optional[str] = None,
    dc_channel: Optional[str] = None,
    generate_plots: bool = True,
    output_dir: Optional[Path] = None,
) -> Path:
    """
    End-to-end detection pipeline: load EDFs -> detect -> cluster -> classify -> export.

    Returns:
        Path to the output directory.
    """

    edf_dir = Path(edf_dir)
    if not edf_dir.is_dir():
        raise FileNotFoundError(f"EDF directory not found: {edf_dir}")

    # --- Auto-detect subject ID ---
    if subject is None:
        subject = edf_dir.name
        if subject.lower() in ("edf", "edfs", "raw", "data"):
            subject = edf_dir.parent.name
    logger.info(f"Subject: {subject}")

    # --- Output directory ---
    if output_dir is None:
        output_dir = edf_dir.parent / f"{subject}_detected"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load EDF data ---
    edf_files = sorted(edf_dir.glob("*.edf")) + sorted(edf_dir.glob("*.EDF"))
    if not edf_files:
        raise FileNotFoundError(f"No EDF files found in {edf_dir}")
    logger.info(f"Loading {len(edf_files)} EDF files...")
    raw = load_multi_edf(edf_files)
    sfreq = raw.info["sfreq"]
    logger.info(
        f"  Loaded: {raw.n_times} samples, {sfreq:.1f} Hz, "
        f"{raw.n_times / sfreq / 60:.1f} min"
    )

    # --- Detect pulses ---
    pulses, used_dc = detect_pulses_dc(raw, dc_channel=dc_channel)
    logger.info(f"  {len(pulses)} pulses detected on {used_dc}")

    if len(pulses) == 0:
        logger.error("No pulses detected -- cannot proceed")
        sys.exit(1)

    # --- Cluster -> split -> merge -> classify -> assign IDs ---
    coarse = cluster_into_blocks(pulses, sfreq)
    blocks = gap_first_split(coarse, sfreq)
    classify_block_types(blocks)
    assign_block_ids(blocks)

    # Summary
    type_counts: dict = {}
    for b in blocks:
        type_counts[b.type] = type_counts.get(b.type, 0) + 1
    logger.info(f"  {len(blocks)} blocks detected: {type_counts}")

    flagged = [b for b in blocks if b.flags]
    if flagged:
        logger.info(f"  {len(flagged)} blocks have flags for review:")
        for b in flagged:
            logger.info(f"    {b.block_id}: {b.flags}")

    # --- Export CSVs ---
    blocks_df = blocks_to_dataframe(blocks)
    pulses_df = pulses_to_dataframe(blocks)

    blocks_csv = output_dir / f"{subject}_detected_blocks.csv"
    pulses_csv = output_dir / f"{subject}_detected_pulses.csv"

    blocks_df.to_csv(blocks_csv, index=False)
    pulses_df.to_csv(pulses_csv, index=False)

    logger.info(f"  Blocks CSV: {blocks_csv}")
    logger.info(f"  Pulses CSV: {pulses_csv}  ({len(pulses_df)} pulses)")

    # --- QC plots (optional) ---
    if generate_plots:
        if generate_pulse_labeling_qc_detailed is None:
            logger.warning("  QC plot module not available -- skipping plots")
        else:
            qc_dir = output_dir / "qc_plots"
            logger.info(f"  Generating QC plots in {qc_dir}...")
            try:
                generated = generate_pulse_labeling_qc_detailed(
                    raw=raw,
                    blocks_csv_path=str(blocks_csv),
                    pulses_csv_path=str(pulses_csv),
                    output_dir=str(qc_dir),
                    dc_channel=used_dc,
                )
                logger.info(f"  Generated {len(generated)} QC plots")
            except Exception as e:
                logger.error(f"  QC plot generation failed: {e}")

    logger.info(f"Done. Output: {output_dir}")
    return output_dir

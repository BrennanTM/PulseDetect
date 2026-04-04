# SPDX-License-Identifier: MIT
"""MAT/HDF5 file loading for the detection pipeline.

Reads TrialAlignedMat1 from Continuous_Analog_Chan_1.mat, groups trials
into blocks using burst_freq (SPES vs TBS) and block_trial_num resets,
and exports the same CSV schema as the EDF pipeline — with empty columns
for manual labeling.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import numpy as np

from .constants import DetectedBlock

logger = logging.getLogger("pulse_detector")

# ---- HDF5 key name variants --------------------------------------------------
_SFREQ_KEYS = ["samplingRate", "FS"]
_TIME_KEYS = ["TimeStampsAdj", "TIMEFullRec"]

# ---- TrialAlignedMat1 row indices --------------------------------------------
_ROW_ONSET = 1            # onset time (s) — NaN for TBS
_ROW_OFFSET = 2           # offset time (s)
_ROW_BLOCK_TRIAL_NUM = 3  # 1-based within-block trial index
_ROW_BURST_FREQ = 15      # 0 = SPES, 10 = TBS

# ---- Block grouping thresholds ----------------------------------------------
_SPES_GAP = 120.0   # seconds — gap between consecutive SPES trials to split
_TBS_GAP = 100.0     # seconds — gap between TBS trains to split sessions
_MIN_BLOCK_TRIALS = 3  # minimum trials to be a "real" CCEP block


# ---------------------------------------------------------------------------
# MAT reading
# ---------------------------------------------------------------------------

def _read_scalar(f: h5py.File, key_variants: List[str]) -> float:
    """Read a scalar value, trying multiple key names."""
    for key in key_variants:
        if key in f:
            val = f[key]
            if val.ndim == 2:
                return float(val[0, 0])
            elif val.ndim == 0:
                return float(val[()])
            else:
                return float(val[0])
    raise KeyError(f"None of {key_variants} found in MAT file")


def load_mat_trials(mat_path: str) -> Tuple[List[dict], float]:
    """
    Read TrialAlignedMat1 and return (trial_records, sfreq).

    Each record is a dict with keys:
        onset_sec, offset_sec, block_trial_num, burst_freq, global_idx
    """
    mat_path = Path(mat_path)
    logger.info(f"Reading {mat_path.name}...")

    with h5py.File(str(mat_path), "r") as f:
        sfreq = _read_scalar(f, _SFREQ_KEYS)
        logger.info(f"  Sampling rate: {sfreq} Hz")

        tam = f["TrialAlignedMat1"][:]
        n_rows, n_trials = tam.shape
        logger.info(f"  TrialAlignedMat1: {n_rows} rows x {n_trials} trials")

        records = []
        for i in range(n_trials):
            records.append(
                {
                    "onset_sec": tam[_ROW_ONSET, i],
                    "offset_sec": tam[_ROW_OFFSET, i],
                    "block_trial_num": int(tam[_ROW_BLOCK_TRIAL_NUM, i]),
                    "burst_freq": tam[_ROW_BURST_FREQ, i],
                    "global_idx": i,
                }
            )

    spes = [r for r in records if r["burst_freq"] == 0]
    tbs = [r for r in records if r["burst_freq"] == 10]
    logger.info(f"  SPES trials: {len(spes)}, TBS trains: {len(tbs)}")

    nan_onsets = sum(1 for r in records if np.isnan(r["onset_sec"]))
    if nan_onsets > 0:
        logger.info(f"  {nan_onsets} trials have NaN onset (expected for TBS)")

    return records, sfreq


# ---------------------------------------------------------------------------
# Trial grouping
# ---------------------------------------------------------------------------

def _group_spes_blocks(spes_records: List[dict]) -> List[List[dict]]:
    """Group SPES trials into blocks by block_trial_num reset + time gaps."""
    if not spes_records:
        return []

    groups: List[List[dict]] = []
    current = [spes_records[0]]

    for i in range(1, len(spes_records)):
        is_new = spes_records[i]["block_trial_num"] == 1

        prev_time = spes_records[i - 1]["offset_sec"]
        curr_time = spes_records[i]["onset_sec"]
        if not np.isnan(prev_time) and not np.isnan(curr_time):
            if curr_time - prev_time > _SPES_GAP:
                is_new = True

        if is_new:
            groups.append(current)
            current = [spes_records[i]]
        else:
            current.append(spes_records[i])
    groups.append(current)

    return groups


def _group_tbs_sessions(tbs_records: List[dict]) -> List[List[dict]]:
    """Group TBS train records into sessions by large time gaps."""
    if not tbs_records:
        return []

    sessions: List[List[dict]] = []
    current = [tbs_records[0]]

    for i in range(1, len(tbs_records)):
        prev_offset = tbs_records[i - 1]["offset_sec"]
        curr_offset = tbs_records[i]["offset_sec"]

        if curr_offset - prev_offset > _TBS_GAP:
            sessions.append(current)
            current = [tbs_records[i]]
        else:
            current.append(tbs_records[i])
    sessions.append(current)

    return sessions


# ---------------------------------------------------------------------------
# Build DetectedBlock objects from MAT trial records
# ---------------------------------------------------------------------------

def build_blocks_from_mat(
    records: List[dict], sfreq: float
) -> List[DetectedBlock]:
    """
    Build DetectedBlock objects directly from MAT trial records.

    Uses burst_freq to discriminate SPES (CCEP) vs TBS — no YAML needed.
    Leaves phase_name / intensity / stim_site empty for manual labeling.
    """
    spes = [r for r in records if r["burst_freq"] == 0]
    tbs = [r for r in records if r["burst_freq"] == 10]

    blocks: List[DetectedBlock] = []

    # --- SPES (CCEP) blocks --------------------------------------------------
    spes_groups = _group_spes_blocks(spes)
    logger.info(f"  {len(spes_groups)} SPES block groups")

    for group in spes_groups:
        onsets = [r["onset_sec"] for r in group if not np.isnan(r["onset_sec"])]
        if not onsets:
            logger.warning(
                f"  Block with {len(group)} trials: all onsets NaN, skipping"
            )
            continue

        pulse_indices = np.array([int(o * sfreq) for o in onsets])
        median_ipi = (
            float(np.median(np.diff(onsets))) if len(onsets) > 1 else 0.0
        )

        flags = ["Source:MAT"]
        if len(group) < _MIN_BLOCK_TRIALS:
            flags.append(f"Small_Block_{len(group)}_trials")

        blocks.append(
            DetectedBlock(
                start_sample=int(pulse_indices[0]),
                end_sample=int(pulse_indices[-1]),
                pulse_count=len(group),
                pulse_indices=pulse_indices,
                sfreq=sfreq,
                median_ipi=median_ipi,
                type="CCEP",
                confidence=1.0 if len(group) >= _MIN_BLOCK_TRIALS else 0.3,
                flags=flags,
            )
        )

    # --- TBS sessions --------------------------------------------------------
    tbs_sessions = _group_tbs_sessions(tbs)
    logger.info(f"  {len(tbs_sessions)} TBS sessions")

    for session in tbs_sessions:
        offsets = np.array([r["offset_sec"] for r in session])

        # Use offsets as pulse positions (onsets are NaN for TBS)
        pulse_indices = np.array([int(o * sfreq) for o in offsets])

        # Estimate start: first offset minus typical burst duration (126 ms)
        est_start = offsets[0] - 0.126
        start_sample = max(0, int(est_start * sfreq))

        median_ipi = (
            float(np.median(np.diff(offsets))) if len(offsets) > 1 else 0.0
        )

        blocks.append(
            DetectedBlock(
                start_sample=start_sample,
                end_sample=int(pulse_indices[-1]),
                pulse_count=len(session),
                pulse_indices=pulse_indices,
                sfreq=sfreq,
                median_ipi=median_ipi,
                type="iTBS",
                confidence=1.0,
                flags=["Source:MAT"],
            )
        )

    # Sort by start time and assign sequential indices
    blocks.sort(key=lambda b: b.start_sample)
    for i, b in enumerate(blocks):
        b.block_idx = i

    logger.info(f"  Built {len(blocks)} blocks total")
    return blocks


# ---------------------------------------------------------------------------
# Session-level pipeline (mirrors detect_session for EDFs)
# ---------------------------------------------------------------------------

def detect_session_mat(
    mat_dir: Path,
    subject: Optional[str] = None,
    generate_plots: bool = False,
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Detection pipeline for MAT/HDF5 data.

    Args:
        mat_dir:  Path to subject's MAT directory.
        subject:  Subject ID (auto-detected from directory name if omitted).
        generate_plots: Whether to attempt QC plots (requires bipolar data).
        output_dir: Output directory (default: {subject}_detected/).

    Returns:
        Path to the output directory.
    """
    mat_dir = Path(mat_dir)
    if not mat_dir.is_dir():
        raise FileNotFoundError(f"MAT directory not found: {mat_dir}")

    # --- Auto-detect subject ID ---
    if subject is None:
        subject = mat_dir.name
    logger.info(f"Subject: {subject}")

    # --- Output directory ---
    if output_dir is None:
        output_dir = mat_dir.parent / f"{subject}_detected"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Find and read MAT file ---
    analog_path = mat_dir / "Continuous_Analog_Chan_1.mat"
    if not analog_path.exists():
        raise FileNotFoundError(f"Analog file not found: {analog_path}")

    records, sfreq = load_mat_trials(str(analog_path))

    # --- Build blocks ---
    blocks = build_blocks_from_mat(records, sfreq)

    # --- Assign sequential IDs ---
    from .cluster import assign_block_ids

    assign_block_ids(blocks)

    # --- Summary ---
    type_counts: dict = {}
    for b in blocks:
        type_counts[b.type] = type_counts.get(b.type, 0) + 1
    logger.info(f"  {len(blocks)} blocks: {type_counts}")

    flagged = [b for b in blocks if len(b.flags) > 1]  # Source:MAT is always present
    if flagged:
        logger.info(f"  {len(flagged)} blocks have extra flags:")
        for b in flagged:
            logger.info(f"    {b.block_id}: {b.flags}")

    # --- Export CSVs ---
    from .export import blocks_to_dataframe, pulses_to_dataframe

    blocks_df = blocks_to_dataframe(blocks)
    pulses_df = pulses_to_dataframe(blocks)

    blocks_csv = output_dir / f"{subject}_detected_blocks.csv"
    pulses_csv = output_dir / f"{subject}_detected_pulses.csv"

    blocks_df.to_csv(blocks_csv, index=False)
    pulses_df.to_csv(pulses_csv, index=False)

    logger.info(f"  Blocks CSV: {blocks_csv}")
    logger.info(f"  Pulses CSV: {pulses_csv}  ({len(pulses_df)} pulses)")

    # --- QC plots (optional — needs bipolar data as proxy signal) ---
    if generate_plots:
        _generate_mgh_qc_plots(
            mat_dir, blocks_csv, pulses_csv, output_dir, sfreq
        )
    else:
        logger.info(
            "  QC plots skipped (MAT data has no DC channel; "
            "use --plots to load bipolar data as proxy)"
        )

    logger.info(f"Done. Output: {output_dir}")
    return output_dir


def _generate_mgh_qc_plots(
    mat_dir: Path,
    blocks_csv: Path,
    pulses_csv: Path,
    output_dir: Path,
    sfreq: float,
) -> None:
    """Generate QC plots using first bipolar channel as proxy signal."""

    try:
        from pulse_labeling_qc import generate_pulse_labeling_qc_detailed
    except ImportError:
        logger.warning("  QC plot module not available -- skipping plots")
        return

    bipolar_files = list(mat_dir.glob("ContinuousBipolarData_Sess1*.mat"))
    if not bipolar_files:
        logger.warning("  No bipolar data found — skipping QC plots")
        return

    try:
        import mne

        logger.info(f"  Loading bipolar proxy from {bipolar_files[0].name}...")
        with h5py.File(str(bipolar_files[0]), "r") as f:
            bipolar = f["Bipolari"]
            # Load first channel only as proxy signal
            if bipolar.shape[0] > bipolar.shape[1]:
                # (n_samples, n_channels) — HDF5 layout
                data = bipolar[:, 0:1].T.astype(np.float64)
            else:
                # (n_channels, n_samples)
                data = bipolar[0:1, :].astype(np.float64)

        info = mne.create_info(
            ["bipolar_proxy"], sfreq=sfreq, ch_types="seeg"
        )
        raw = mne.io.RawArray(data, info, verbose=False)

        qc_dir = output_dir / "qc_plots"
        logger.info(f"  Generating QC plots in {qc_dir}...")
        generated = generate_pulse_labeling_qc_detailed(
            raw=raw,
            blocks_csv_path=str(blocks_csv),
            pulses_csv_path=str(pulses_csv),
            output_dir=str(qc_dir),
            dc_channel="bipolar_proxy",
        )
        logger.info(f"  Generated {len(generated)} QC plots")
    except Exception as e:
        logger.error(f"  QC plot generation failed: {e}")

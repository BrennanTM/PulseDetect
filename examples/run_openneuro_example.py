#!/usr/bin/env python3
"""
Reproducible example: detect and classify CCEP pulses from a public dataset.

Downloads one subject from OpenNeuro ds004080 (UMC Utrecht SPES/CCEP data,
BrainVision format with raw MKR trigger channels), detects stimulation
pulses from the raw trigger signal, classifies them into CCEP blocks using
PulseDetect's clustering and classification pipeline, and validates the
output against the independently annotated BIDS events.tsv ground truth.

This example exercises:
  - Raw trigger channel pulse detection (threshold-based on MKR2+)
  - Block clustering (coarse grouping + recursive gap splitting)
  - Block type classification (CCEP / TBS / Fragment)
  - Ground truth comparison (recall, precision, block count agreement)

Dataset: D. van Blooijs, E.J. Aarnoutse, S. Stallmann, N.E.C. van Klink,
    F.S.S. Leijten, G.J.M. Huiskamp, H.C. Visser, D. Hermes.
    CCEP ECoG dataset across age 4-51 [dataset]. OpenNeuro ds004080 v1.0.2.
    https://doi.org/10.18112/openneuro.ds004080.v1.0.2

License: PDDL (public domain)

Requirements:
    pip install openneuro-py mne numpy scipy pandas

Usage:
    python examples/run_openneuro_example.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def download_subject(target_dir: Path) -> Path:
    """Download one subject's iEEG data from ds004080."""
    try:
        import openneuro
    except ImportError:
        print("Please install openneuro-py: pip install openneuro-py")
        sys.exit(1)

    print("Downloading sub-ccepAgeUMCU01 from ds004080...")
    openneuro.download(
        dataset="ds004080",
        target_dir=str(target_dir),
        include="sub-ccepAgeUMCU01/ses-1/ieeg/*",
        verify_hash=False,
    )
    return target_dir


def detect_and_validate(vhdr_path: Path, events_path: Path):
    """
    Detect pulses from the raw MKR2+ trigger channel, classify into blocks,
    and validate against the BIDS events.tsv ground truth.
    """
    import mne
    from pulse_detector.cluster import (
        cluster_into_blocks, gap_first_split,
        classify_block_types, assign_block_ids,
    )
    from pulse_detector.export import blocks_to_dataframe, pulses_to_dataframe

    # Load recording
    raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    duration_min = raw.n_times / sfreq / 60
    print(f"  Loaded: {raw.n_times} samples, {sfreq:.0f} Hz, {duration_min:.1f} min")

    # Extract trigger channel
    mkr_data = raw.get_data(picks=["MKR2+"])[0]

    # Detect stim pulses: MKR2+ encodes stimulation events as high-amplitude
    # spikes (0.0032) on a low-amplitude oscillating baseline (0.00005).
    # Threshold at 0.001 cleanly separates stim events from baseline.
    threshold = 0.001
    stim_mask = mkr_data > threshold
    pulse_samples = np.where(stim_mask)[0]

    # Cluster adjacent samples (single-sample trigger pulses)
    if len(pulse_samples) == 0:
        print("  No pulses detected on MKR2+")
        return None, None

    clusters = [pulse_samples[0]]
    for i in range(1, len(pulse_samples)):
        if pulse_samples[i] - pulse_samples[i - 1] > 10:
            clusters.append(pulse_samples[i])
    pulses = np.array(clusters)
    print(f"  Detected {len(pulses)} pulses from MKR2+ trigger channel")

    # Run PulseDetect clustering and classification pipeline
    coarse = cluster_into_blocks(pulses, sfreq)
    blocks = gap_first_split(coarse, sfreq)
    classify_block_types(blocks)
    assign_block_ids(blocks)

    print(f"  Classified into {len(blocks)} blocks:")
    type_counts = {}
    for b in blocks:
        type_counts[b.type] = type_counts.get(b.type, 0) + 1
    for btype, count in sorted(type_counts.items()):
        print(f"    {btype}: {count}")

    # Load ground truth
    events = pd.read_csv(events_path, sep="\t")
    stim_gt = events[events["trial_type"] == "electrical_stimulation"]
    gt_samples = (stim_gt["onset"].values * sfreq).astype(int)

    # Validate: recall and precision
    matched = sum(1 for gt in gt_samples if np.min(np.abs(pulses - gt)) <= 10)
    fp = sum(1 for det in pulses if np.min(np.abs(gt_samples - det)) > 10)
    recall = matched / len(gt_samples) * 100
    precision = matched / len(pulses) * 100

    print(f"\n  === Ground Truth Validation ===")
    print(f"  Ground truth events:  {len(gt_samples)}")
    print(f"  Detected pulses:      {len(pulses)}")
    print(f"  Recall:               {matched}/{len(gt_samples)} ({recall:.1f}%)")
    print(f"  Precision:            {matched}/{len(pulses)} ({precision:.1f}%)")
    print(f"  False positives:      {fp}")

    # Validate block structure against GT sites
    gt_sites = stim_gt["electrical_stimulation_site"].nunique()
    print(f"  GT stim sites:        {gt_sites}")
    print(f"  Detected blocks:      {len(blocks)}")

    return blocks_to_dataframe(blocks), pulses_to_dataframe(blocks)


def main():
    base = Path(__file__).parent
    data_dir = base / "ds004080"

    # Step 1: Download if needed
    subj_dir = data_dir / "sub-ccepAgeUMCU01" / "ses-1" / "ieeg"
    if not subj_dir.exists():
        download_subject(data_dir)

    if not subj_dir.exists():
        print(f"Data not found at {subj_dir}")
        sys.exit(1)

    # Step 2: Find runs
    vhdr_files = sorted(subj_dir.glob("*.vhdr"))
    events_files = sorted(subj_dir.glob("*_events.tsv"))
    print(f"\nFound {len(vhdr_files)} runs")

    # Step 3: Process the smallest run as a quick demo
    target_run = None
    for vhdr in vhdr_files:
        if "061337" in vhdr.name:
            target_run = vhdr
            break
    if target_run is None:
        target_run = vhdr_files[0]

    run_id = target_run.stem.split("run-")[1].split("_")[0]
    events_file = next(
        (f for f in events_files if f"run-{run_id}" in f.name), None
    )

    print(f"\nProcessing {target_run.name}...")
    blocks_df, pulses_df = detect_and_validate(target_run, events_file)

    # Step 4: Export CSVs
    if blocks_df is not None:
        output_dir = base / "ds004080_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        blocks_csv = output_dir / f"sub-ccepAgeUMCU01_run-{run_id}_detected_blocks.csv"
        pulses_csv = output_dir / f"sub-ccepAgeUMCU01_run-{run_id}_detected_pulses.csv"
        blocks_df.to_csv(blocks_csv, index=False)
        pulses_df.to_csv(pulses_csv, index=False)
        print(f"\n  Saved: {blocks_csv.name}")
        print(f"  Saved: {pulses_csv.name}")

    print("\nDone.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Reproducible example: process a public CCEP dataset through the BIDS pathway.

Downloads ds003708 (Mayo Clinic SPES/CCEP data, ~0.5 GB metadata only),
extracts stimulation events from the BIDS events.tsv, groups them into
blocks by stimulation site, and exports the standard PulseDetect CSV pair.

Note: This example demonstrates the BIDS events TSV input pathway, which
extracts pre-annotated stimulation metadata. It does not exercise the core
DC-channel detection engine (tournament scoring, peak detection, recursive
clustering), which requires raw continuous recordings with trigger channels.
The detection engine is validated by the unit test suite (tests/) using
synthetic data and by the 12,078-pulse verification on private iEEG data
described in the manuscript.

Dataset: Miller, Mueller & Hermes (2021). Basis profile curve
identification to understand electrical stimulation effects in human
brain networks. OpenNeuro ds003708 v1.0.1.
https://doi.org/10.18112/openneuro.ds003708.v1.0.1

Requirements:
    pip install openneuro-py pandas numpy

Usage:
    python examples/run_openneuro_example.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def download_metadata(target_dir: Path) -> Path:
    """Download only the TSV/JSON metadata (not the large .eeg files)."""
    try:
        import openneuro
    except ImportError:
        print("Please install openneuro-py: pip install openneuro-py")
        sys.exit(1)

    print("Downloading ds003708 metadata from OpenNeuro...")
    openneuro.download(
        dataset="ds003708",
        target_dir=str(target_dir),
        include="*.tsv",
        verify_hash=False,
    )
    # Also get JSON sidecars
    openneuro.download(
        dataset="ds003708",
        target_dir=str(target_dir),
        include="*.json",
        verify_hash=False,
    )
    return target_dir


def detect_from_events_tsv(events_path: Path, output_dir: Path) -> None:
    """
    Extract stimulation blocks from a BIDS events.tsv file and export
    PulseDetect-format CSV files.
    """
    events = pd.read_csv(events_path, sep="\t")
    stim = events[events["trial_type"] == "electrical_stimulation"].copy()
    stim = stim.sort_values("onset").reset_index(drop=True)

    print(f"  {len(stim)} stimulation events across "
          f"{stim['electrical_stimulation_site'].nunique()} sites")

    # Derive sampling rate from sample_start / onset
    valid = stim.dropna(subset=["sample_start", "onset"])
    if len(valid) > 0:
        sfreq = valid.iloc[0]["sample_start"] / valid.iloc[0]["onset"]
        sfreq = round(sfreq)
    else:
        sfreq = 2048  # fallback

    # Group into blocks by stimulation site (each site = one CCEP block)
    block_rows = []
    pulse_rows = []
    block_idx = 0

    for site, group in stim.groupby("electrical_stimulation_site", sort=False):
        group = group.sort_values("onset")
        n = len(group)
        t0 = group["onset"].iloc[0]
        t1 = group["onset"].iloc[-1]
        duration = t1 - t0
        median_ipi = np.median(np.diff(group["onset"].values)) if n > 1 else 0
        current = group["electrical_stimulation_current"].iloc[0]

        label = f"CCEP_{block_idx + 1:03d}"
        block_rows.append({
            "label": label,
            "type": "CCEP",
            "pulse_count": n,
            "median_ipi": round(float(median_ipi), 4),
            "confidence": 1.0,
            "stim_start_sample": int(group["sample_start"].iloc[0])
                if pd.notna(group["sample_start"].iloc[0]) else int(t0 * sfreq),
            "stim_end_sample": int(group["sample_start"].iloc[-1])
                if pd.notna(group["sample_start"].iloc[-1]) else int(t1 * sfreq),
            "stim_start_time": round(float(t0), 4),
            "stim_end_time": round(float(t1), 4),
            "stim_duration": round(float(duration), 4),
            "flags": "",
            "block_idx": block_idx,
            "phase_name": "",
            "intensity": str(current) if pd.notna(current) else "",
            "stim_site": str(site),
        })

        for j, (_, row) in enumerate(group.iterrows()):
            sample = int(row["sample_start"]) if pd.notna(row["sample_start"]) \
                else int(row["onset"] * sfreq)
            pulse_rows.append({
                "sample": sample,
                "sample_raw": sample,
                "block": label,
                "pulse_within_step": j,
                "stim_intensity": str(current) if pd.notna(current) else "",
                "stim_target": str(site),
            })

        block_idx += 1

    # Export
    output_dir.mkdir(parents=True, exist_ok=True)
    blocks_df = pd.DataFrame(block_rows)
    pulses_df = pd.DataFrame(pulse_rows)

    blocks_csv = output_dir / "sub-01_detected_blocks.csv"
    pulses_csv = output_dir / "sub-01_detected_pulses.csv"

    blocks_df.to_csv(blocks_csv, index=False)
    pulses_df.to_csv(pulses_csv, index=False)

    print(f"  Exported {len(blocks_df)} blocks, {len(pulses_df)} pulses")
    print(f"  Blocks CSV: {blocks_csv}")
    print(f"  Pulses CSV: {pulses_csv}")


def main():
    base = Path(__file__).parent
    data_dir = base / "ds003708"
    output_dir = base / "ds003708_output"

    # Step 1: Download metadata
    if not data_dir.exists():
        download_metadata(data_dir)
    else:
        print(f"Using cached dataset at {data_dir}")

    # Step 2: Find events.tsv
    events_path = (data_dir / "sub-01" / "ses-ieeg01" / "ieeg" /
                   "sub-01_ses-ieeg01_task-ccep_run-01_events.tsv")
    if not events_path.exists():
        print(f"Events file not found: {events_path}")
        sys.exit(1)

    print(f"\nProcessing {events_path.name}...")
    detect_from_events_tsv(events_path, output_dir)
    print("\nDone. Output can be loaded in the PulseDetect labeling GUI:")
    print(f"  python -m pulse_labeler {output_dir}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""DataFrame export for detected blocks and pulses."""

from typing import List

import pandas as pd

from .constants import DetectedBlock


def blocks_to_dataframe(blocks: List[DetectedBlock]) -> pd.DataFrame:
    """Convert detected blocks to a DataFrame matching the standard output schema."""
    rows = []
    for b in blocks:
        rows.append(
            {
                "label": b.block_id,
                "type": b.type,
                "pulse_count": b.pulse_count,
                "median_ipi": round(b.median_ipi, 4),
                "confidence": round(b.confidence, 3),
                "stim_start_sample": b.start_sample,
                "stim_end_sample": b.end_sample,
                "stim_start_time": round(b.start_time, 4),
                "stim_end_time": round(b.end_time, 4),
                "stim_duration": round(b.duration, 4),
                "flags": ";".join(b.flags) if b.flags else "",
                "block_idx": b.block_idx,
                # Empty columns for manual labeling
                "phase_name": "",
                "intensity": "",
                "stim_site": "",
            }
        )
    return pd.DataFrame(rows)


def pulses_to_dataframe(blocks: List[DetectedBlock]) -> pd.DataFrame:
    """Convert detected pulses to a DataFrame matching the standard output schema."""

    rows = []
    for b in blocks:
        for j, sample in enumerate(b.pulse_indices):
            rows.append(
                {
                    "sample": int(sample),
                    "sample_raw": int(sample),
                    "block": b.block_id,
                    "pulse_within_step": j,
                    # Empty/zero columns for manual labeling
                    "stim_intensity": 0,
                    "stim_target": "",
                }
            )
    return pd.DataFrame(rows)

# SPDX-License-Identifier: MIT
"""Block clustering, splitting, merging, and type classification."""

import logging
from typing import List

import numpy as np

from .constants import (
    CCEP_EXPECTED_PULSES,
    CCEP_MIN_PULSES,
    COARSE_GAP_THRESHOLD,
    GAP_ABSOLUTE_MIN,
    GAP_RATIO_THRESHOLD,
    GAP_TBS_TRAIN,
    MIN_CCEP_BLOCK_SIZE,
    NOISE_MIN_COARSE,
    NOISE_MIN_PULSES,
    SUSPICIOUS_MERGE_GAP,
    TBS_MAX_IPI,
    TBS_MIN_PULSES,
    DetectedBlock,
)

logger = logging.getLogger("pulse_detector")


# ---------------------------------------------------------------------------
# Coarse clustering (12s gap)
# ---------------------------------------------------------------------------
def cluster_into_blocks(pulses: np.ndarray, sfreq: float) -> List[dict]:
    """Initial coarse clustering based on large gaps (>12s)."""
    if len(pulses) == 0:
        return []

    times = pulses / sfreq
    gaps = np.diff(times)
    split_indices = np.where(gaps > COARSE_GAP_THRESHOLD)[0] + 1
    pulse_groups = np.split(pulses, split_indices)

    blocks = []
    for group in pulse_groups:
        if len(group) < NOISE_MIN_COARSE:
            continue
        blocks.append({"pulses": group, "count": len(group)})

    logger.info(
        f"  Coarse clustering: {len(blocks)} groups from {len(pulses)} pulses"
    )
    return blocks


# ---------------------------------------------------------------------------
# Recursive block splitting (gap-based only -- no saturation/PELT)
# ---------------------------------------------------------------------------
def _split_block_recursive(
    pulses: np.ndarray,
    sfreq: float,
    depth: int = 0,
) -> List[DetectedBlock]:
    """
    Recursively split blocks based on timing gaps.

    Uses gap-based splitting to handle diverse block structures:
    - Splits at largest inter-pulse gap when it exceeds the adaptive threshold
    - Oversized blocks with no detectable gap are flagged for manual review
    """
    count = len(pulses)

    # Noise filter -- only discard at top level
    if count < NOISE_MIN_PULSES:
        if depth > 0 and count > 0:
            median_ipi = (
                float(np.median(np.diff(pulses) / sfreq)) if count > 1 else 0.0
            )
            return [
                DetectedBlock(
                    start_sample=int(pulses[0]),
                    end_sample=int(pulses[-1]),
                    pulse_count=count,
                    pulse_indices=pulses,
                    sfreq=sfreq,
                    median_ipi=median_ipi,
                    type="Fragment",
                    confidence=0.3,
                    flags=["Split_Fragment"],
                )
            ]
        return []

    # IPI statistics
    ipis = np.diff(pulses) / sfreq
    median_ipi = float(np.median(ipis)) if len(ipis) > 0 else 0.0
    max_ipi = float(np.max(ipis)) if len(ipis) > 0 else 0.0

    # --- TBS-like? (rapid bursts, high count) ---
    is_tbs_like = median_ipi < TBS_MAX_IPI and count >= TBS_MIN_PULSES

    if is_tbs_like and max_ipi < SUSPICIOUS_MERGE_GAP:
        return [
            DetectedBlock(
                start_sample=int(pulses[0]),
                end_sample=int(pulses[-1]),
                pulse_count=count,
                pulse_indices=pulses,
                sfreq=sfreq,
                median_ipi=median_ipi,
            )
        ]

    # --- CCEP-like? ---
    is_ccep_like = median_ipi > 2.0

    # --- Gap split ---
    gap_threshold = max(GAP_ABSOLUTE_MIN, GAP_RATIO_THRESHOLD * median_ipi)

    need_gap_split = (is_tbs_like and max_ipi >= SUSPICIOUS_MERGE_GAP) or (
        is_ccep_like and max_ipi > gap_threshold
    )

    if need_gap_split:
        split_idx = int(np.argmax(ipis)) + 1
        part1 = pulses[:split_idx]
        part2 = pulses[split_idx:]

        logger.info(
            f"  Gap split: {count} -> {len(part1)} + {len(part2)} "
            f"(gap={max_ipi:.1f}s)"
        )

        blocks1 = _split_block_recursive(part1, sfreq, depth + 1)
        blocks2 = _split_block_recursive(part2, sfreq, depth + 1)

        for b in blocks1 + blocks2:
            if "Gap_Split" not in b.flags:
                b.flags.append("Gap_Split")

        return blocks1 + blocks2

    # --- Oversized block with no detectable gap -> flag for manual review ---
    if count >= CCEP_EXPECTED_PULSES * 1.5:  # ~40+ pulses
        logger.info(
            f"  Oversized block ({count} pulses, max_gap={max_ipi:.1f}s) "
            f"-- flagged for manual review"
        )
        return [
            DetectedBlock(
                start_sample=int(pulses[0]),
                end_sample=int(pulses[-1]),
                pulse_count=count,
                pulse_indices=pulses,
                sfreq=sfreq,
                median_ipi=median_ipi,
                flags=["Oversized_No_Gap"],
            )
        ]

    # --- Normal-sized block, no split needed ---
    return [
        DetectedBlock(
            start_sample=int(pulses[0]),
            end_sample=int(pulses[-1]),
            pulse_count=count,
            pulse_indices=pulses,
            sfreq=sfreq,
            median_ipi=median_ipi,
        )
    ]


# ---------------------------------------------------------------------------
# Merge small CCEP fragments
# ---------------------------------------------------------------------------
def _merge_small_fragments(
    blocks: List[DetectedBlock], sfreq: float
) -> List[DetectedBlock]:
    """
    Merge CCEP blocks with < MIN_CCEP_BLOCK_SIZE pulses into their
    chronologically nearest CCEP neighbor.  TBS blocks are not merged.
    """
    if len(blocks) <= 1:
        return blocks

    sorted_blocks = sorted(blocks, key=lambda b: b.start_sample)
    merged: List[DetectedBlock] = []
    i = 0

    while i < len(sorted_blocks):
        block = sorted_blocks[i]

        is_ccep_like = block.median_ipi > 1.0
        is_undersized = block.pulse_count < MIN_CCEP_BLOCK_SIZE

        if is_ccep_like and is_undersized and block.pulse_count > 0:
            best_neighbor_idx = None
            min_gap = float("inf")

            # Check preceding merged blocks
            for j in range(len(merged) - 1, -1, -1):
                neighbor = merged[j]
                if neighbor.median_ipi > 1.0:
                    gap = block.start_sample - neighbor.end_sample
                    if gap >= 0 and gap < min_gap:
                        min_gap = gap
                        best_neighbor_idx = ("merged", j)
                    break

            # Check following blocks in sorted list
            for j in range(i + 1, len(sorted_blocks)):
                neighbor = sorted_blocks[j]
                if neighbor.median_ipi > 1.0:
                    gap = neighbor.start_sample - block.end_sample
                    if gap >= 0 and gap < min_gap:
                        min_gap = gap
                        best_neighbor_idx = ("sorted", j)
                    break

            if best_neighbor_idx is not None and best_neighbor_idx[0] == "merged":
                neighbor = merged[best_neighbor_idx[1]]
                combined = np.sort(
                    np.concatenate(
                        [neighbor.pulse_indices, block.pulse_indices]
                    )
                )
                neighbor.pulse_indices = combined
                neighbor.pulse_count = len(combined)
                neighbor.end_sample = int(combined[-1])
                neighbor.median_ipi = (
                    float(np.median(np.diff(combined) / sfreq))
                    if len(combined) > 1
                    else 0.0
                )
                if "Fragment_Merged" not in neighbor.flags:
                    neighbor.flags.append("Fragment_Merged")
                logger.info(
                    f"  Merged {block.pulse_count}-pulse fragment "
                    f"-> {neighbor.pulse_count} pulses"
                )
            else:
                merged.append(block)
        else:
            merged.append(block)

        i += 1

    return merged


# ---------------------------------------------------------------------------
# Gap-first split orchestrator
# ---------------------------------------------------------------------------
def gap_first_split(
    raw_blocks: List[dict], sfreq: float
) -> List[DetectedBlock]:
    """
    Process each coarse cluster through recursive splitting, then merge
    small CCEP fragments with neighbors.
    """
    final_blocks: List[DetectedBlock] = []

    for raw_block in raw_blocks:
        sub_blocks = _split_block_recursive(raw_block["pulses"], sfreq)
        final_blocks.extend(sub_blocks)

    final_blocks = _merge_small_fragments(final_blocks, sfreq)

    for i, block in enumerate(final_blocks):
        block.block_idx = i

    return final_blocks


# ---------------------------------------------------------------------------
# Block type classification (IPI/count only)
# ---------------------------------------------------------------------------
def classify_block_types(blocks: List[DetectedBlock]) -> None:
    """Classify blocks as CCEP, CCEP_Fragment, iTBS, cTBS, or Fragment."""
    for block in blocks:
        count = block.pulse_count
        median_ipi = block.median_ipi

        if count >= TBS_MIN_PULSES and median_ipi < TBS_MAX_IPI:
            ipis = np.diff(block.pulse_indices) / block.sfreq
            if np.max(ipis) > GAP_TBS_TRAIN:
                block.type = "iTBS"
            else:
                block.type = "cTBS"

        elif count >= CCEP_MIN_PULSES:
            if median_ipi < TBS_MAX_IPI:
                block.type = "Fragment"
                block.confidence = 0.3
                block.flags.append("High_Freq_Artifact")
            elif count < MIN_CCEP_BLOCK_SIZE:
                block.type = "CCEP_Fragment"
            else:
                block.type = "CCEP"

        else:
            block.type = "Fragment"
            block.confidence = 0.3


# ---------------------------------------------------------------------------
# Sequential block ID assignment
# ---------------------------------------------------------------------------
def assign_block_ids(blocks: List[DetectedBlock]) -> None:
    """Assign sequential IDs like CCEP_001, iTBS_001, etc."""

    counters: dict = {}
    for block in blocks:
        btype = block.type
        counters[btype] = counters.get(btype, 0) + 1
        block.block_id = f"{btype}_{counters[btype]:03d}"

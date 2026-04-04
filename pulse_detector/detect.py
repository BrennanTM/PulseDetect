# SPDX-License-Identifier: MIT
"""DC channel pulse detection with tournament scoring."""

import logging
import re
from typing import Optional, Tuple

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

logger = logging.getLogger("pulse_detector")


def detect_pulses_dc(
    raw,
    dc_channel: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """
    Detect pulses from DC/trigger channels in an MNE Raw object.

    If dc_channel is specified, uses it directly (forced mode).
    Otherwise, scans all DC/DIG/TRG/MK channels via tournament scoring.

    Returns:
        (pulse_indices, channel_name)
    """
    sfreq = raw.info["sfreq"]

    # --- Forced channel mode ---
    if dc_channel is not None:
        matches = [ch for ch in raw.ch_names if dc_channel in ch]
        if not matches:
            raise ValueError(f"Channel '{dc_channel}' not found in {raw.ch_names[:10]}...")
        ch_name = matches[0]
        logger.info(f"  Forced channel: {ch_name}")
        data = raw.get_data(picks=[ch_name])[0]
        peaks = _detect_on_channel(data, sfreq)
        logger.info(f"  {len(peaks)} pulses detected on {ch_name}")
        if len(peaks) == 0:
            raise ValueError(f"No pulses detected on forced channel {ch_name}")
        return peaks, ch_name

    # --- Tournament mode ---
    dc_pattern = re.compile(r"(DC|DIG|TRG|MK|Trigger|TRIG)", re.IGNORECASE)
    candidates = [ch for ch in raw.ch_names if dc_pattern.search(ch)]

    if not candidates:
        raise ValueError("No DC/trigger channels found in recording")

    logger.info(f"  Tournament: {len(candidates)} candidates: {candidates}")

    best_score = -1
    best_peaks = None
    best_ch = None

    for ch_name in candidates:
        data = raw.get_data(picks=[ch_name])[0]

        # Kurtosis gate
        k_val = kurtosis(data, fisher=True)
        if k_val < 5.0:
            logger.debug(f"    {ch_name}: kurtosis={k_val:.1f} < 5.0, skip")
            continue

        peaks = _detect_on_channel(data, sfreq)
        count = len(peaks)

        if count < 50 or count > 50000:
            logger.debug(f"    {ch_name}: count={count} out of range, skip")
            continue

        # Score: p999 * log(kurtosis)
        p999 = np.percentile(np.abs(data), 99.9)
        score = p999 * np.log(k_val)

        logger.info(
            f"    {ch_name}: k={k_val:.1f}, count={count}, "
            f"p999={p999:.1f}, score={score:.1f}"
        )

        if score > best_score:
            best_score = score
            best_peaks = peaks
            best_ch = ch_name

    if best_peaks is None:
        raise ValueError(
            f"No valid trigger channel found among {candidates}. "
            "Try --dc-channel to force a specific channel."
        )

    logger.info(f"  Winner: {best_ch} ({len(best_peaks)} pulses, score={best_score:.1f})")
    return best_peaks, best_ch


def _detect_on_channel(data: np.ndarray, sfreq: float) -> np.ndarray:
    """Detect peaks on a single channel's data array."""
    # Determine polarity from skewness
    sk = skew(data)
    if sk < 0:
        data = -data

    # Threshold: P99.9
    threshold = np.percentile(data, 99.9)

    # Cosmic ray clamp: ignore values > 10x threshold
    clamped = np.clip(data, None, threshold * 10)

    # Refractory period: 2ms minimum between pulses
    min_distance = max(1, int(0.002 * sfreq))

    peaks, _ = find_peaks(
        clamped,
        height=threshold * 0.5,
        distance=min_distance,
    )

    return peaks

# SPDX-License-Identifier: MIT
"""EDF file loading and concatenation utilities."""

import logging
from collections import defaultdict
from pathlib import Path

import mne

logger = logging.getLogger("pulse_detector")


def _read_edf_safe(path, preload=False):
    """Read EDF with utf-8, falling back to latin1 for corrupt annotations."""
    try:
        return mne.io.read_raw_edf(str(path), preload=preload, verbose=False)
    except Exception as e:
        if 'encoding' in str(e) or 'UnicodeDecodeError' in str(e):
            logger.warning(
                f"  UTF-8 decode failed for {Path(path).name}, retrying with latin1"
            )
            return mne.io.read_raw_edf(
                str(path), preload=preload, verbose=False, encoding='latin1'
            )
        raise


def load_multi_edf(edf_files):
    """
    Load and concatenate multiple EDF files, handling channel count and
    sampling rate mismatches by using the majority sfreq group and
    channel name intersection.

    Short test/calibration files (< 60 s) are excluded automatically.
    """

    if len(edf_files) == 1:
        return _read_edf_safe(edf_files[0], preload=True)

    # Pass 1: scan metadata (lightweight, no preload)
    file_info = []
    for f in edf_files:
        r = _read_edf_safe(f, preload=False)
        file_info.append({
            'path': f,
            'sfreq': r.info['sfreq'],
            'ch_names': set(r.ch_names),
            'ch_order': list(r.ch_names),
            'n_times': r.n_times,
        })
        del r

    # Exclude short test/calibration files (< 60 seconds)
    MIN_DURATION_S = 60
    test_files = [fi for fi in file_info
                  if fi['n_times'] / fi['sfreq'] < MIN_DURATION_S]
    for fi in test_files:
        logger.warning(
            f"  Excluding test file {fi['path'].name}: "
            f"{fi['n_times']/fi['sfreq']:.1f}s (< {MIN_DURATION_S}s)"
        )
    file_info = [fi for fi in file_info
                 if fi['n_times'] / fi['sfreq'] >= MIN_DURATION_S]

    if not file_info:
        raise ValueError("No EDF files remaining after excluding test files")

    # Group by exact sfreq -- take the largest group (by total samples)
    sfreq_groups = defaultdict(list)
    for fi in file_info:
        sfreq_groups[fi['sfreq']].append(fi)

    best_sfreq = max(
        sfreq_groups,
        key=lambda s: sum(fi['n_times'] for fi in sfreq_groups[s]),
    )
    selected = sfreq_groups[best_sfreq]
    skipped = [fi for fi in file_info if fi['sfreq'] != best_sfreq]

    for fi in skipped:
        logger.warning(
            f"  Skipping {fi['path'].name}: sfreq={fi['sfreq']:.6f} "
            f"(majority={best_sfreq}Hz), "
            f"{fi['n_times']/fi['sfreq']/60:.1f}min"
        )

    if len(selected) == 1:
        return _read_edf_safe(selected[0]['path'], preload=True)

    # Find common channels across selected EDFs
    common_channels = selected[0]['ch_names']
    for fi in selected[1:]:
        common_channels = common_channels & fi['ch_names']

    if not common_channels:
        logger.warning("No common channels, using first selected file only")
        return _read_edf_safe(selected[0]['path'], preload=True)

    dc_common = [ch for ch in common_channels if 'DC' in ch.upper()]
    if not dc_common:
        logger.warning(
            "DC channels not in common set, using first selected file only"
        )
        return _read_edf_safe(selected[0]['path'], preload=True)

    # Preserve channel order from first selected file
    ordered_common = [ch for ch in selected[0]['ch_order']
                      if ch in common_channels]

    # Pass 2: load each selected EDF with common channels
    raws = []
    for fi in selected:
        r = _read_edf_safe(fi['path'], preload=True)
        r.pick(ordered_common)
        raws.append(r)

    raw = mne.concatenate_raws(raws)

    logger.info(
        f"Concatenated {len(selected)}/{len(file_info)} EDFs: "
        f"{len(ordered_common)} common channels, "
        f"{raw.n_times} samples ({raw.n_times/raw.info['sfreq']/60:.1f} min)"
    )

    return raw

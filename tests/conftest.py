"""Shared fixtures for PulseDetect test suite."""

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Synthetic pulse generation helpers
# ---------------------------------------------------------------------------

def make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=1000.0, start_sample=10000):
    """Generate pulse sample indices for a CCEP-like block.

    Args:
        n_pulses: Number of pulses (default 27, typical CCEP).
        ipi: Inter-pulse interval in seconds (default 4.0s).
        sfreq: Sampling frequency.
        start_sample: First pulse location.

    Returns:
        numpy array of integer sample indices.
    """
    indices = start_sample + np.arange(n_pulses) * int(ipi * sfreq)
    return indices.astype(int)


def make_tbs_pulses(n_bursts=200, burst_size=3, burst_ipi=0.02,
                    burst_gap=0.2, sfreq=1000.0, start_sample=10000,
                    train_gap=None, train_size=None):
    """Generate pulse sample indices for a TBS-like block.

    Generates bursts of `burst_size` pulses separated by `burst_ipi`,
    with `burst_gap` between bursts.

    Args:
        n_bursts: Number of bursts.
        burst_size: Pulses per burst.
        burst_ipi: Interval between pulses within a burst (seconds).
        burst_gap: Interval between bursts (seconds).
        sfreq: Sampling frequency.
        start_sample: First pulse location.
        train_gap: If set, insert this gap (seconds) every `train_size` bursts
                   (simulates iTBS train structure).
        train_size: Number of bursts per train (used with train_gap).

    Returns:
        numpy array of integer sample indices.
    """
    indices = []
    current = start_sample
    for i in range(n_bursts):
        for j in range(burst_size):
            indices.append(current + int(j * burst_ipi * sfreq))
        current = indices[-1] + int(burst_gap * sfreq)
        if train_gap and train_size and (i + 1) % train_size == 0:
            current += int(train_gap * sfreq)
    return np.array(indices, dtype=int)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sfreq():
    """Default sampling frequency."""
    return 1000.0


@pytest.fixture
def ccep_pulses(sfreq):
    """27-pulse CCEP block starting at sample 10000."""
    return make_ccep_pulses(sfreq=sfreq)


@pytest.fixture
def two_ccep_blocks(sfreq):
    """Two CCEP blocks separated by a 15-second gap (> 12s coarse threshold)."""
    block1 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                              start_sample=10000)
    gap_start = int(block1[-1] + 15.0 * sfreq)
    block2 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                              start_sample=gap_start)
    return np.concatenate([block1, block2])


@pytest.fixture
def ccep_plus_tbs(sfreq):
    """Two CCEP blocks followed by one cTBS block, all separated by >12s gaps."""
    block1 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                              start_sample=10000)
    block2_start = int(block1[-1] + 15.0 * sfreq)
    block2 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                              start_sample=block2_start)
    tbs_start = int(block2[-1] + 15.0 * sfreq)
    tbs = make_tbs_pulses(n_bursts=200, sfreq=sfreq, start_sample=tbs_start)
    return np.concatenate([block1, block2, tbs])


@pytest.fixture
def itbs_pulses(sfreq):
    """iTBS block: 10 trains of 20 bursts, with 8-second gaps between trains."""
    return make_tbs_pulses(
        n_bursts=200, burst_size=3, burst_ipi=0.02, burst_gap=0.2,
        sfreq=sfreq, start_sample=10000,
        train_gap=8.0, train_size=20,
    )


@pytest.fixture
def ctbs_pulses(sfreq):
    """cTBS block: 200 continuous bursts, no train gaps."""
    return make_tbs_pulses(
        n_bursts=200, burst_size=3, burst_ipi=0.02, burst_gap=0.2,
        sfreq=sfreq, start_sample=10000,
    )


@pytest.fixture
def sample_blocks_df():
    """A minimal blocks DataFrame matching the export schema."""
    return pd.DataFrame([
        {
            "label": "CCEP_001",
            "type": "CCEP",
            "pulse_count": 27,
            "median_ipi": 4.0,
            "confidence": 1.0,
            "stim_start_sample": 10000,
            "stim_end_sample": 114000,
            "stim_start_time": 10.0,
            "stim_end_time": 114.0,
            "stim_duration": 104.0,
            "flags": "",
            "block_idx": 0,
            "phase_name": "",
            "intensity": "",
            "stim_site": "",
        },
        {
            "label": "CCEP_002",
            "type": "CCEP",
            "pulse_count": 27,
            "median_ipi": 4.0,
            "confidence": 1.0,
            "stim_start_sample": 200000,
            "stim_end_sample": 304000,
            "stim_start_time": 200.0,
            "stim_end_time": 304.0,
            "stim_duration": 104.0,
            "flags": "",
            "block_idx": 1,
            "phase_name": "",
            "intensity": "",
            "stim_site": "",
        },
    ])


@pytest.fixture
def sample_pulses_df():
    """A minimal pulses DataFrame matching the export schema."""
    rows = []
    for block_label, start in [("CCEP_001", 10000), ("CCEP_002", 200000)]:
        for j in range(27):
            sample = start + j * 4000
            rows.append({
                "sample": sample,
                "sample_raw": sample,
                "block": block_label,
                "pulse_within_step": j,
                "stim_intensity": "",
                "stim_target": "",
            })
    return pd.DataFrame(rows)

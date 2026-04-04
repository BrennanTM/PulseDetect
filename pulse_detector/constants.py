# SPDX-License-Identifier: MIT
"""Shared constants and data types for the pulse detector."""

from dataclasses import dataclass, field
from typing import List

import numpy as np

# ---------------------------------------------------------------------------
# Detection constants
# ---------------------------------------------------------------------------
CCEP_EXPECTED_PULSES = 27
CCEP_MIN_PULSES = 15
MIN_CCEP_BLOCK_SIZE = 20
TBS_MIN_PULSES = 90
TBS_MAX_IPI = 1.0           # TBS has rapid bursts with median IPI < 1s

# Gap-First Splitter thresholds
GAP_RATIO_THRESHOLD = 2.0   # Max IPI > 2x median triggers split
GAP_ABSOLUTE_MIN = 5.0      # Minimum gap (s) to consider splitting
GAP_TBS_TRAIN = 4.0         # >4s gap implies iTBS vs cTBS
SUSPICIOUS_MERGE_GAP = 9.0  # TBS max_ipi above this -> suspect merged block

# Coarse clustering
COARSE_GAP_THRESHOLD = 12.0  # Seconds for initial coarse clustering
NOISE_MIN_PULSES = 10        # Blocks smaller than this are noise (top-level)
NOISE_MIN_COARSE = 5         # Minimum pulses to keep in coarse clustering


# ---------------------------------------------------------------------------
# DetectedBlock dataclass
# ---------------------------------------------------------------------------
@dataclass
class DetectedBlock:
    """A detected stimulation block (no protocol labels)."""


    start_sample: int
    end_sample: int
    pulse_count: int
    pulse_indices: np.ndarray
    sfreq: float

    block_idx: int = 0
    block_id: str = ""
    type: str = "Unknown"         # CCEP, CCEP_Fragment, iTBS, cTBS, Fragment
    confidence: float = 1.0
    flags: List[str] = field(default_factory=list)
    median_ipi: float = 0.0

    @property
    def start_time(self) -> float:
        return self.start_sample / self.sfreq

    @property
    def end_time(self) -> float:
        return self.end_sample / self.sfreq

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

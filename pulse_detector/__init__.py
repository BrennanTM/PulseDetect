"""
Detection-only pulse pipeline.

Detects pulses from DC channel, clusters into blocks, classifies block type
(CCEP/iTBS/cTBS/Fragment) based on IPI statistics, and exports CSVs with
empty columns for manual labeling. No protocol-dependent logic.
"""

from .constants import DetectedBlock
from .detect import detect_pulses_dc
from .cluster import (
    cluster_into_blocks,
    gap_first_split,
    classify_block_types,
    assign_block_ids,
)
from .export import blocks_to_dataframe, pulses_to_dataframe
from .io import load_multi_edf
from .pipeline import detect_session
from .mgh import detect_session_mat

# SPDX-License-Identifier: MIT
"""Shared constants for the pulse labeler GUI."""


# 20-color palette for visual discrimination across blocks
DISTINCT_COLORS = [
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9A6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#e6beff",
]

# Pre-populated phase_name values for common TBS-iEEG protocols
PHASE_NAMES = [
    "",
    "Baseline",
    "PreiTBS1", "PreiTBS2", "PreiTBS3", "PreiTBS4",
    "PostiTBS1", "PostiTBS2", "PostiTBS3", "PostiTBS4",
    "PrecTBS1", "PrecTBS2",
    "PostcTBS1", "PostcTBS2",
    "PreShamiTBS1", "PreShamiTBS2", "PreShamiTBS3",
    "PostShamiTBS1", "PostShamiTBS2", "PostShamiTBS3",
    "PreControl", "PostControl",
    "DelayedPost",
    "iTBS1", "iTBS2", "iTBS3", "iTBS4",
    "cTBS1", "cTBS2",
    "control_iTBS",
]

INTENSITY_VALUES = ["", "High", "Low"]

# Marker encoding
MARKER_CCEP = "o"
MARKER_TBS = "*"
SIZE_CCEP = 30
SIZE_TBS = 50

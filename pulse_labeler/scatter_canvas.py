# SPDX-License-Identifier: MIT
"""Interactive swim-lane scatter plot rendered from CSV data."""

import logging
import os
from typing import Optional

import numpy as np
import matplotlib
if not os.environ.get("PULSE_LABELER_HEADLESS"):
    matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import mplcursors
from PySide6.QtCore import Signal

from .constants import DISTINCT_COLORS, MARKER_CCEP, MARKER_TBS, SIZE_CCEP, SIZE_TBS
from .models import SessionData

logger = logging.getLogger("pulse_labeler")


class ScatterCanvas(FigureCanvasQTAgg):
    """Swim-lane scatter plot of pulse blocks with hover and click."""

    blockClicked = Signal(int)  # emits block_idx

    def __init__(self, session: SessionData, parent=None):
        self.fig = Figure(figsize=(14, 8), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)

        self.session = session
        self._scatter_artists = {}   # block_idx -> PathCollection
        self._artist_to_block = {}   # id(artist) -> block_idx
        self._annotations = {}       # block_idx -> Text artist
        self._highlighted: Optional[int] = None
        self._original_edges = {}
        self._original_widths = {}

        self.ax = self.fig.add_subplot(111)
        self._render()
        self._setup_hover()
        self.mpl_connect("pick_event", self._on_pick)

    def _render(self) -> None:
        """Render the swim-lane scatter plot from session data."""
        ax = self.ax
        ax.clear()

        blocks_df = self.session.blocks_df
        pulses_df = self.session.pulses_df
        sfreq = self.session.sfreq
        n_blocks = len(blocks_df)

        for idx, row in blocks_df.iterrows():
            label = row["label"]
            btype = row["type"]

            # Get pulse times for this block
            block_pulses = pulses_df[pulses_df["block"] == label]
            if len(block_pulses) == 0:
                continue

            pulse_times = block_pulses["sample"].values / sfreq

            # Y position = block index (swim lane)
            y_vals = np.full(len(pulse_times), idx)

            # Color from palette
            color = DISTINCT_COLORS[idx % len(DISTINCT_COLORS)]

            # Marker and size by type
            if btype in ("iTBS", "cTBS"):
                marker, size = MARKER_TBS, SIZE_TBS
            else:
                marker, size = MARKER_CCEP, SIZE_CCEP

            # Edge encoding for intensity
            intensity = row.get("intensity", "")
            if intensity == "High":
                edgecolor, linewidth = "black", 1.5
            else:
                edgecolor, linewidth = "none", 0

            artist = ax.scatter(
                pulse_times,
                y_vals,
                c=color,
                marker=marker,
                s=size,
                edgecolors=edgecolor,
                linewidths=linewidth,
                alpha=0.8,
                picker=True,
                pickradius=5,
                zorder=2,
            )

            self._scatter_artists[idx] = artist
            self._artist_to_block[id(artist)] = idx

            # Label annotation if phase_name is set
            phase = row.get("phase_name", "")
            if phase:
                mid_time = (pulse_times[0] + pulse_times[-1]) / 2
                ann = ax.annotate(
                    phase,
                    xy=(mid_time, idx + 0.35),
                    fontsize=7,
                    ha="center",
                    va="bottom",
                    color="dimgray",
                    fontweight="bold",
                )
                self._annotations[idx] = ann

        # Y-axis: block labels
        ax.set_yticks(range(n_blocks))
        ax.set_yticklabels(
            [f"{r['label']}" for _, r in blocks_df.iterrows()],
            fontsize=7,
        )
        ax.set_ylim(-0.5, n_blocks - 0.5)
        ax.invert_yaxis()

        # X-axis: time
        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_title(
            f"{self.session.subject_id} — "
            f"○ CCEP  ★ TBS  ● black edge = High intensity",
            fontsize=10,
        )

        ax.grid(axis="x", alpha=0.3)
        self.fig.tight_layout()
        self.draw()

    def _setup_hover(self) -> None:
        """Set up mplcursors hover tooltips."""
        if os.environ.get("PULSE_LABELER_HEADLESS"):
            return  # skip in headless/test mode

        artists = list(self._scatter_artists.values())
        if not artists:
            return

        cursor = mplcursors.cursor(
            artists, hover=mplcursors.HoverMode.Transient
        )

        @cursor.connect("add")
        def on_hover(sel):
            block_idx = self._artist_to_block[id(sel.artist)]
            row = self.session.blocks_df.iloc[block_idx]
            phase = row["phase_name"] or "(unlabeled)"
            intensity = row["intensity"] or ""
            label_str = f"{phase}/{intensity}" if intensity else phase
            sel.annotation.set_text(
                f"{row['label']}\n"
                f"{label_str} | {row['type']}\n"
                f"{row['pulse_count']} pulses | "
                f"t={row['stim_start_time']:.1f}-{row['stim_end_time']:.1f}s"
            )
            sel.annotation.get_bbox_patch().set_alpha(0.9)

    def _on_pick(self, event) -> None:
        """Handle click on a scatter dot."""
        artist_id = id(event.artist)
        if artist_id in self._artist_to_block:
            block_idx = self._artist_to_block[artist_id]
            self.highlight_block(block_idx)
            self.blockClicked.emit(block_idx)

    def highlight_block(self, block_idx: int) -> None:
        """Highlight the selected block with yellow edges."""
        # Reset previous
        if self._highlighted is not None and self._highlighted in self._scatter_artists:
            old_artist = self._scatter_artists[self._highlighted]
            if self._highlighted in self._original_edges:
                old_artist.set_edgecolors(self._original_edges[self._highlighted])
                old_artist.set_linewidths(self._original_widths[self._highlighted])

        # Apply new highlight
        if block_idx in self._scatter_artists:
            artist = self._scatter_artists[block_idx]
            self._original_edges[block_idx] = artist.get_edgecolors().copy()
            self._original_widths[block_idx] = artist.get_linewidths().copy()
            artist.set_edgecolors("yellow")
            artist.set_linewidths(2.5)
            self._highlighted = block_idx
            self.draw_idle()

    def update_block_style(self, block_idx: int) -> None:
        """Update a block's visual style after labels change."""
        if block_idx not in self._scatter_artists:
            return

        row = self.session.blocks_df.iloc[block_idx]
        artist = self._scatter_artists[block_idx]

        # Update edge for intensity
        intensity = row["intensity"]
        if intensity == "High":
            new_edge, new_width = "black", 1.5
        else:
            new_edge, new_width = "none", 0

        # Store as original (so highlight restore works correctly)
        n_points = len(artist.get_offsets())
        self._original_edges[block_idx] = np.array(
            [matplotlib.colors.to_rgba(new_edge)] * n_points
        )
        self._original_widths[block_idx] = np.array([new_width] * n_points)

        # If currently highlighted, keep yellow; otherwise apply
        if self._highlighted == block_idx:
            pass  # keep yellow highlight
        else:
            artist.set_edgecolors(new_edge)
            artist.set_linewidths(new_width)

        # Update or create annotation
        phase = row["phase_name"]
        if block_idx in self._annotations:
            self._annotations[block_idx].remove()
            del self._annotations[block_idx]

        if phase:
            pulses = self.session.get_block_pulses(row["label"])
            if len(pulses) > 0:
                times = pulses["sample"].values / self.session.sfreq
                mid_time = (times[0] + times[-1]) / 2
            else:
                mid_time = (row["stim_start_time"] + row["stim_end_time"]) / 2

            label_text = phase
            if intensity:
                label_text = f"{phase}/{intensity}"

            ann = self.ax.annotate(
                label_text,
                xy=(mid_time, block_idx + 0.35),
                fontsize=7,
                ha="center",
                va="bottom",
                color="dimgray",
                fontweight="bold",
            )
            self._annotations[block_idx] = ann

        self.draw_idle()

    def get_toolbar(self, parent):
        """Create and return the navigation toolbar for this canvas."""

        return NavigationToolbar2QT(self, parent)

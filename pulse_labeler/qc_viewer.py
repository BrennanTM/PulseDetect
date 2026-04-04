# SPDX-License-Identifier: MIT
"""Static QC PNG viewer with segment navigation."""

import json
import logging
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy,
)
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt

logger = logging.getLogger("pulse_labeler")


class QCViewer(QWidget):
    """Displays pre-generated QC PNGs with segment navigation."""

    def __init__(self, qc_dir: Optional[Path], parent=None):
        super().__init__(parent)
        self.qc_dir = qc_dir
        self._images = []  # list of (name, png_path, json_path_or_None)
        self._current_idx = 0

        self._build_ui()
        self._discover_images()
        self._show_current()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Navigation bar
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("< Prev")
        self.btn_next = QPushButton("Next >")
        self.lbl_nav = QLabel("No QC plots")
        self.lbl_nav.setAlignment(Qt.AlignCenter)

        self.btn_prev.clicked.connect(self._go_prev)
        self.btn_next.clicked.connect(self._go_next)

        nav.addWidget(self.btn_prev)
        nav.addStretch()
        nav.addWidget(self.lbl_nav)
        nav.addStretch()
        nav.addWidget(self.btn_next)
        layout.addLayout(nav)

        # Image display
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.scroll.setWidget(self.img_label)
        layout.addWidget(self.scroll, stretch=1)

        # Metadata display
        self.lbl_meta = QLabel("")
        self.lbl_meta.setWordWrap(True)
        self.lbl_meta.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self.lbl_meta)

    def _discover_images(self) -> None:
        """Find overview + segment PNGs in qc_dir."""
        if not self.qc_dir or not self.qc_dir.is_dir():
            return

        # Overview first
        overview = self.qc_dir / "pulse_qc_overview.png"
        if overview.exists():
            self._images.append(("Overview", overview, None))

        # Segments in order
        segments = sorted(self.qc_dir.glob("pulse_qc_segment_*.png"))
        for png in segments:
            name = png.stem.replace("pulse_qc_", "").replace("_", " ").title()
            json_path = png.with_suffix(".json")
            self._images.append((
                name,
                png,
                json_path if json_path.exists() else None,
            ))

        logger.info(f"QC viewer: {len(self._images)} images found")

    def _show_current(self) -> None:
        """Display the current image."""

        if not self._images:
            self.lbl_nav.setText("No QC plots available")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return

        name, png_path, json_path = self._images[self._current_idx]
        total = len(self._images)

        self.lbl_nav.setText(f"{name}  ({self._current_idx + 1}/{total})")
        self.btn_prev.setEnabled(self._current_idx > 0)
        self.btn_next.setEnabled(self._current_idx < total - 1)

        pixmap = QPixmap(str(png_path))
        if not pixmap.isNull():
            # Scale to fit width while maintaining aspect ratio
            scaled = pixmap.scaledToWidth(
                min(pixmap.width(), self.scroll.width() - 30),
                Qt.SmoothTransformation,
            )
            self.img_label.setPixmap(scaled)
        else:
            self.img_label.setText(f"Failed to load: {png_path.name}")

        # Show metadata from JSON sidecar
        if json_path:
            try:
                with open(json_path) as f:
                    meta = json.load(f)
                time_range = meta.get("time_range", [])
                n_pulses = meta.get("n_pulses", "?")
                blocks = meta.get("block_order", [])
                self.lbl_meta.setText(
                    f"Time: {time_range[0]:.0f}-{time_range[1]:.0f}s | "
                    f"{n_pulses} pulses | "
                    f"Blocks: {', '.join(blocks)}"
                )
            except Exception:
                self.lbl_meta.setText("")
        else:
            self.lbl_meta.setText("")

    def _go_prev(self) -> None:
        if self._current_idx > 0:
            self._current_idx -= 1
            self._show_current()

    def _go_next(self) -> None:
        if self._current_idx < len(self._images) - 1:
            self._current_idx += 1
            self._show_current()

# SPDX-License-Identifier: MIT
"""Labeling form + block table widget."""

import logging
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QLineEdit, QPushButton, QLabel, QGroupBox,
    QTableView, QHeaderView, QAbstractItemView, QMessageBox,
    QCompleter,
)
from PySide6.QtCore import Qt, Signal, QAbstractTableModel, QModelIndex
from PySide6.QtGui import QColor

from .constants import PHASE_NAMES, INTENSITY_VALUES
from .models import SessionData

logger = logging.getLogger("pulse_labeler")


# ---------------------------------------------------------------------------
# Block table model
# ---------------------------------------------------------------------------

class BlockTableModel(QAbstractTableModel):
    """Table model backed by SessionData.blocks_df."""

    COLUMNS = [
        "block_idx", "label", "type", "pulse_count",
        "phase_name", "intensity", "stim_site",
    ]
    HEADERS = [
        "#", "Label", "Type", "Pulses",
        "Phase", "Intensity", "Stim Site",
    ]

    def __init__(self, session: SessionData, parent=None):
        super().__init__(parent)
        self.session = session

    def rowCount(self, parent=QModelIndex()):
        return len(self.session.blocks_df)

    def columnCount(self, parent=QModelIndex()):
        return len(self.COLUMNS)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row = index.row()
        col_name = self.COLUMNS[index.column()]

        if role == Qt.DisplayRole:
            val = self.session.blocks_df.iloc[row][col_name]
            return str(val) if val != "" else ""

        if role == Qt.BackgroundRole:
            r = self.session.blocks_df.iloc[row]
            if r["phase_name"] and r["intensity"]:
                return QColor(200, 255, 200)  # green for fully labeled
            elif r["phase_name"] or r["intensity"] or r["stim_site"]:
                return QColor(255, 255, 200)  # yellow for partial
            return None

        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.HEADERS[section]
        return None

    def refresh_row(self, row: int) -> None:
        """Notify the view that a row changed."""
        left = self.index(row, 0)
        right = self.index(row, self.columnCount() - 1)
        self.dataChanged.emit(left, right)

    def refresh_all(self) -> None:
        """Notify the view that all data changed."""
        self.layoutChanged.emit()


# ---------------------------------------------------------------------------
# Label form + table composite widget
# ---------------------------------------------------------------------------

class LabelFormWidget(QWidget):
    """Combined block table + labeling form."""

    labelsApplied = Signal(int, str, str, str)  # block_idx, phase, intensity, site
    blockSelectedInTable = Signal(int)  # block_idx

    def __init__(self, session: SessionData, parent=None):
        super().__init__(parent)
        self.session = session
        self._selected_idx: Optional[int] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)

        # --- Left: Block table ---
        table_layout = QVBoxLayout()
        self.table_model = BlockTableModel(self.session)
        self.table_view = QTableView()
        self.table_view.setModel(self.table_model)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_view.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_view.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self.table_view.verticalHeader().setVisible(False)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.selectionModel().currentRowChanged.connect(
            self._on_table_row_changed
        )
        table_layout.addWidget(self.table_view)
        layout.addLayout(table_layout, stretch=3)

        # --- Right: Form ---
        form_widget = QWidget()
        form_layout = QVBoxLayout(form_widget)

        # Block info
        self.info_group = QGroupBox("Selected Block")
        info_layout = QVBoxLayout()
        self.lbl_info = QLabel("No block selected")
        self.lbl_info.setWordWrap(True)
        info_layout.addWidget(self.lbl_info)
        self.info_group.setLayout(info_layout)
        form_layout.addWidget(self.info_group)

        # Labeling fields
        fields_group = QGroupBox("Labels")
        fields_layout = QFormLayout()

        self.combo_phase = QComboBox()
        self.combo_phase.setEditable(True)
        self.combo_phase.addItems(PHASE_NAMES)
        self.combo_phase.setCurrentText("")
        fields_layout.addRow("Phase:", self.combo_phase)

        self.combo_intensity = QComboBox()
        self.combo_intensity.addItems(INTENSITY_VALUES)
        self.combo_intensity.setCurrentText("")
        fields_layout.addRow("Intensity:", self.combo_intensity)

        self.txt_stim_site = QLineEdit()
        self.txt_stim_site.setPlaceholderText("e.g., RATH9-RATH10")
        self._site_completer = QCompleter([], self)
        self._site_completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.txt_stim_site.setCompleter(self._site_completer)
        fields_layout.addRow("Stim Site:", self.txt_stim_site)

        fields_group.setLayout(fields_layout)
        form_layout.addWidget(fields_group)

        # Buttons
        btn_layout = QVBoxLayout()

        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._on_apply)
        btn_layout.addWidget(self.btn_apply)

        self.btn_apply_all = QPushButton("Apply to All Same Type")
        self.btn_apply_all.setEnabled(False)
        self.btn_apply_all.clicked.connect(self._on_apply_all_same_type)
        btn_layout.addWidget(self.btn_apply_all)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self._on_clear)
        btn_layout.addWidget(self.btn_clear)

        form_layout.addLayout(btn_layout)
        form_layout.addStretch()

        layout.addWidget(form_widget, stretch=2)

    def select_block(self, block_idx: int) -> None:
        """Programmatically select a block (e.g., from scatter click)."""
        self.table_view.selectRow(block_idx)
        self._populate_form(block_idx)

    def _on_table_row_changed(self, current, previous) -> None:
        """Handle table row selection change."""
        if current.isValid():
            block_idx = current.row()
            self._populate_form(block_idx)
            self.blockSelectedInTable.emit(block_idx)

    def _populate_form(self, block_idx: int) -> None:
        """Fill the form with data from the selected block."""
        self._selected_idx = block_idx
        row = self.session.blocks_df.iloc[block_idx]

        self.lbl_info.setText(
            f"<b>{row['label']}</b><br>"
            f"Type: {row['type']}<br>"
            f"Pulses: {row['pulse_count']}<br>"
            f"Time: {row['stim_start_time']:.1f} - {row['stim_end_time']:.1f}s<br>"
            f"Duration: {row['stim_duration']:.1f}s<br>"
            f"IPI: {row['median_ipi']:.3f}s"
        )

        self.combo_phase.setCurrentText(row["phase_name"])
        self.combo_intensity.setCurrentText(row["intensity"])
        self.txt_stim_site.setText(row["stim_site"])

        self.btn_apply.setEnabled(True)
        self.btn_apply_all.setEnabled(True)

        # Update stim_site autocomplete
        sites = self.session.get_unique_stim_sites()
        self._site_completer.model().setStringList(sites)

    def _on_apply(self) -> None:
        """Apply current form values to selected block."""
        if self._selected_idx is None:
            return

        phase = self.combo_phase.currentText().strip()
        intensity = self.combo_intensity.currentText().strip()
        site = self.txt_stim_site.text().strip()

        self.labelsApplied.emit(self._selected_idx, phase, intensity, site)

        # Refresh table row
        self.table_model.refresh_row(self._selected_idx)

        # Update autocomplete
        sites = self.session.get_unique_stim_sites()
        self._site_completer.model().setStringList(sites)

    def _on_apply_all_same_type(self) -> None:
        """Apply labels to all unlabeled blocks of the same type."""
        if self._selected_idx is None:
            return

        row = self.session.blocks_df.iloc[self._selected_idx]
        btype = row["type"]
        phase = self.combo_phase.currentText().strip()
        intensity = self.combo_intensity.currentText().strip()
        site = self.txt_stim_site.text().strip()

        # Count how many will be affected
        unlabeled = self.session.blocks_df[
            (self.session.blocks_df["type"] == btype)
            & (self.session.blocks_df["phase_name"] == "")
        ]
        count = len(unlabeled)

        if count == 0:
            QMessageBox.information(self, "Info", f"No unlabeled {btype} blocks.")
            return

        reply = QMessageBox.question(
            self,
            "Confirm Batch Apply",
            f"Apply these labels to {count} unlabeled {btype} blocks?\n\n"
            f"Phase: {phase or '(empty)'}\n"
            f"Intensity: {intensity or '(empty)'}\n"
            f"Stim Site: {site or '(empty)'}",
        )

        if reply == QMessageBox.Yes:
            for idx in unlabeled.index:
                self.labelsApplied.emit(idx, phase, intensity, site)
            self.table_model.refresh_all()

    def _on_clear(self) -> None:
        """Clear form fields."""

        self.combo_phase.setCurrentText("")
        self.combo_intensity.setCurrentText("")
        self.txt_stim_site.setText("")

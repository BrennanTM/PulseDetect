# SPDX-License-Identifier: MIT
"""Main application window — assembles all components."""

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QLabel, QPushButton, QComboBox, QToolBar,
    QMessageBox, QFileDialog, QStatusBar,
)
from PySide6.QtCore import Qt, QStringListModel
from PySide6.QtGui import QAction, QUndoStack, QUndoCommand, QKeySequence

from .models import SessionData
from .scatter_canvas import ScatterCanvas
from .qc_viewer import QCViewer
from .label_form import LabelFormWidget

logger = logging.getLogger("pulse_labeler")


# ---------------------------------------------------------------------------
# Undo command for label changes
# ---------------------------------------------------------------------------

class LabelChangeCommand(QUndoCommand):
    """Undoable label change on a single block."""

    def __init__(self, session, block_idx, old_vals, new_vals,
                 scatter_canvas, table_model, progress_callback):
        label = session.blocks_df.iloc[block_idx]["label"]
        super().__init__(f"Label {label}")
        self.session = session
        self.block_idx = block_idx
        self.old_vals = old_vals
        self.new_vals = new_vals
        self.scatter = scatter_canvas
        self.table_model = table_model
        self.progress_cb = progress_callback

    def redo(self):
        self.session.set_block_labels(
            self.block_idx,
            self.new_vals["phase_name"],
            self.new_vals["intensity"],
            self.new_vals["stim_site"],
        )
        self.scatter.update_block_style(self.block_idx)
        self.table_model.refresh_row(self.block_idx)
        self.progress_cb()

    def undo(self):
        self.session.set_block_labels(
            self.block_idx,
            self.old_vals["phase_name"],
            self.old_vals["intensity"],
            self.old_vals["stim_site"],
        )
        self.scatter.update_block_style(self.block_idx)
        self.table_model.refresh_row(self.block_idx)
        self.progress_cb()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """Top-level application window."""

    def __init__(
        self,
        subject_dir: Optional[Path] = None,
        detected_root: Optional[Path] = None,
    ):
        super().__init__()
        self.setWindowTitle("TMS-iEEG Pulse Labeler")
        self.resize(1400, 900)

        self.session: Optional[SessionData] = None
        self.detected_root = detected_root or Path("detected_output")
        self.undo_stack = QUndoStack(self)

        self._build_menu()
        self._build_toolbar()
        self._build_central()
        self._build_statusbar()

        if subject_dir:
            self._load_subject(subject_dir)
        elif self.detected_root.is_dir():
            self._populate_subject_selector()

    # --- Menu bar ---

    def _build_menu(self) -> None:
        menu = self.menuBar()

        file_menu = menu.addMenu("File")

        open_action = QAction("Open...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._on_open)
        file_menu.addAction(open_action)

        save_action = QAction("Save", self)
        save_action.setShortcut(QKeySequence.Save)
        save_action.triggered.connect(self._on_save)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = menu.addMenu("Edit")

        undo_action = self.undo_stack.createUndoAction(self)
        undo_action.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(undo_action)

        redo_action = self.undo_stack.createRedoAction(self)
        redo_action.setShortcut(QKeySequence.Redo)
        edit_menu.addAction(redo_action)

    # --- Toolbar ---

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addWidget(QLabel("  Subject: "))
        self.combo_subject = QComboBox()
        self.combo_subject.setMinimumWidth(150)
        self.combo_subject.activated.connect(self._on_subject_changed)
        toolbar.addWidget(self.combo_subject)

        toolbar.addSeparator()

        self.btn_save = QPushButton("Save")
        self.btn_save.clicked.connect(self._on_save)
        self.btn_save.setEnabled(False)
        toolbar.addWidget(self.btn_save)

        toolbar.addSeparator()

        self.lbl_progress = QLabel("  No subject loaded")
        toolbar.addWidget(self.lbl_progress)

    # --- Central widget ---

    def _build_central(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Main splitter: plot (top) / table+form (bottom)
        self.main_splitter = QSplitter(Qt.Vertical)

        # Tab widget for plot views
        self.tab_widget = QTabWidget()
        self.main_splitter.addWidget(self.tab_widget)

        # Placeholder for label form (populated on load)
        self.form_placeholder = QWidget()
        self.main_splitter.addWidget(self.form_placeholder)

        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)

        layout.addWidget(self.main_splitter)

    # --- Status bar ---

    def _build_statusbar(self) -> None:
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    # --- Subject loading ---

    def _populate_subject_selector(self) -> None:
        """Scan detected_root for subject directories."""
        if not self.detected_root.is_dir():
            return

        subjects = sorted([
            d.name for d in self.detected_root.iterdir()
            if d.is_dir() and list(d.glob("*_detected_blocks.csv"))
        ])
        self.combo_subject.clear()
        self.combo_subject.addItem("-- Select --")
        self.combo_subject.addItems(subjects)

    def _on_subject_changed(self, index: int) -> None:
        if index <= 0:
            return
        subject_name = self.combo_subject.currentText()
        subject_dir = self.detected_root / subject_name
        self._load_subject(subject_dir)

    def _load_subject(self, subject_dir: Path) -> None:
        """Load a subject and rebuild all widgets."""
        try:
            self.session = SessionData.load(subject_dir)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load:\n{e}")
            return

        self.undo_stack.clear()
        self.btn_save.setEnabled(True)

        # Update subject selector
        idx = self.combo_subject.findText(self.session.subject_id)
        if idx >= 0:
            self.combo_subject.setCurrentIndex(idx)

        # Rebuild tabs
        self.tab_widget.clear()

        # Tab 1: Interactive scatter
        scatter_widget = QWidget()
        scatter_layout = QVBoxLayout(scatter_widget)
        self.scatter = ScatterCanvas(self.session)
        toolbar = self.scatter.get_toolbar(scatter_widget)
        scatter_layout.addWidget(toolbar)
        scatter_layout.addWidget(self.scatter, stretch=1)
        self.tab_widget.addTab(scatter_widget, "Interactive Plot")

        # Tab 2: QC reference PNGs
        self.qc_viewer = QCViewer(self.session.qc_dir)
        self.tab_widget.addTab(self.qc_viewer, "QC Reference")

        # Rebuild form
        old_form = self.main_splitter.widget(1)
        if old_form:
            old_form.setParent(None)
            old_form.deleteLater()

        self.label_form = LabelFormWidget(self.session)
        self.main_splitter.insertWidget(1, self.label_form)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)

        # Wire signals
        self.scatter.blockClicked.connect(self._on_block_selected_from_scatter)
        self.label_form.blockSelectedInTable.connect(
            self._on_block_selected_from_table
        )
        self.label_form.labelsApplied.connect(self._on_labels_applied)

        self._update_progress()
        self.status_bar.showMessage(f"Loaded {self.session.subject_id}")

    # --- Signal handlers ---

    def _on_block_selected_from_scatter(self, block_idx: int) -> None:
        """Block clicked on scatter → update table + form."""
        self.label_form.select_block(block_idx)
        self.status_bar.showMessage(
            f"Selected: {self.session.blocks_df.iloc[block_idx]['label']}"
        )

    def _on_block_selected_from_table(self, block_idx: int) -> None:
        """Block selected in table → highlight on scatter."""
        self.scatter.highlight_block(block_idx)

    def _on_labels_applied(
        self, block_idx: int, phase: str, intensity: str, site: str
    ) -> None:
        """Labels applied from form → update model + visuals via undo stack."""
        old_vals = {
            "phase_name": self.session.blocks_df.iloc[block_idx]["phase_name"],
            "intensity": self.session.blocks_df.iloc[block_idx]["intensity"],
            "stim_site": self.session.blocks_df.iloc[block_idx]["stim_site"],
        }
        new_vals = {
            "phase_name": phase,
            "intensity": intensity,
            "stim_site": site,
        }

        cmd = LabelChangeCommand(
            self.session, block_idx, old_vals, new_vals,
            self.scatter, self.label_form.table_model,
            self._update_progress,
        )
        self.undo_stack.push(cmd)

    def _update_progress(self) -> None:
        """Update the progress label."""
        if not self.session:
            return
        labeled = self.session.labeled_count
        total = self.session.total_count
        pct = (labeled / total * 100) if total > 0 else 0
        self.lbl_progress.setText(
            f"  Progress: {labeled}/{total} ({pct:.0f}%)"
        )

    # --- File operations ---

    def _on_open(self) -> None:
        """Open a subject directory via file dialog."""
        dir_path = QFileDialog.getExistingDirectory(
            self, "Open Subject Directory", str(self.detected_root)
        )
        if dir_path:
            self._load_subject(Path(dir_path))

    def _on_save(self) -> None:
        """Save the current session."""
        if not self.session:
            return
        try:
            self.session.save()
            self.status_bar.showMessage(
                f"Saved {self.session.blocks_csv_path.name} + "
                f"{self.session.pulses_csv_path.name}", 5000
            )
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def closeEvent(self, event) -> None:
        """Prompt to save on close if there are unsaved changes."""

        if self.undo_stack.canUndo():
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved label changes. Save before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Save:
                self._on_save()
                event.accept()
            elif reply == QMessageBox.Discard:
                event.accept()
            else:
                event.ignore()
                return
        event.accept()

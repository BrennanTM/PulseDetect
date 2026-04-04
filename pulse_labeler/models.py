# SPDX-License-Identifier: MIT
"""Data model: load/save session CSVs, track labeling state."""

import shutil
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger("pulse_labeler")


class SessionData:
    """Wraps a single subject's detected output for labeling."""

    def __init__(
        self,
        blocks_df: pd.DataFrame,
        pulses_df: pd.DataFrame,
        subject_dir: Path,
        blocks_csv_path: Path,
        pulses_csv_path: Path,
        qc_dir: Optional[Path],
        sfreq: float,
        subject_id: str,
    ):
        self.blocks_df = blocks_df
        self.pulses_df = pulses_df
        self.subject_dir = subject_dir
        self.blocks_csv_path = blocks_csv_path
        self.pulses_csv_path = pulses_csv_path
        self.qc_dir = qc_dir
        self.sfreq = sfreq
        self.subject_id = subject_id

    @classmethod
    def load(cls, subject_dir: Path) -> "SessionData":
        """Load a session from a detected_output subject directory."""
        subject_dir = Path(subject_dir)
        if not subject_dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {subject_dir}")

        # Find CSVs
        blocks_files = list(subject_dir.glob("*_detected_blocks.csv"))
        pulses_files = list(subject_dir.glob("*_detected_pulses.csv"))

        if not blocks_files:
            raise FileNotFoundError(f"No *_detected_blocks.csv in {subject_dir}")
        if not pulses_files:
            raise FileNotFoundError(f"No *_detected_pulses.csv in {subject_dir}")

        blocks_csv = blocks_files[0]
        pulses_csv = pulses_files[0]

        blocks_df = pd.read_csv(blocks_csv)
        pulses_df = pd.read_csv(pulses_csv)

        # Ensure label columns exist and are string type
        for col in ("phase_name", "intensity", "stim_site"):
            if col not in blocks_df.columns:
                blocks_df[col] = ""
            blocks_df[col] = blocks_df[col].fillna("").astype(str)

        # Ensure pulse label columns exist and are string type
        if "stim_intensity" not in pulses_df.columns:
            pulses_df["stim_intensity"] = ""
        pulses_df["stim_intensity"] = (
            pulses_df["stim_intensity"]
            .replace(0, "").replace("0", "")
            .fillna("").astype(str)
        )
        if "stim_target" not in pulses_df.columns:
            pulses_df["stim_target"] = ""
        pulses_df["stim_target"] = pulses_df["stim_target"].fillna("").astype(str)

        # Derive sfreq
        row0 = blocks_df.iloc[0]
        if row0["stim_start_time"] > 0:
            sfreq = row0["stim_start_sample"] / row0["stim_start_time"]
        else:
            sfreq = 1000.0  # fallback

        # Discover QC plots
        qc_dir = subject_dir / "qc_plots"
        if not qc_dir.is_dir():
            qc_dir = None

        # Subject ID from filename
        subject_id = blocks_csv.stem.replace("_detected_blocks", "")

        logger.info(
            f"Loaded {subject_id}: {len(blocks_df)} blocks, "
            f"{len(pulses_df)} pulses, sfreq={sfreq:.0f}"
        )

        return cls(
            blocks_df=blocks_df,
            pulses_df=pulses_df,
            subject_dir=subject_dir,
            blocks_csv_path=blocks_csv,
            pulses_csv_path=pulses_csv,
            qc_dir=qc_dir,
            sfreq=sfreq,
            subject_id=subject_id,
        )

    def save(self) -> None:
        """Save both CSVs with updated labels. Creates .bak backups first.

        Propagates block labels to pulses:
          - stim_intensity ← block intensity (High/Low → string)
          - stim_target    ← block stim_site
        """
        # Backup both CSVs
        blocks_bak = self.blocks_csv_path.with_suffix(".csv.bak")
        shutil.copy2(self.blocks_csv_path, blocks_bak)

        pulses_bak = self.pulses_csv_path.with_suffix(".csv.bak")
        shutil.copy2(self.pulses_csv_path, pulses_bak)

        # Propagate block labels → pulses
        label_map = self.blocks_df.set_index("label")[
            ["intensity", "stim_site", "phase_name"]
        ].to_dict("index")

        for idx, row in self.pulses_df.iterrows():
            block_label = row["block"]
            if block_label in label_map:
                info = label_map[block_label]
                self.pulses_df.at[idx, "stim_intensity"] = info["intensity"]
                self.pulses_df.at[idx, "stim_target"] = info["stim_site"]

        # Save both
        self.blocks_df.to_csv(self.blocks_csv_path, index=False)
        self.pulses_df.to_csv(self.pulses_csv_path, index=False)

        logger.info(
            f"Saved {self.blocks_csv_path.name} + {self.pulses_csv_path.name} "
            f"(backups created)"
        )

    def set_block_labels(
        self,
        block_idx: int,
        phase_name: str = "",
        intensity: str = "",
        stim_site: str = "",
    ) -> dict:
        """Set labels for a block. Returns dict of old values for undo."""
        row = self.blocks_df.iloc[block_idx]
        old = {
            "phase_name": row["phase_name"],
            "intensity": row["intensity"],
            "stim_site": row["stim_site"],
        }
        self.blocks_df.at[block_idx, "phase_name"] = phase_name
        self.blocks_df.at[block_idx, "intensity"] = intensity
        self.blocks_df.at[block_idx, "stim_site"] = stim_site
        return old

    @property
    def labeled_count(self) -> int:
        """Number of blocks with at least phase_name filled."""
        return int((self.blocks_df["phase_name"] != "").sum())

    @property
    def total_count(self) -> int:
        return len(self.blocks_df)

    def get_block_pulses(self, label: str) -> pd.DataFrame:
        """Return pulse rows for a given block label."""
        return self.pulses_df[self.pulses_df["block"] == label]

    def get_unique_stim_sites(self) -> list:
        """Return all unique non-empty stim_site values entered so far."""

        sites = self.blocks_df["stim_site"].unique()
        return sorted([s for s in sites if s])

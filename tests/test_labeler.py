"""Tests for the pulse_labeler.models.SessionData class."""

import pandas as pd
import pytest

from pulse_labeler.models import SessionData


# ===================================================================
# Helpers
# ===================================================================

def _create_session_files(tmp_path, blocks_df, pulses_df, subject_id="synth_test"):
    """Write blocks and pulses CSVs into tmp_path, return the directory."""
    blocks_path = tmp_path / f"{subject_id}_detected_blocks.csv"
    pulses_path = tmp_path / f"{subject_id}_detected_pulses.csv"
    blocks_df.to_csv(blocks_path, index=False)
    pulses_df.to_csv(pulses_path, index=False)
    return tmp_path


# ===================================================================
# 8. SessionData load
# ===================================================================

class TestSessionDataLoad:
    """Verify SessionData.load reads CSV files and initializes correctly."""

    def test_load_basic(self, tmp_path, sample_blocks_df, sample_pulses_df):
        """Load a valid session directory and verify attributes."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)

        assert session.subject_id == "synth_test"
        assert session.total_count == 2
        assert len(session.pulses_df) == 54
        assert session.sfreq == 1000.0

    def test_load_creates_label_columns(self, tmp_path, sample_pulses_df):
        """If label columns are missing from CSV, load creates them."""
        blocks_df = pd.DataFrame([{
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
            # Deliberately omitting phase_name, intensity, stim_site
        }])
        # Trim pulses to match
        pulses_df = sample_pulses_df[sample_pulses_df["block"] == "CCEP_001"].copy()
        _create_session_files(tmp_path, blocks_df, pulses_df)

        session = SessionData.load(tmp_path)
        assert "phase_name" in session.blocks_df.columns
        assert "intensity" in session.blocks_df.columns
        assert "stim_site" in session.blocks_df.columns
        assert all(session.blocks_df["phase_name"] == "")

    def test_load_missing_dir_raises(self, tmp_path):
        """Loading from nonexistent directory raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            SessionData.load(tmp_path / "nonexistent")

    def test_load_missing_blocks_raises(self, tmp_path, sample_pulses_df):
        """Loading without blocks CSV raises FileNotFoundError."""
        pulses_path = tmp_path / "test_detected_pulses.csv"
        sample_pulses_df.to_csv(pulses_path, index=False)
        with pytest.raises(FileNotFoundError, match="No.*_detected_blocks.csv"):
            SessionData.load(tmp_path)

    def test_load_missing_pulses_raises(self, tmp_path, sample_blocks_df):
        """Loading without pulses CSV raises FileNotFoundError."""
        blocks_path = tmp_path / "test_detected_blocks.csv"
        sample_blocks_df.to_csv(blocks_path, index=False)
        with pytest.raises(FileNotFoundError, match="No.*_detected_pulses.csv"):
            SessionData.load(tmp_path)


# ===================================================================
# 9. Label application
# ===================================================================

class TestLabelApplication:
    """Verify set_block_labels applies and returns old values."""

    def test_set_labels(self, tmp_path, sample_blocks_df, sample_pulses_df):
        """Setting labels updates the DataFrame correctly."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)

        old = session.set_block_labels(
            block_idx=0,
            phase_name="Pre",
            intensity="High",
            stim_site="DLPFC-VMPFC",
        )

        assert old == {"phase_name": "", "intensity": "", "stim_site": ""}
        assert session.blocks_df.at[0, "phase_name"] == "Pre"
        assert session.blocks_df.at[0, "intensity"] == "High"
        assert session.blocks_df.at[0, "stim_site"] == "DLPFC-VMPFC"

    def test_set_labels_returns_previous(self, tmp_path, sample_blocks_df,
                                          sample_pulses_df):
        """Second label set returns the first set of values."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)

        session.set_block_labels(0, phase_name="Pre", intensity="High",
                                  stim_site="A-B")
        old = session.set_block_labels(0, phase_name="Post", intensity="Low",
                                        stim_site="C-D")

        assert old == {"phase_name": "Pre", "intensity": "High", "stim_site": "A-B"}
        assert session.blocks_df.at[0, "phase_name"] == "Post"

    def test_labeled_count(self, tmp_path, sample_blocks_df, sample_pulses_df):
        """labeled_count tracks how many blocks have a phase_name."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)

        assert session.labeled_count == 0
        session.set_block_labels(0, phase_name="Pre")
        assert session.labeled_count == 1
        session.set_block_labels(1, phase_name="Post")
        assert session.labeled_count == 2

    def test_get_block_pulses(self, tmp_path, sample_blocks_df, sample_pulses_df):
        """get_block_pulses returns correct pulse subset."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)

        pulses = session.get_block_pulses("CCEP_001")
        assert len(pulses) == 27
        assert all(pulses["block"] == "CCEP_001")


# ===================================================================
# 10. Save with backup
# ===================================================================

class TestSaveWithBackup:
    """Verify save creates .bak files and persists labels."""

    def test_save_creates_backups(self, tmp_path, sample_blocks_df,
                                   sample_pulses_df):
        """After save, .bak files should exist."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, phase_name="Pre")
        session.save()

        bak_blocks = tmp_path / "synth_test_detected_blocks.csv.bak"
        bak_pulses = tmp_path / "synth_test_detected_pulses.csv.bak"
        assert bak_blocks.exists()
        assert bak_pulses.exists()

    def test_save_persists_labels(self, tmp_path, sample_blocks_df,
                                   sample_pulses_df):
        """Labels should persist after save + reload."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, phase_name="Pre", intensity="High",
                                  stim_site="A-B")
        session.set_block_labels(1, phase_name="Post", intensity="Low",
                                  stim_site="A-B")
        session.save()

        # Reload and verify
        reloaded = SessionData.load(tmp_path)
        assert reloaded.blocks_df.at[0, "phase_name"] == "Pre"
        assert reloaded.blocks_df.at[0, "intensity"] == "High"
        assert reloaded.blocks_df.at[1, "phase_name"] == "Post"
        assert reloaded.blocks_df.at[1, "intensity"] == "Low"

    def test_backup_contains_original_data(self, tmp_path, sample_blocks_df,
                                            sample_pulses_df):
        """Backup should contain the pre-save state (empty labels)."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, phase_name="Pre")
        session.save()

        bak_df = pd.read_csv(tmp_path / "synth_test_detected_blocks.csv.bak")
        # Original had empty labels (reads back as NaN or empty string)
        val = bak_df.at[0, "phase_name"]
        assert pd.isna(val) or val == ""


# ===================================================================
# 11. Label propagation
# ===================================================================

class TestLabelPropagation:
    """Verify that save propagates block labels to pulse-level CSV."""

    def test_intensity_propagates(self, tmp_path, sample_blocks_df,
                                   sample_pulses_df):
        """Block intensity should appear in pulse stim_intensity after save."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, intensity="High", stim_site="A-B")
        session.set_block_labels(1, intensity="Low", stim_site="C-D")
        session.save()

        reloaded = SessionData.load(tmp_path)
        ccep1_pulses = reloaded.get_block_pulses("CCEP_001")
        ccep2_pulses = reloaded.get_block_pulses("CCEP_002")

        assert all(ccep1_pulses["stim_intensity"] == "High")
        assert all(ccep2_pulses["stim_intensity"] == "Low")

    def test_stim_site_propagates(self, tmp_path, sample_blocks_df,
                                   sample_pulses_df):
        """Block stim_site should appear in pulse stim_target after save."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, stim_site="DLPFC-VMPFC")
        session.set_block_labels(1, stim_site="OFC-AMYG")
        session.save()

        reloaded = SessionData.load(tmp_path)
        ccep1_pulses = reloaded.get_block_pulses("CCEP_001")
        ccep2_pulses = reloaded.get_block_pulses("CCEP_002")

        assert all(ccep1_pulses["stim_target"] == "DLPFC-VMPFC")
        assert all(ccep2_pulses["stim_target"] == "OFC-AMYG")

    def test_partial_labeling_propagates(self, tmp_path, sample_blocks_df,
                                          sample_pulses_df):
        """Only labeled blocks should propagate; unlabeled stays empty."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, intensity="High", stim_site="A-B")
        # Leave block 1 unlabeled
        session.save()

        reloaded = SessionData.load(tmp_path)
        ccep1_pulses = reloaded.get_block_pulses("CCEP_001")
        ccep2_pulses = reloaded.get_block_pulses("CCEP_002")

        assert all(ccep1_pulses["stim_intensity"] == "High")
        assert all(ccep2_pulses["stim_intensity"] == "")

    def test_unique_stim_sites(self, tmp_path, sample_blocks_df,
                                sample_pulses_df):
        """get_unique_stim_sites should return sorted non-empty values."""
        _create_session_files(tmp_path, sample_blocks_df, sample_pulses_df)
        session = SessionData.load(tmp_path)
        session.set_block_labels(0, stim_site="B-C")
        session.set_block_labels(1, stim_site="A-D")

        sites = session.get_unique_stim_sites()
        assert sites == ["A-D", "B-C"]

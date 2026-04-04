"""Tests for the pulse_detector package: detection, clustering, classification, export."""

import numpy as np
import mne
import pytest

from pulse_detector.constants import DetectedBlock, COARSE_GAP_THRESHOLD
from pulse_detector.detect import detect_pulses_dc, _detect_on_channel
from pulse_detector.cluster import (
    cluster_into_blocks,
    gap_first_split,
    classify_block_types,
    assign_block_ids,
)
from pulse_detector.export import blocks_to_dataframe, pulses_to_dataframe

from tests.conftest import make_ccep_pulses, make_tbs_pulses


# ===================================================================
# Helpers
# ===================================================================

def _make_raw_with_pulses(pulse_indices, sfreq=1000.0, n_noise_channels=3,
                          pulse_amplitude=500.0, duration_samples=None):
    """Build a synthetic MNE RawArray with one DC channel containing pulses
    and several noise-only channels.

    The DC channel has a flat baseline with sharp positive spikes at each
    pulse index (high kurtosis, positive skew). Noise channels are pure
    Gaussian (kurtosis ~ 0).

    Returns:
        mne.io.RawArray with channels named DC01, DC02, ..., DC0N, noise_01, ...
    """
    if duration_samples is None:
        duration_samples = int(pulse_indices[-1] + 5 * sfreq)

    rng = np.random.default_rng(42)

    # DC channel: mimics a real trigger channel with square-wave pulses.
    # Each pulse is a brief high state (3 samples wide) on a low baseline.
    dc_data = rng.normal(0, 0.5, duration_samples)  # low-amplitude noise floor
    for idx in pulse_indices:
        if idx < duration_samples:
            width = min(3, duration_samples - idx)
            dc_data[idx:idx + width] = pulse_amplitude

    # Noise channels -- plain Gaussian (low amplitude, kurtosis ~ 0)
    channels = [dc_data]
    ch_names = ["DC01"]
    for i in range(n_noise_channels):
        noise = rng.normal(0, 0.01, duration_samples)
        channels.append(noise)
        ch_names.append(f"DC{i + 2:02d}")

    data = np.array(channels)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="misc")
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


# ===================================================================
# 1. Tournament scoring
# ===================================================================

class TestTournamentScoring:
    """Verify that detect_pulses_dc selects the correct channel and finds pulses."""

    def test_selects_highest_scoring_channel(self, sfreq):
        """DC01 has pulses, DC02-04 are noise; tournament should pick DC01."""
        pulse_indices = make_ccep_pulses(n_pulses=100, ipi=1.0, sfreq=sfreq,
                                         start_sample=1000)
        raw = _make_raw_with_pulses(pulse_indices, sfreq=sfreq)
        peaks, ch_name = detect_pulses_dc(raw)
        assert ch_name == "DC01"
        assert len(peaks) >= 80  # allow some tolerance

    def test_forced_channel_mode(self, sfreq):
        """When dc_channel is specified, use it regardless of score."""
        pulse_indices = make_ccep_pulses(n_pulses=100, ipi=1.0, sfreq=sfreq,
                                         start_sample=1000)
        raw = _make_raw_with_pulses(pulse_indices, sfreq=sfreq)
        peaks, ch_name = detect_pulses_dc(raw, dc_channel="DC01")
        assert ch_name == "DC01"
        assert len(peaks) >= 80

    def test_forced_channel_not_found_raises(self, sfreq):
        """Forcing a nonexistent channel raises ValueError."""
        pulse_indices = make_ccep_pulses(n_pulses=100, ipi=1.0, sfreq=sfreq,
                                         start_sample=1000)
        raw = _make_raw_with_pulses(pulse_indices, sfreq=sfreq)
        with pytest.raises(ValueError, match="not found"):
            detect_pulses_dc(raw, dc_channel="NONEXISTENT")

    def test_no_trigger_channels_raises(self, sfreq):
        """If no DC/trigger channels exist, raise ValueError."""
        data = np.random.default_rng(42).normal(0, 1, (2, 10000))
        info = mne.create_info(ch_names=["EEG1", "EEG2"], sfreq=sfreq,
                               ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose=False)
        with pytest.raises(ValueError, match="No DC/trigger channels"):
            detect_pulses_dc(raw)


# ===================================================================
# 2. Peak detection on a single channel
# ===================================================================

class TestPeakDetection:
    """Test that peak detection recovers all true pulse positions."""

    def test_all_expected_positions_found(self, sfreq):
        """Every true pulse position should appear among detected peaks."""
        expected = make_ccep_pulses(n_pulses=27, ipi=3.0, sfreq=sfreq)
        raw = _make_raw_with_pulses(expected, sfreq=sfreq, pulse_amplitude=500.0)
        peaks, ch = detect_pulses_dc(raw)
        # Every expected position must have a detected peak within 5 samples
        for pos in expected:
            assert np.min(np.abs(peaks - pos)) <= 5, (
                f"Expected pulse at {pos} not found in detected peaks"
            )

    def test_channel_selection_correct(self, sfreq):
        """Tournament should select the DC channel containing pulses."""
        positions = make_ccep_pulses(n_pulses=27, ipi=3.0, sfreq=sfreq)
        raw = _make_raw_with_pulses(positions, sfreq=sfreq, pulse_amplitude=500.0)
        peaks, ch = detect_pulses_dc(raw)
        assert "DC01" in ch

    def test_negative_polarity_recovered(self, sfreq):
        """Negative pulses should still be found at correct positions."""
        expected = make_ccep_pulses(n_pulses=27, ipi=3.0, sfreq=sfreq)
        raw = _make_raw_with_pulses(expected, sfreq=sfreq, pulse_amplitude=-500.0)
        peaks, ch = detect_pulses_dc(raw)
        for pos in expected:
            assert np.min(np.abs(peaks - pos)) <= 5



# ===================================================================
# 3. Block clustering
# ===================================================================

class TestBlockClustering:
    """Test cluster_into_blocks (coarse 12s gap clustering)."""

    def test_two_blocks_separated_by_large_gap(self, two_ccep_blocks, sfreq):
        """Two groups separated by 15s should produce 2 clusters."""
        blocks = cluster_into_blocks(two_ccep_blocks, sfreq)
        assert len(blocks) == 2
        assert blocks[0]["count"] == 27
        assert blocks[1]["count"] == 27

    def test_single_block_no_split(self, ccep_pulses, sfreq):
        """One CCEP block with no large gap should produce 1 cluster."""
        blocks = cluster_into_blocks(ccep_pulses, sfreq)
        assert len(blocks) == 1
        assert blocks[0]["count"] == 27

    def test_three_blocks(self, ccep_plus_tbs, sfreq):
        """Two CCEP blocks + one TBS block (all >12s apart) -> 3 clusters."""
        blocks = cluster_into_blocks(ccep_plus_tbs, sfreq)
        assert len(blocks) == 3
        assert blocks[0]["count"] == 27
        assert blocks[1]["count"] == 27
        assert blocks[2]["count"] == 600  # 200 bursts x 3 pulses

    def test_empty_input(self, sfreq):
        """Empty pulse array returns empty list."""
        blocks = cluster_into_blocks(np.array([], dtype=int), sfreq)
        assert blocks == []

    def test_noise_filtered(self, sfreq):
        """Tiny groups (< 5 pulses) are discarded as noise."""
        # 3 pulses, then a gap, then 27 pulses
        noise = np.array([1000, 2000, 3000])
        real_block = make_ccep_pulses(n_pulses=27, sfreq=sfreq,
                                      start_sample=100000)
        pulses = np.concatenate([noise, real_block])
        blocks = cluster_into_blocks(pulses, sfreq)
        assert len(blocks) == 1  # noise group filtered out
        assert blocks[0]["count"] == 27


# ===================================================================
# 4. Recursive splitting (gap_first_split)
# ===================================================================

class TestGapFirstSplit:
    """Test recursive block splitting on merged blocks."""

    def test_splits_merged_ccep_blocks(self, sfreq):
        """Two CCEP blocks with a 6s internal gap should be split apart."""
        block1 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                                   start_sample=10000)
        # 6s gap is > GAP_ABSOLUTE_MIN (5s) and > 2x median IPI (2*4=8 ... no)
        # Actually: gap_threshold = max(5.0, 2.0 * 4.0) = 8.0, gap=6 < 8
        # Need a gap > 8s for the split to trigger at median_ipi=4.0
        gap_start = int(block1[-1] + 10.0 * sfreq)  # 10s gap > 8s threshold
        block2 = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                                   start_sample=gap_start)
        merged_pulses = np.concatenate([block1, block2])
        raw_blocks = [{"pulses": merged_pulses, "count": len(merged_pulses)}]

        result = gap_first_split(raw_blocks, sfreq)
        assert len(result) >= 2
        # Total pulse count should be preserved
        total = sum(b.pulse_count for b in result)
        assert total == 54

    def test_tbs_not_split_when_compact(self, ctbs_pulses, sfreq):
        """A compact cTBS block should not be split."""
        raw_blocks = [{"pulses": ctbs_pulses, "count": len(ctbs_pulses)}]
        result = gap_first_split(raw_blocks, sfreq)
        assert len(result) == 1
        assert result[0].pulse_count == 600

    def test_itbs_remains_single_block(self, itbs_pulses, sfreq):
        """iTBS with 8s train gaps should remain a single block because
        max_ipi (8s) < SUSPICIOUS_MERGE_GAP (9s)."""
        raw_blocks = [{"pulses": itbs_pulses, "count": len(itbs_pulses)}]
        result = gap_first_split(raw_blocks, sfreq)
        assert len(result) == 1
        assert result[0].pulse_count == 600

    def test_assigns_sequential_block_idx(self, two_ccep_blocks, sfreq):
        """block_idx should be sequential after gap_first_split."""
        raw_blocks = cluster_into_blocks(two_ccep_blocks, sfreq)
        result = gap_first_split(raw_blocks, sfreq)
        for i, block in enumerate(result):
            assert block.block_idx == i


# ===================================================================
# 5. Type classification
# ===================================================================

class TestClassifyBlockTypes:
    """Test classify_block_types labels CCEP, iTBS, cTBS, Fragment correctly."""

    def _make_block(self, pulses, sfreq):
        ipis = np.diff(pulses) / sfreq
        median_ipi = float(np.median(ipis)) if len(ipis) > 0 else 0.0
        return DetectedBlock(
            start_sample=int(pulses[0]),
            end_sample=int(pulses[-1]),
            pulse_count=len(pulses),
            pulse_indices=pulses,
            sfreq=sfreq,
            median_ipi=median_ipi,
        )

    def test_ccep_classification(self, ccep_pulses, sfreq):
        """27 pulses with 4s IPI -> CCEP."""
        block = self._make_block(ccep_pulses, sfreq)
        classify_block_types([block])
        assert block.type == "CCEP"

    def test_itbs_classification(self, itbs_pulses, sfreq):
        """600 rapid pulses with train gaps > 4s -> iTBS."""
        block = self._make_block(itbs_pulses, sfreq)
        classify_block_types([block])
        assert block.type == "iTBS"

    def test_ctbs_classification(self, ctbs_pulses, sfreq):
        """600 rapid pulses with no gaps > 4s -> cTBS."""
        block = self._make_block(ctbs_pulses, sfreq)
        classify_block_types([block])
        assert block.type == "cTBS"

    def test_fragment_small_block(self, sfreq):
        """< 15 pulses -> Fragment with low confidence."""
        pulses = make_ccep_pulses(n_pulses=10, ipi=4.0, sfreq=sfreq)
        block = self._make_block(pulses, sfreq)
        classify_block_types([block])
        assert block.type == "Fragment"
        assert block.confidence == 0.3

    def test_ccep_fragment_undersized(self, sfreq):
        """15-19 pulses with CCEP-like IPI -> CCEP_Fragment."""
        pulses = make_ccep_pulses(n_pulses=17, ipi=4.0, sfreq=sfreq)
        block = self._make_block(pulses, sfreq)
        classify_block_types([block])
        assert block.type == "CCEP_Fragment"

    def test_high_freq_artifact(self, sfreq):
        """15+ pulses with sub-second IPI but <90 count -> Fragment (artifact)."""
        # 50 pulses at 0.1s IPI
        pulses = np.arange(50) * int(0.1 * sfreq) + 10000
        block = self._make_block(pulses, sfreq)
        classify_block_types([block])
        assert block.type == "Fragment"
        assert "High_Freq_Artifact" in block.flags


# ===================================================================
# 6. Block ID assignment
# ===================================================================

class TestAssignBlockIds:
    """Verify assign_block_ids produces sequential IDs like CCEP_001."""

    def test_sequential_ids(self, sfreq):
        """Two CCEPs and one iTBS get sequential type-specific IDs."""
        blocks = []
        for i in range(2):
            p = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                                  start_sample=10000 + i * 200000)
            ipis = np.diff(p) / sfreq
            blocks.append(DetectedBlock(
                start_sample=int(p[0]),
                end_sample=int(p[-1]),
                pulse_count=len(p),
                pulse_indices=p,
                sfreq=sfreq,
                median_ipi=float(np.median(ipis)),
                type="CCEP",
            ))

        itbs_p = make_tbs_pulses(n_bursts=200, sfreq=sfreq,
                                  start_sample=500000, train_gap=8.0,
                                  train_size=20)
        itbs_ipis = np.diff(itbs_p) / sfreq
        blocks.append(DetectedBlock(
            start_sample=int(itbs_p[0]),
            end_sample=int(itbs_p[-1]),
            pulse_count=len(itbs_p),
            pulse_indices=itbs_p,
            sfreq=sfreq,
            median_ipi=float(np.median(itbs_ipis)),
            type="iTBS",
        ))

        assign_block_ids(blocks)
        assert blocks[0].block_id == "CCEP_001"
        assert blocks[1].block_id == "CCEP_002"
        assert blocks[2].block_id == "iTBS_001"

    def test_empty_list(self):
        """assign_block_ids on empty list should not raise."""
        assign_block_ids([])


# ===================================================================
# 7. Export
# ===================================================================

class TestExport:
    """Verify blocks_to_dataframe and pulses_to_dataframe output schemas."""

    def _build_blocks(self, sfreq):
        """Create two classified, ID-assigned blocks for export tests."""
        blocks = []
        for start in [10000, 200000]:
            p = make_ccep_pulses(n_pulses=27, ipi=4.0, sfreq=sfreq,
                                  start_sample=start)
            ipis = np.diff(p) / sfreq
            blocks.append(DetectedBlock(
                start_sample=int(p[0]),
                end_sample=int(p[-1]),
                pulse_count=len(p),
                pulse_indices=p,
                sfreq=sfreq,
                median_ipi=float(np.median(ipis)),
                type="CCEP",
            ))
        assign_block_ids(blocks)
        return blocks

    def test_blocks_df_columns(self, sfreq):
        """blocks_to_dataframe has all required columns."""
        blocks = self._build_blocks(sfreq)
        df = blocks_to_dataframe(blocks)
        expected_cols = {
            "label", "type", "pulse_count", "median_ipi", "confidence",
            "stim_start_sample", "stim_end_sample", "stim_start_time",
            "stim_end_time", "stim_duration", "flags", "block_idx",
            "phase_name", "intensity", "stim_site",
        }
        assert set(df.columns) == expected_cols

    def test_blocks_df_row_count(self, sfreq):
        """blocks_to_dataframe should have one row per block."""
        blocks = self._build_blocks(sfreq)
        df = blocks_to_dataframe(blocks)
        assert len(df) == 2

    def test_blocks_df_labels(self, sfreq):
        """Block labels should match assigned IDs."""
        blocks = self._build_blocks(sfreq)
        df = blocks_to_dataframe(blocks)
        assert list(df["label"]) == ["CCEP_001", "CCEP_002"]

    def test_blocks_df_empty_label_columns(self, sfreq):
        """Manual labeling columns should be empty strings initially."""
        blocks = self._build_blocks(sfreq)
        df = blocks_to_dataframe(blocks)
        for col in ("phase_name", "intensity", "stim_site"):
            assert all(df[col] == "")

    def test_pulses_df_columns(self, sfreq):
        """pulses_to_dataframe has all required columns."""
        blocks = self._build_blocks(sfreq)
        df = pulses_to_dataframe(blocks)
        expected_cols = {
            "sample", "sample_raw", "block", "pulse_within_step",
            "stim_intensity", "stim_target",
        }
        assert set(df.columns) == expected_cols

    def test_pulses_df_row_count(self, sfreq):
        """pulses_to_dataframe should have one row per pulse across all blocks."""
        blocks = self._build_blocks(sfreq)
        df = pulses_to_dataframe(blocks)
        assert len(df) == 54  # 27 + 27

    def test_pulses_df_block_references(self, sfreq):
        """Each pulse row should reference its parent block ID."""
        blocks = self._build_blocks(sfreq)
        df = pulses_to_dataframe(blocks)
        assert set(df["block"].unique()) == {"CCEP_001", "CCEP_002"}
        assert len(df[df["block"] == "CCEP_001"]) == 27

    def test_pulses_df_within_step_sequential(self, sfreq):
        """pulse_within_step should be 0..N-1 within each block."""
        blocks = self._build_blocks(sfreq)
        df = pulses_to_dataframe(blocks)
        for label in df["block"].unique():
            subset = df[df["block"] == label]
            assert list(subset["pulse_within_step"]) == list(range(27))

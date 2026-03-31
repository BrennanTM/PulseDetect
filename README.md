# PulseDetect

Automated detection, classification, and labeling of brain stimulation pulses in intracranial EEG recordings.

PulseDetect provides an end-to-end pipeline for processing TMS-iEEG and direct electrical stimulation data: a headless detection engine identifies trigger channel pulses, clusters them into stimulation blocks, classifies block types (CCEP, iTBS, cTBS), and exports structured CSV files. A companion desktop application provides interactive visualization and metadata annotation.

## Installation

```bash
# Detection engine only
pip install .

# With GUI (adds PySide6, matplotlib, mplcursors)
pip install ".[gui]"
```

## Quick Start

### Detection (EDF data)

```bash
python3 -m pulse_detector /path/to/edf_dir --subject sub-001
```

### Detection (MAT/HDF5 data)

```bash
python3 -m pulse_detector --mat-dir /path/to/mat_dir --subject sub-001
```

### Labeling GUI

```bash
python3 -m pulse_labeler detected_output/
```

## Output

Two CSV files per session:

- `{subject}_detected_blocks.csv` — one row per stimulation block (label, type, pulse count, timing, empty annotation columns)
- `{subject}_detected_pulses.csv` — one row per detected pulse (sample index, block assignment, empty annotation columns)

## Detection Pipeline

1. **Channel selection**: Tournament scoring algorithm evaluates all DC/trigger channels via kurtosis gating and `P99.9 x log(kurtosis)` scoring
2. **Peak detection**: Polarity-corrected threshold at `0.5 x P99.9` with 2 ms refractory period
3. **Block clustering**: Coarse grouping at 12 s gaps, then recursive splitting at adaptive thresholds
4. **Type classification**: CCEP (median IPI > 1 s, count >= 20), iTBS (median IPI < 1 s, count >= 90, inter-train gaps > 4 s), cTBS (continuous)

## Labeling Interface

- Swim-lane scatter plot with per-block color coding
- Marker shape encodes block type (circles = CCEP, stars = TBS)
- Hover tooltips and click-to-select with bidirectional table synchronization
- Batch labeling via "Apply to All Same Type"
- Full undo/redo stack with automatic backup on save
- Block-level labels propagate to pulse-level CSV on save

## Supported Formats

| Format | Source | Detection Method |
|--------|--------|-----------------|
| EDF | Continuous iEEG with DC trigger channels | Tournament scoring + peak detection |
| MAT (HDF5) | Trial-aligned metadata matrices | Direct metadata extraction |
| BIDS events TSV | Per-event stimulation parameters | Direct metadata extraction |

## License

MIT

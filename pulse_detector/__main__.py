# SPDX-License-Identifier: MIT
"""CLI entry point: python3 -m pulse_detector /path/to/edf_dir"""


import argparse
import logging
from pathlib import Path

import mne

from .pipeline import detect_session
from .mgh import detect_session_mat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pulse_detector",
        description="Detection-only pulse pipeline -- no protocol labels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 -m pulse_detector /path/to/edf_dir\n"
            "  python3 -m pulse_detector /path/to/edf_dir --subject sub-001\n"
            "  python3 -m pulse_detector /path/to/edf_dir --no-plots\n"
            "  python3 -m pulse_detector /path/to/edf_dir --dc-channel DC03\n"
            "\n"
            "MAT mode:\n"
            "  python3 -m pulse_detector --mat-dir /path/to/mat_dir\n"
            "  python3 -m pulse_detector --mat-dir /path/to/mat_dir --plots\n"
        ),
    )

    # Input source (mutually exclusive)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "edf_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Directory containing EDF files",
    )
    source.add_argument(
        "--mat-dir",
        type=Path,
        default=None,
        help="Directory containing MAT files (HDF5 format)",
    )

    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Subject ID (auto-detected from directory name if omitted)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip QC plot generation (CSVs only, default for EDF mode: plots ON)",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Enable QC plots (default for MAT mode: plots OFF, loads bipolar data)",
    )
    parser.add_argument(
        "--dc-channel",
        type=str,
        default=None,
        help="Force a specific DC channel (EDF mode only, e.g., DC03)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: {subject}_detected/ next to input dir)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    mne.set_log_level("WARNING")

    if args.mat_dir is not None:
        # MAT mode — plots OFF by default, --plots to enable
        generate_plots = args.plots
        detect_session_mat(
            mat_dir=args.mat_dir,
            subject=args.subject,
            generate_plots=generate_plots,
            output_dir=args.output_dir,
        )
    else:
        # EDF mode — plots ON by default, --no-plots to disable
        detect_session(
            edf_dir=args.edf_dir,
            subject=args.subject,
            dc_channel=args.dc_channel,
            generate_plots=not args.no_plots,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()

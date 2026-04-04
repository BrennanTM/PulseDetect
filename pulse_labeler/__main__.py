# SPDX-License-Identifier: MIT
"""CLI entry point: python3 -m pulse_labeler [subject_dir]"""


import argparse
import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pulse_labeler",
        description="Interactive GUI for labeling detected pulse blocks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 -m pulse_labeler detected_output/sub-001/\n"
            "  python3 -m pulse_labeler --detected-root detected_output/\n"
            "  python3 -m pulse_labeler\n"
        ),
    )
    parser.add_argument(
        "subject_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a subject's detected_output directory",
    )
    parser.add_argument(
        "--detected-root",
        type=Path,
        default=None,
        help="Root directory containing all subject folders (default: detected_output/)",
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

    app = QApplication(sys.argv)
    app.setApplicationName("TMS-iEEG Pulse Labeler")

    detected_root = args.detected_root
    if detected_root is None:
        # Auto-detect: check CWD for detected_output/
        cwd = Path.cwd()
        if (cwd / "detected_output").is_dir():
            detected_root = cwd / "detected_output"
        else:
            detected_root = cwd

    window = MainWindow(
        subject_dir=args.subject_dir,
        detected_root=detected_root,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

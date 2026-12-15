"""Entry point for the Naruto Hand Sign Recognition & Jutsu Animation App."""

import argparse
from pathlib import Path

from naruto_signs.app import NarutoApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Naruto Shinobi Hand Sign Recognizer & Jutsu Animation Studio",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Start with webcam disabled (use clickable Sign Pad or keyboard 1-9, 0, -, =).",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Start with synthesized sound effects muted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = NarutoApp(
        base_dir=Path(__file__).resolve().parent,
        enable_camera=not args.no_camera,
        enable_audio=not args.mute,
    )
    app.run()


if __name__ == "__main__":
    main()

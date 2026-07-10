"""Alias script — ``python scripts/train.py --config ...`` calls ``main.py train ...``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from main import _cmd_train, _build_parser  # noqa: E402


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args(["train", *sys.argv[1:]])
    _cmd_train(args)


if __name__ == "__main__":
    main()

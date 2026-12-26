#!/usr/bin/env python3
"""MiniSWE Stage 1 (31.5M ablation) and Stage 2 (340M mainline) pretraining CLI."""

from __future__ import annotations

from train.pretrain_lib import build_arg_parser, run_pretrain


def main() -> None:
    args = build_arg_parser().parse_args()
    run_pretrain(args)


if __name__ == "__main__":
    main()

"""Run a tiny 12-region software check. The input is always a generated fixture."""

import os
import sys
from pathlib import Path

import torch

import experiment
from review import review
from tests.fixture import fake
from training import DEFAULT

if __name__ == "__main__":
    assert not os.getenv("NERSC_HOST")
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    hp = DEFAULT | dict(train=8, validation=6, batch=32, epochs=1)
    report = experiment.run(
        fake(root / "source"),
        root / "output",
        world=True,
        fixture=True,
        hp=hp,
        workers=1,
    )
    state = review(report)
    assert state["total_test_rows_per_method"] == 2160

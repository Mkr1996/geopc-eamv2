"""Test-only memory double. This cannot be selected by the real experiment."""

import os
import sys
from pathlib import Path

import torch
from mpi4py import MPI

from systems import mpi_run
from utils import load


class MemoryDouble:
    def __init__(self, rank):
        self.data = {}

    def put(self, k, v):
        self.data[k] = v

    def get(self, k):
        return self.data[k]

    def delete(self, k):
        del self.data[k]


if __name__ == "__main__":
    path = Path(sys.argv[1])
    assert load(path / "protocol.json")["source"] == "SOFTWARE-TEST"
    assert not os.getenv("NERSC_HOST")
    torch.set_num_threads(1)
    mpi_run(
        path, "memscale", MPI.COMM_WORLD, factory=MemoryDouble, reps=1, fixture=True
    )

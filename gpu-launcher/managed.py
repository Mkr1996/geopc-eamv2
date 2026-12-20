"""Byte-exact regional blocks through the existing MemScale-E3SM TieredStore.
The in-job MPI data plane below is a new implementation, not the original service.
"""
import hashlib
import importlib
import sys
import types
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def store_module(root):
    # Load only config and store. Avoid importing unrelated optional compression
    # dependencies or changing files in the user's research checkout.
    package = "_geopc_existing_ms"
    directory = Path(root).resolve() / "memscale_e3sm"
    require((directory / "store.py").is_file(), "memscale_e3sm/store.py missing")
    module = types.ModuleType(package)
    module.__path__ = [str(directory)]
    sys.modules[package] = module
    store = importlib.import_module(package + ".store")
    require(Path(store.__file__).resolve() == directory / "store.py", "Unexpected store")
    return store


def pack(k):
    return repr(k).encode()


class WindowClient:
    """One writer per key. Metadata stays with the region. Bytes are sharded
    across a collective MPI RAM window. Reads use passive-target Get + Flush.
    """
    def __init__(self, comm, entries):
        self.comm = comm
        self.index = {}
        sizes = [0] * comm.size
        for part in comm.allgather(entries):
            for label, basename, length in part:
                # The job prefix never affects placement.
                home = int.from_bytes(hashlib.sha256(basename.encode()).digest()[:8],
                                      'little') % comm.size
                key = pack(label)
                require(key not in self.index and length > 0, "Duplicate or empty block")
                self.index[key] = (home, sizes[home], length)
                sizes[home] += length
        self.nbytes = sizes[comm.rank]
        self.window = MPI.Win.Allocate(max(1, self.nbytes), disp_unit=1, comm=comm)
        self.window.Lock_all()
        self.live = set()
        self.put_remote_bytes = 0
        self.reset()

    def put(self, key, raw):
        dest, offset, n = self.index[key]
        require(key not in self.live and len(raw) == n, "Write size or ownership error")
        self.window.Put([raw, MPI.BYTE], dest, target=(offset, n, MPI.BYTE))
        self.window.Flush(dest)
        self.live.add(key)
        if dest != self.comm.rank:
            self.put_remote_bytes += n

    def reset(self):
        self.remote_gets = self.remote_bytes = self.local_gets = 0
        self.remote_get_s = self.local_get_s = 0.0

    def get(self, key):
        if key not in self.live:
            raise KeyError(key)
        dest, offset, n = self.index[key]
        buf = bytearray(n)
        start = clock()
        self.window.Get([buf, MPI.BYTE], dest, target=(offset, n, MPI.BYTE))
        self.window.Flush(dest)
        if dest != self.comm.rank:
            self.remote_gets += 1
            self.remote_bytes += n
            self.remote_get_s += clock() - start
        else:
            self.local_gets += 1
            self.local_get_s += clock() - start
        return buf

    def delete(self, key):
        self.live.discard(key)

    def close(self):
        require(not self.live, "Key cleanup incomplete")
        self.comm.Barrier()
        self.window.Unlock_all()
        self.window.Free()


class Blocks:
    def __init__(self, comm, root, paths, prefix, factory=None):
        store = store_module(root)
        self.store_hash = hashlib.sha256(Path(store.__file__).read_bytes()).hexdigest()
        self.keys = []
        self.prefix = prefix
        entries = [(prefix + p.name, p.name, p.stat().st_size) for _, p, _ in paths]
        require(entries, "No regional validation blocks")
        self.capacity = sum(n for _, _, n in entries)
        self.mode = 'tiered_mpi'
        if factory:
            mod, name = factory.split(':', 1)
            self.client = getattr(importlib.import_module(mod), name)(rank=comm.rank)
            require(not isinstance(self.client, (dict, store.LocalKV, WindowClient)) and
                    all(callable(getattr(self.client, k, None)) for k in
                        ('put', 'get', 'delete')), "Invalid external client")
            self.mode = 'external_client'
        else:
            self.client = WindowClient(comm, entries)

        class ByteKV(store.MemScaleKV):
            # Existing put/delete encode the key with repr and store raw bytes.
            # The value is always an entire uint8 NPZ file, not a dtype-less field.
            def get(self, k):
                raw = self.c.get(pack(k))
                if raw is None:
                    raise KeyError(k)
                return np.frombuffer(raw, dtype=np.uint8)

        # One logical RAM tier. No artificial transfer delay or modelled time
        # from TieredStore enters a measurement. No simulated HBM or SSD.
        tier = SimpleNamespace(name="RAM", capacity_bytes=self.capacity,
                               read_gbps=float('inf'), write_gbps=float('inf'),
                               latency_us=0.0)
        self.store = store.TieredStore([tier], policy="semantic", kv=ByteKV(self.client))

    def populate(self, paths):
        for _, p, digest in paths:
            raw = p.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == digest, "Staged input changed")
            k = self.prefix + p.name
            self.store.put(k, np.frombuffer(raw, dtype=np.uint8))
            self.keys.append(k)
        require(self.store.occupancy()["RAM"] == self.capacity, "Occupancy mismatch")

    def get(self, key):
        return self.store.get(key)

    def reset(self):
        if self.mode == "tiered_mpi":
            self.client.reset()

    def details(self):
        if self.mode != 'tiered_mpi':
            return {}
        c = self.client
        return dict(window_bytes=c.nbytes, put_remote_bytes=c.put_remote_bytes,
                    remote_gets=c.remote_gets, remote_bytes=c.remote_bytes,
                    remote_get_s=c.remote_get_s, local_gets=c.local_gets,
                    local_get_s=c.local_get_s)

    def close(self):
        for key in self.keys:
            self.store.delete(key)
        require(self.store.occupancy()["RAM"] == 0, "Store cleanup failed")
        if self.mode == "tiered_mpi":
            self.client.close()
        elif callable(getattr(self.client, "close", None)):
            self.client.close()


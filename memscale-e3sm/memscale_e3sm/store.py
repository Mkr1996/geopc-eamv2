"""Hierarchical in-memory tile store (Ideas 3 and 5).

Holds the deferred-persistence window of raw tiles across HBM -> DDR -> SSD
-> PFS.  When a tier overflows, a victim is demoted one level down:

  * ``lru``      - least-recently-used victim (classic cache baseline)
  * ``semantic`` - lowest scientific priority first (importance score, raised to
                   1.0 for event tiles), ties broken by age

Values live in a pluggable key-value backend.  ``LocalKV`` is a dict, which is
what this prototype measures; ``MemScaleKV`` is the hook for the real
distributed MemScale runtime (one object per tile key).  Tier *placement* is
tracked here and data-movement time is charged with the bandwidth/latency
model in ``TierSpec`` - so tier timings are modelled, while bytes moved and
hit ratios are exact.
"""
from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from typing import Dict, Hashable, List, Optional

import numpy as np

from .config import TierSpec


class LocalKV:
    def __init__(self):
        self._d: Dict[Hashable, np.ndarray] = {}

    def put(self, k, v):
        self._d[k] = v

    def get(self, k):
        return self._d[k]

    def delete(self, k):
        self._d.pop(k, None)


class MemScaleKV:  # pragma: no cover - integration hook
    """Adapter for the MemScale distributed memory runtime.

    Implement these three calls with your MemScale client (e.g. a put/get on
    the partition owning ``hash(key)``) and pass an instance to ``TieredStore``.
    Nothing else in the pipeline needs to change.
    """

    def __init__(self, client):
        self.c = client

    def put(self, k, v):
        self.c.put(repr(k).encode(), np.ascontiguousarray(v).tobytes())

    def get(self, k):
        raise NotImplementedError("decode bytes from your MemScale client here")

    def delete(self, k):
        self.c.delete(repr(k).encode())


class TieredStore:
    def __init__(self, tiers: List[TierSpec], policy: str = "semantic", kv=None):
        if policy not in ("semantic", "lru"):
            raise ValueError(policy)
        self.tiers, self.policy = tiers, policy
        self.kv = kv or LocalKV()
        self.meta: Dict[Hashable, list] = {}           # key -> [tier, nbytes, prio, last, ver]
        self.used = [0] * len(tiers)
        self._heaps: List[list] = [[] for _ in tiers]
        self._clock = itertools.count()
        self.stats = defaultdict(float)

    # -- internals ---------------------------------------------------------
    def _rank(self, m) -> tuple:
        return (m[2], m[3]) if self.policy == "semantic" else (m[3],)

    def _push(self, k):
        m = self.meta[k]
        h = self._heaps[m[0]]
        heapq.heappush(h, (self._rank(m), m[4], k))
        if len(h) > 4 * len(self.meta) + 4096:      # compact stale lazy entries
            tier = m[0]
            live = [(e, v, kk) for e, v, kk in h
                    if kk in self.meta and self.meta[kk][0] == tier and self.meta[kk][4] == v]
            heapq.heapify(live)
            self._heaps[tier] = live

    def _xfer(self, src: int, dst: int, nbytes: int):
        s, d = self.tiers[src], self.tiers[dst]
        t = nbytes / (s.read_gbps * 1e9) + nbytes / (d.write_gbps * 1e9) + (s.latency_us + d.latency_us) * 1e-6
        self.stats["move_bytes"] += nbytes
        self.stats[f"move_bytes_{s.name}->{d.name}"] += nbytes
        self.stats["move_time_s"] += t

    def _pop_victim(self, tier: int):
        h = self._heaps[tier]
        while h:
            _, ver, k = heapq.heappop(h)
            m = self.meta.get(k)
            if m is not None and m[0] == tier and m[4] == ver:
                return k
        return None

    def _make_room(self, tier: int, nbytes: int):
        cap = self.tiers[tier].capacity_bytes
        while self.used[tier] + nbytes > cap:
            if tier == len(self.tiers) - 1:
                raise MemoryError("last tier full")
            k = self._pop_victim(tier)
            if k is None:
                raise MemoryError(f"object of {nbytes} B larger than tier {self.tiers[tier].name}")
            self._move(k, tier + 1)

    def _move(self, k, dst: int):
        m = self.meta[k]
        src = m[0]
        self._make_room(dst, m[1])
        self.used[src] -= m[1]
        self.used[dst] += m[1]
        m[0] = dst
        m[4] += 1
        self._xfer(src, dst, m[1])
        self._push(k)

    # -- API ---------------------------------------------------------------
    def put(self, k, value: np.ndarray, priority: float = 0.0):
        if k in self.meta:
            self.delete(k)
        nb = int(value.nbytes)
        self._make_room(0, nb)
        self.kv.put(k, value)
        self.meta[k] = [0, nb, float(priority), next(self._clock), 0]
        self.used[0] += nb
        t0 = self.tiers[0]
        self.stats["write_time_s"] += nb / (t0.write_gbps * 1e9) + t0.latency_us * 1e-6
        self._push(k)

    def get(self, k, promote: bool = True, tag: str = "query") -> np.ndarray:
        m = self.meta[k]
        tier = self.tiers[m[0]]
        rt = m[1] / (tier.read_gbps * 1e9) + tier.latency_us * 1e-6
        self.stats[f"{tag}_hits_{tier.name}"] += 1
        self.stats[f"{tag}_reads"] += 1
        self.stats[f"{tag}_read_time_s"] += rt
        self.stats["read_time_s"] += rt
        m[3] = next(self._clock)
        m[4] += 1
        if promote and m[0] > 0 and self.policy == "lru":
            self._move(k, 0)                          # classic LRU promote-on-access
        elif promote and m[0] > 0 and self.policy == "semantic" and m[2] >= 0.999:
            self._move(k, 0)                          # only event-critical data is promoted
        else:
            self._push(k)
        return self.kv.get(k)

    def set_priority(self, k, p: float):
        m = self.meta.get(k)
        if m is not None and p != m[2]:
            m[2] = float(p)
            m[4] += 1
            self._push(k)

    def priority(self, k) -> float:
        return self.meta[k][2]

    def tier_of(self, k) -> str:
        return self.tiers[self.meta[k][0]].name

    def delete(self, k):
        m = self.meta.pop(k, None)
        if m is not None:
            self.used[m[0]] -= m[1]
            self.kv.delete(k)

    def occupancy(self) -> Dict[str, int]:
        return {t.name: u for t, u in zip(self.tiers, self.used)}

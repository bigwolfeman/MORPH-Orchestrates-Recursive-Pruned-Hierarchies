"""Exclusive forward region times plus whole backward and optimizer costs."""
from copy import deepcopy

import torch


class ReserveMiss(RuntimeError):
    """Measured device headroom dropped below the preregistered margin."""


class Regions:
    def __init__(self, reserve_gib):
        self.minimum = reserve_gib * (1 << 30)
        self.low = None
        self.allocated = self.reserved = 0
        self.events = []
        self.peaks = {}
        self.active = None

    def sample(self):
        free, _ = torch.cuda.mem_get_info()
        self.low = free if self.low is None else min(free, self.low)
        alloc, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        self.allocated = max(alloc, self.allocated)
        self.reserved = max(reserved, self.reserved)
        if self.active is not None:
            peaks = self.peaks.setdefault(self.active, dict(allocated=0, reserved=0, extra=0))
            for field, value in (("allocated", alloc), ("reserved", reserved),
                                 ("extra", alloc-self.entry)):
                peaks[field] = max(peaks[field], value)
        if self.low < self.minimum:
            raise ReserveMiss(f"{self.low} bytes free during {self.active}, require {self.minimum}")
        return free

    def mark(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))
        self.sample()
        self.active = name
        self.entry = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    def finish(self):
        self.mark(None)
        torch.cuda.synchronize()
        totals = {}
        for (region, begin), (_, end) in zip(self.events, self.events[1:]):
            totals[region] = totals.get(region,0.) + begin.elapsed_time(end)
        self.events.clear()
        self.sample()
        return totals

    def report(self):
        return dict(peak_allocated=self.allocated, peak_reserved=self.reserved,
                    min_free=self.low, by_region=deepcopy(self.peaks))

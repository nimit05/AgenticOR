"""Memory readings that a runaway process cannot hide (23 December 2026: the host panicked).

What happened: an A5 generator made Hoffman instances of 1.26 million rows x 1.05 million columns; the published
checker builds a dense numpy matrix of m x n (about 9.9 TB virtual), and three checker runs grew to 188, 40 and 7.5
GB of footprint on an 18 GB host. macOS compresses such mostly-zero pages, so their RESIDENT size (what `ps -o rss`
and ru_maxrss report) stayed small and the 4 GB cap, which sampled `ps`, never fired; the compressor and 12 swap files
filled, nothing in user space could run, and the kernel's watchdog panicked after 92 s without a check-in.

So a capped run is measured by its PHYSICAL FOOTPRINT (resident plus compressed plus swapped-out anonymous memory,
what the system must hold for it), read in-process (no `ps` to start under memory pressure):
- macOS: libproc's proc_pid_rusage (RUSAGE_INFO_V2, ri_phys_footprint) for every process of the group
  (proc_listpgrppids); the host's free share is kern.memorystatus_level (the "free percentage" of memory_pressure).
- Linux: /proc/<pid>/status VmRSS + VmSwap for every process whose process group matches; the host's free share is
  MemAvailable / MemTotal.
Every reading is None when it cannot be taken (unknown, never 0). Standard library only (ctypes): the checker
wrapper fora/infra_checkrun.py carries its own copy of the macOS reading, because it never imports the framework.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_DARWIN = sys.platform == "darwin"
_RUSAGE_INFO_V2 = 2
_FOOTPRINT_WORD = 9  # rusage_info_v2: ri_uuid (2 x 64 bit), user, system, idle, interrupts, pageins, wired, resident,
#                     then ri_phys_footprint (64-bit words from the start)
_libproc = None
_libc = None


def _darwin_libs():
    global _libproc, _libc
    if _libproc is None:
        try:
            _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            _libc = ctypes.CDLL(None, use_errno=True)
        except OSError:
            _libproc = _libc = False
    return _libproc or None, _libc or None


def footprint_mb(pid: int) -> float | None:
    """One process's physical footprint in MB (None: no such process, no permission, or no reading)."""
    if _DARWIN:
        libproc, _ = _darwin_libs()
        if libproc is None:
            return None
        words = (ctypes.c_uint64 * 32)()
        if libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(_RUSAGE_INFO_V2), ctypes.byref(words)) != 0:
            return None
        return words[_FOOTPRINT_WORD] / (1024 * 1024)
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    kib = 0
    for line in text.splitlines():
        if line.startswith(("VmRSS:", "VmSwap:")):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kib += int(parts[1])
    return kib / 1024


def group_pids(pgid: int) -> list[int] | None:
    """The processes of a process group (None when they cannot be listed)."""
    if _DARWIN:
        libproc, _ = _darwin_libs()
        if libproc is None:
            return None
        buffer = (ctypes.c_int * 4096)()
        count = libproc.proc_listpgrppids(ctypes.c_int(pgid), buffer, ctypes.sizeof(buffer))
        if count < 0:
            return None
        return [p for p in buffer[:max(0, count)] if p > 0]
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    found = []
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        fields = stat.rsplit(")", 1)[-1].split()  # after "pid (comm)": state, ppid, pgrp, ...
        if len(fields) > 2 and fields[2] == str(pgid):
            found.append(int(entry))
    return found


def group_footprint_mb(pgid: int) -> float | None:
    """The summed footprint of a process group in MB; None when no member could be read."""
    pids = group_pids(pgid)
    if pids is None:
        return None
    if pgid not in pids:
        pids = [pgid, *pids]
    readings = [footprint_mb(pid) for pid in pids]
    known = [r for r in readings if r is not None]
    return sum(known) if known else None


def host_free_percent() -> float | None:
    """The host's free memory share, 0-100 (macOS kern.memorystatus_level; Linux MemAvailable / MemTotal)."""
    if _DARWIN:
        _, libc = _darwin_libs()
        if libc is None:
            return None
        value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(b"kern.memorystatus_level", ctypes.byref(value), ctypes.byref(size), None,
                             ctypes.c_size_t(0)) != 0:
            return None
        return float(value.value)
    try:
        info = {k.strip(): v.split()[0] for k, v in
                (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)}
        return 100.0 * int(info["MemAvailable"]) / int(info["MemTotal"])
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        return None

"""Runs a published checker under its own memory watch (plan task 3: generator, solver and checker are monitored
separately). Framework helper used by fora.engine.check_measured; standard library only, never imported by the
framework. Owner: INFRA agent.

    python infra_checkrun.py <memory_mb> <usage.json> <checker.py> [checker arguments ...]

The checker runs in this process exactly as `python <checker.py> [arguments]` would run it (sys.argv, sys.path[0]
and __main__ as for a script; its exit code and output are its own). A watch thread reads the process's resident
high-water mark (ru_maxrss: no external tool, so the reading exists on every platform) every POLL_S seconds and
ends the process past <memory_mb>, as the checker's container would. The reading is the process's PHYSICAL FOOTPRINT
where the platform gives it (macOS proc_pid_rusage, Linux VmRSS + VmSwap), else its resident high-water mark: on
23 December 2026 checker runs on oversized instances grew to 188 GB of compressed footprint while their resident size
stayed under the cap, and the host panicked (fora/memwatch.py). The checker also stops, holding HOST_GUARD_MB or more,
when the host's free memory share falls to HOST_DANGER_PERCENT. <usage.json> receives {"peak_mb",
"memory_killed", "limit_mb"} at exit (also when the checker raises or exits); it is missing only when the process
was killed from outside, and then the reading is unknown.
"""

import atexit
import json
import os
import runpy
import sys
import threading

POLL_S = 0.1
KILLED_EXIT = 137  # as a container killed for memory reports it
HOST_DANGER_PERCENT = 10.0  # = fora.engine.HOST_DANGER_PERCENT
HOST_GUARD_MB = 512.0  # = fora.engine.HOST_GUARD_MIN_MB


def _footprint_mb():
    """This process's physical footprint in MB (resident + compressed + swapped), None where it cannot be read
    (a copy of fora.memwatch.footprint_mb: this helper never imports the framework)."""
    try:
        if sys.platform == "darwin":
            import ctypes
            words = (ctypes.c_uint64 * 32)()
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
            if libproc.proc_pid_rusage(ctypes.c_int(os.getpid()), ctypes.c_int(2), ctypes.byref(words)) != 0:
                return None
            return words[9] / (1024 * 1024)
        kib = 0
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith(("VmRSS:", "VmSwap:")):
                    kib += int(line.split()[1])
        return kib / 1024
    except Exception:  # noqa: BLE001 - no reading is an unknown reading
        return None


def _host_free_percent():
    """The host's free memory share, 0-100 (fora.memwatch.host_free_percent), None where it cannot be read."""
    try:
        if sys.platform == "darwin":
            import ctypes
            value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
            if ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_level", ctypes.byref(value), ctypes.byref(size),
                                              None, ctypes.c_size_t(0)) != 0:
                return None
            return float(value.value)
        info = {}
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                info[key.strip()] = int(rest.split()[0])
        return 100.0 * info["MemAvailable"] / info["MemTotal"]
    except Exception:  # noqa: BLE001
        return None


def _peak_mb():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # noqa: BLE001 - no reading is an unknown reading
        return None
    if not peak:
        return None
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def main(argv):
    limit, usage, checker = float(argv[1]), os.path.abspath(argv[2]), os.path.abspath(argv[3])
    state = {"peak_mb": None, "memory_killed": False, "limit_mb": limit}
    lock = threading.Lock()

    def report():
        with lock:
            state["peak_mb"] = max(filter(None, [state["peak_mb"], _peak_mb()]), default=None)
            try:
                with open(usage, "w") as handle:
                    json.dump(state, handle)
            except OSError:
                pass

    def watch():
        stop = threading.Event()
        while not stop.wait(POLL_S):
            footprint = _footprint_mb()
            now = footprint if footprint is not None else _peak_mb()
            if now is not None:
                with lock:
                    state["peak_mb"] = max(filter(None, [state["peak_mb"], now]), default=None)
            free = _host_free_percent() if now is not None and now >= HOST_GUARD_MB else None
            if now is not None and (now > limit or (free is not None and free <= HOST_DANGER_PERCENT)):
                state["memory_killed"] = True
                if now <= limit:
                    state["host_free_percent"] = free
                report()
                os._exit(KILLED_EXIT)

    atexit.register(report)
    threading.Thread(target=watch, daemon=True).start()
    sys.argv = [checker, *argv[4:]]
    if getattr(sys.flags, "safe_path", False):
        sys.path.insert(0, os.path.dirname(checker))
    else:
        sys.path[0] = os.path.dirname(checker)
    report()  # Even a checker using os._exit has started. A monitor import failure never reaches here.
    runpy.run_path(checker, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)

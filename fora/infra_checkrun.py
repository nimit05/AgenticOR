"""Runs a published checker under its own memory watch (plan task 3: generator, solver and checker are monitored
separately). Framework helper used by fora.engine.check_measured; standard library only, never imported by the
framework. Owner: INFRA agent.

    python infra_checkrun.py <memory_mb> <usage.json> <checker.py> [checker arguments ...]

The checker runs in this process exactly as `python <checker.py> [arguments]` would run it (sys.argv, sys.path[0]
and __main__ as for a script; its exit code and output are its own). A watch thread reads the process's resident
high-water mark (ru_maxrss: no external tool, so the reading exists on every platform) every POLL_S seconds and
ends the process past <memory_mb>, as the checker's container would. <usage.json> receives {"peak_mb",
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
            peak = _peak_mb()
            if peak is not None and peak > limit:
                state["memory_killed"] = True
                report()
                os._exit(KILLED_EXIT)

    atexit.register(report)
    threading.Thread(target=watch, daemon=True).start()
    sys.argv = [checker, *argv[4:]]
    sys.path[0] = os.path.dirname(checker)
    runpy.run_path(checker, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)

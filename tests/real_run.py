"""Carry a run that checks job-runner against a real provider, and leave nothing of it in the store.

  python3 -m tests.real_run DIRECTORY

runs `job-runner run DIRECTORY` from this checkout. Once the run is over, whatever it keeps in the
store, everything under its prefix, is copied into DIRECTORY/store, to be read there, and removed
from the store. It exits 0 only when the run is over and complete. A controller that stops before
the run is over, as when the store's key runs out, leaves the store as it is, for the run to go on
from when the check is started again. Ctrl-C or SIGTERM asks the run to stop, as `job-runner stop`
does, so that the controller hands the machines back before the store is emptied. The store's key
comes from the environment, as run takes it: give it a key that reaches only a bucket for checks,
whose objects nothing else needs.
"""

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

from job_runner.cli import stop
from job_runner.r2 import R2Store
from job_runner.spec import Spec

ROOT = Path(__file__).resolve().parents[1]


def empty(store, prefix, directory):
    """Copy every object under prefix into directory, then remove them all from the store; how many there were."""
    keys = store.keys(f"{prefix}/")
    for key in keys:
        path = directory / key[len(prefix) + 1:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(store.read(key))
    for key in keys:
        store.delete(key)
    return len(keys)


def main(argv):
    if len(argv) != 1:
        print("usage: python3 -m tests.real_run DIRECTORY", file=sys.stderr)
        return 2
    directory = Path(argv[0]).resolve()
    spec = Spec.load(directory / "spec.json")
    store = R2Store(spec.store["bucket"])
    # A session of its own, so that Ctrl-C reaches this script alone, which turns it into a request to stop.
    controller = subprocess.Popen([str(ROOT / "bin" / "job-runner"), "run", str(directory)], start_new_session=True)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop(argparse.Namespace(directory=directory, reason="the check was ended")))
    code = controller.wait()
    memory = json.loads((directory / "memory.json").read_text()) if (directory / "memory.json").exists() else {}
    if not memory.get("ended"):
        print(json.dumps({"controller": code, "over": False}))
        return code or 1
    removed = empty(store, spec.prefix, directory / "store")
    print(json.dumps({"controller": code, "outcome": memory["outcome"], "removed": removed,
                      "kept_in": str(directory / "store")}))
    return 0 if code == 0 and memory["outcome"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

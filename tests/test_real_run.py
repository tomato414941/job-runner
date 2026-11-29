"""The script that carries a check run on a real provider, with stand-ins for the controller's process and the store."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import real_run


class Store:
    """A bucket under the run's prefix, which keeps what it was told to delete."""

    objects = {}

    def __init__(self, bucket):
        pass

    def keys(self, prefix):
        return [key for key in self.objects if key.startswith(prefix)]

    def read(self, key):
        return self.objects[key]

    def delete(self, key):
        del self.objects[key]


class RealRunTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "spec.json").write_text(json.dumps({
            "name": "check", "provider": {}, "store": {"bucket": "checks", "prefix": "runs/check"},
            "code": {"path": "code.tar.gz"}, "steps": [{"name": "first", "command": ["true"]}]}))
        Store.objects = {"runs/check/record.json": b"{}"}

    def carry(self, code, memory):
        """Run the script with a controller that leaves memory, if any, in the run's directory and exits with code."""
        directory = self.root

        class Process:
            def __init__(self, *arguments, **options):
                pass

            def wait(self):
                if memory is not None:
                    (directory / "memory.json").write_text(json.dumps(memory))
                return code

        # The script's own handling of Ctrl-C stays out of the process that runs the tests.
        with mock.patch.object(real_run.subprocess, "Popen", Process), mock.patch.object(real_run, "R2Store", Store), \
                mock.patch.object(real_run.signal, "signal"), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return real_run.main([str(self.root)])

    def test_ends_well_and_empties_the_store_into_the_directory_once_the_run_is_complete(self):
        self.assertEqual(self.carry(0, {"ended": True, "outcome": "complete"}), 0)
        self.assertEqual(Store.objects, {})
        self.assertEqual((self.root / "store" / "record.json").read_bytes(), b"{}")

    def test_fails_when_the_run_ended_otherwise_than_complete(self):
        self.assertNotEqual(self.carry(0, {"ended": True, "outcome": "failed"}), 0)
        self.assertEqual(Store.objects, {})

    def test_leaves_the_store_as_it_is_while_the_run_is_not_over(self):
        self.assertNotEqual(self.carry(75, {"ended": False, "outcome": None}), 0)
        self.assertEqual(Store.objects, {"runs/check/record.json": b"{}"})


if __name__ == "__main__":
    unittest.main()

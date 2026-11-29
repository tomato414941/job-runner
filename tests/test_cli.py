import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from job_runner.cli import load_env, main
from job_runner.decide import Leaving, Machine, Memory


class SettingsTests(unittest.TestCase):
    def test_takes_settings_from_the_file_leaving_alone_those_the_environment_gives(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"GIVEN": "from-the-environment", "EMPTY": ""}):
            os.environ.pop("MISSING", None)
            path = Path(directory) / ".env"
            path.write_text("# keys\nGIVEN=from-the-file\nEMPTY=from-the-file\nMISSING = 'from-the-file'\n")
            load_env(path)
            self.assertEqual((os.environ["GIVEN"], os.environ["EMPTY"], os.environ["MISSING"]),
                             ("from-the-environment", "from-the-file", "from-the-file"))

    def test_takes_nothing_where_there_is_no_file(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
            before = dict(os.environ)
            load_env(Path(directory) / ".env")
            self.assertEqual(dict(os.environ), before)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "spec.json").write_text(json.dumps({
            "name": "run", "provider": {"kind": "vast"}, "store": {"kind": "r2", "prefix": "p"},
            "code": {"path": "code.tar.gz"},
            "steps": [{"name": "first", "command": ["x"], "outputs": ["a"]},
                      {"name": "second", "command": ["x"], "outputs": ["b"]}],
        }))

    def tearDown(self):
        self.directory.cleanup()

    def remember(self, memory):
        (self.root / "memory.json").write_text(json.dumps(memory.write()))

    def command(self, *arguments):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = main([*arguments, str(self.root)])
        return code, [json.loads(line) for line in printed.getvalue().splitlines()]

    def test_tells_what_the_run_finished_what_its_machines_do_and_what_it_cost(self):
        (self.root / "record.json").write_text(json.dumps({
            "outputs": {"a": {"key": "k", "sha256": "s", "bytes": 1, "step": "first", "at": 1.0}},
            "steps": {"first": ["a"]}}))
        self.remember(Memory(machines={"m2": Machine("working", 1.0, cost=0.5)}, leaving={"m1": Leaving(1.0, 0.25)},
                             spent=1.0))
        (self.root / "events.jsonl").write_text(json.dumps({"at": 1.0, "event": "rented", "machine": "m2"}) + "\n")

        code, (summary, event) = self.command("status")

        self.assertEqual(code, 0)
        self.assertEqual((summary["finished"], summary["left"], summary["dollars"]), (["first"], ["second"], 1.75))
        self.assertEqual((summary["machines"], summary["leaving"]), ({"m2": {"state": "working", "dollars": 0.5}},
                                                                     ["m1"]))
        self.assertEqual(event["event"], "rented")

    def test_waits_until_the_run_is_over_with_its_machines_gone(self):
        self.remember(Memory(outcome="complete", detail="done", leaving={"m1": Leaving(1.0, 0.25)}))
        later = threading.Timer(0.2, self.remember, [Memory(outcome="complete", detail="done", ended=True)])
        later.start()
        code, printed = self.command("wait", "--seconds", "0.05")
        later.join()
        self.assertEqual((code, printed), (0, [{"outcome": "complete", "detail": "done"}]))

    def test_asks_the_run_to_stop_with_the_reason_given(self):
        self.assertEqual(main(["stop", str(self.root), "--reason", "the spec is wrong"]), 0)
        self.assertEqual(json.loads((self.root / "stop").read_text())["reason"], "the spec is wrong")
        with self.assertRaisesRegex(SystemExit, "holds no run"):
            main(["stop", str(self.root / "elsewhere")])

    def test_tells_what_renting_would_try_for_the_run_now_and_by_its_exit_code_whether_anything_fits(self):
        class Provider:
            def __init__(self, found):
                self.found, self.needs = found, []

            def offers(self, needs):
                self.needs.append(needs)
                return self.found

        renting = Provider([{"server_type": "cx43", "location": "fsn1", "price": 0.03}])
        with patch("job_runner.cli.provider", return_value=renting):
            self.assertEqual(self.command("offers"), (0, renting.found))
        self.assertEqual(renting.needs, [{"kind": "vast"}])
        with patch("job_runner.cli.provider", return_value=Provider([])):
            self.assertEqual(self.command("offers"), (1, []))
        with patch("job_runner.cli.provider", return_value=object()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.command("offers"), (2, []))

    def carried_meanwhile(self, name):
        """The exit code of `run` on a run named name, run while a controller carries this test's run."""
        other = Path(self.directory.name) / "other"
        other.mkdir()
        (other / "spec.json").write_text(json.dumps({**json.loads((self.root / "spec.json").read_text()), "name": name}))
        meanwhile = []

        def carry():
            if not meanwhile:
                meanwhile.append(None)
                with contextlib.redirect_stderr(io.StringIO()):
                    meanwhile[0] = main(["run", str(other)])
            return True

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"HOME": home}), \
                patch("job_runner.cli.controller", return_value=SimpleNamespace(run=carry)):
            self.assertEqual(main(["run", str(self.root)]), 0)
        return meanwhile[0]

    def test_carries_no_run_while_another_controller_here_carries_one_of_the_same_name(self):
        self.assertEqual(self.carried_meanwhile("run"), 1)

    def test_carries_runs_of_other_names_side_by_side(self):
        self.assertEqual(self.carried_meanwhile("another"), 0)

    def test_says_by_its_exit_code_whether_the_run_completed(self):
        self.remember(Memory(outcome="failed", detail="first failed on 2 machines", ended=True))
        self.assertEqual(self.command("wait")[0], 1)


if __name__ == "__main__":
    unittest.main()

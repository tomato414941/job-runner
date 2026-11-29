import unittest
from dataclasses import replace

from job_runner.decide import (
    End, Extend, Install, Keep, KeepFailed, Leaving, Machine, Memory, NoOffer, Reject, Release, Released, Rent,
    RentFailed, Seen, Send, Start, Stop, StopAsked, Upload, decide,
)
from job_runner.record import Record
from job_runner.spec import Spec

NOW = 100_000.0
SPEC_VALUE = {
    "name": "run", "provider": {}, "store": {"prefix": "runs/run"}, "code": {"path": "code.tar.gz"},
    "files": [{"path": "data/corpus.bin", "key": "data/corpus.bin", "sha256": "d", "bytes": 1}],
    "steps": [
        {"name": "first", "command": ["train"], "inputs": ["data/corpus.bin"], "outputs": ["out/first/last.pt"],
         "rate": 100.0, "units": 1_000_000},
        {"name": "second", "command": ["evaluate"], "inputs": ["out/first/last.pt"], "outputs": ["out/score.json"]},
    ],
    "policy": {"budget": 10.0},
}
SPEC = Spec.read(SPEC_VALUE)
POLICY = SPEC.policy
FAR = NOW + POLICY.lease


def report(phase, step=None, outbox=(), rate=None, done=0, total=None, seconds=None, failure=None):
    return {"phase": phase, "step": step, "outbox": list(outbox), "failure": failure, "seconds": seconds,
            "progress": None if rate is None else {"done": done, "total": total, "rate": rate}}


def failed(sound=True, at=50.0, outbox=()):
    """An agent whose step `first` exited with 3, and whose machine passed the check afterwards or not."""
    return report("failed", "first", outbox, failure={"step": "first", "exit_code": 3, "sound": sound, "at": at,
                                                       "check": None if sound else "python ended with 1: no GPU"})


def seen(answer, cost=0.1, deadline=FAR):
    """A machine the provider lists, whose agent answers with a report, or with the phase alone."""
    return Seen(cost, deadline, report(answer) if isinstance(answer, str) else answer)


def entry(ident, kind="output", state="ready", path="out/first/last.pt", step="first", at=1.0, outputs=None):
    item = {"id": ident, "kind": kind, "state": state, "path": path, "step": step, "at": at, "bytes": 10,
            "sha256": "s", "md5": "m"}
    if outputs is not None:
        item["outputs"] = outputs
    return item


def finished(*steps):
    record = Record()
    for name in steps:
        for output in SPEC.step(name).outputs:
            record = record.kept(entry(name + output, step=name, path=output, outputs=[output]), output, NOW)
    return record


def working(**changes):
    return Memory(machines={"m1": Machine(**{"state": "working", "since": NOW - 60, **changes})})


def checkpoint_kept(at):
    return Record(checkpoints={"out/first/last.pt": {"key": "k", "sha256": "s", "bytes": 10, "step": "first",
                                                     "at": at}})


class DecideTests(unittest.TestCase):
    def decide(self, world, memory=None, record=None, facts=(), spec=SPEC):
        return decide(spec, record or Record(), memory or Memory(), world, list(facts), NOW)

    # Machines

    def test_rents_a_machine_when_none_works_on_the_steps_left(self):
        actions, _ = self.decide({})
        self.assertEqual(actions, [Rent()])

    def test_rents_nothing_more_while_a_machine_works(self):
        actions, _ = self.decide({"m1": seen(report("working", "first"))}, working())
        self.assertEqual(actions, [])

    def test_installs_the_job_on_a_machine_without_it(self):
        actions, memory = self.decide({"m1": seen("empty")})
        self.assertEqual(actions, [Install("m1")])
        self.assertEqual(memory.machines["m1"].state, "installing")

    def test_installs_again_when_the_agent_started_over_and_the_setup_time_runs_on(self):
        memory = working(state="installing", since=NOW - 600)
        actions, memory = self.decide({"m1": seen("empty")}, memory)
        self.assertEqual(actions, [Install("m1")])
        self.assertEqual(memory.machines["m1"].since, NOW - 600)

    def test_takes_up_a_forgotten_machine_where_its_job_is_without_installing_it_again(self):
        actions, memory = self.decide({"m1": seen(report("working", "first"))})
        self.assertEqual(actions, [])
        self.assertEqual(memory.machines["m1"].state, "working")

    def test_starts_the_steps_left_once_the_job_is_installed(self):
        actions, memory = self.decide({"m1": seen("ready")}, working(state="installing"))
        self.assertEqual(actions, [Start("m1")])
        self.assertEqual(memory.machines["m1"].state, "working")

    def test_starts_again_a_job_whose_start_did_not_arrive(self):
        actions, memory = self.decide({"m1": seen("ready")}, working())
        self.assertEqual(actions, [Start("m1")])
        self.assertEqual(memory.machines["m1"].restarts, 1)

    def test_waits_a_while_for_a_machine_that_does_not_answer(self):
        actions, memory = self.decide({"m1": seen(None)}, working(unreachable_since=NOW - 1))
        self.assertEqual(actions, [])
        self.assertIn("m1", memory.machines)

    def test_releases_and_rejects_a_machine_that_stopped_answering_and_rents_another(self):
        actions, memory = self.decide({"m1": seen(None)}, working(unreachable_since=NOW - POLICY.unreachable))
        self.assertEqual(actions, [Release("m1", "it stopped answering", True), Rent()])
        self.assertIn("m1", memory.leaving)

    def test_moves_a_deadline_on_while_little_of_it_is_left_until_it_has_moved(self):
        near = NOW + POLICY.renew - 1
        for _ in range(2):
            actions, _ = self.decide({"m1": seen(report("working", "first"), deadline=near)}, working())
            self.assertEqual(actions, [Extend("m1")])
        actions, _ = self.decide({"m1": seen(report("working", "first"), deadline=NOW + POLICY.lease)}, working())
        self.assertEqual(actions, [])

    # Uploads

    def test_sends_outputs_and_logs_at_once_and_keeps_what_the_machine_sent(self):
        outbox = [entry("o1"), entry("l1", kind="log", state="sent")]
        actions, memory = self.decide({"m1": seen(report("working", "first", outbox))}, working())
        self.assertEqual(actions, [Send("m1", ("o1",)), Keep("m1", ("l1",))])
        self.assertEqual(memory.uploads["o1"], Upload("m1", NOW, 1))

    def test_sends_a_step_checkpoint_at_most_every_sync_interval_while_its_job_runs(self):
        outbox = [entry("c1", kind="checkpoint")]
        actions, _ = self.decide({"m1": seen(report("working", "first", outbox))}, working(), checkpoint_kept(NOW - 10))
        self.assertEqual(actions, [])
        actions, _ = self.decide({"m1": seen(report("working", "first", outbox))}, working(),
                                 checkpoint_kept(NOW - POLICY.sync))
        self.assertEqual(actions, [Send("m1", ("c1",))])

    def test_sends_one_checkpoint_of_a_path_at_a_time(self):
        outbox = [entry("c1", kind="checkpoint", state="sending"), entry("c2", kind="checkpoint", at=2.0)]
        memory = working()
        memory.uploads["c1"] = Upload("m1", NOW - 5, 1)
        actions, _ = self.decide({"m1": seen(report("working", "first", outbox))}, memory)
        self.assertEqual(actions, [])

    def test_sends_a_checkpoint_at_once_from_a_machine_handing_over_or_a_job_that_stopped(self):
        outbox = [entry("c1", kind="checkpoint")]
        for phase, state in (("working", "handing"), ("crashed", "working")):
            actions, _ = self.decide({"m1": seen(report(phase, "first", outbox))}, working(state=state),
                                     checkpoint_kept(NOW - 10))
            self.assertEqual(actions[0], Send("m1", ("c1",)))

    def test_sends_again_an_upload_that_failed_and_ends_the_run_when_it_keeps_failing(self):
        outbox = [entry("o1", state="failed")]
        memory = working()
        memory.uploads["o1"] = Upload("m1", NOW - 5, 1)
        actions, memory = self.decide({"m1": seen(report("working", "first", outbox))}, memory)
        self.assertEqual(actions, [Send("m1", ("o1",))])
        memory.uploads["o1"].attempts = POLICY.send_attempts
        actions, memory = self.decide({"m1": seen(report("working", "first", outbox))}, memory)
        self.assertEqual(actions, [Release("m1", "failed", False)])
        self.assertEqual((memory.outcome, memory.detail),
                         ("failed", f"the upload of out/first/last.pt failed {POLICY.send_attempts} times"))

    def test_sends_again_an_upload_the_store_did_not_keep_although_the_machine_sent_it(self):
        outbox = [entry("o1", state="sent")]
        memory = working()
        memory.uploads["o1"] = Upload("m1", NOW - 5, 1)
        actions, _ = self.decide({"m1": seen(report("working", "first", outbox))}, memory,
                                 facts=[KeepFailed("m1", "o1")])
        self.assertEqual(actions, [Send("m1", ("o1",))])

    def test_sends_again_an_upload_whose_authorization_did_not_arrive(self):
        outbox = [entry("o1", state="ready")]
        memory = working()
        memory.uploads["o1"] = Upload("m1", NOW - 60, 1)
        actions, memory = self.decide({"m1": seen(report("working", "first", outbox))}, memory)
        self.assertEqual(actions, [Send("m1", ("o1",))])
        self.assertEqual(memory.uploads["o1"].attempts, 2)

    def test_sends_again_an_upload_unheard_of_for_too_long(self):
        outbox = [entry("o1", state="sending")]
        memory = working()
        memory.uploads["o1"] = Upload("m1", NOW - POLICY.send - 1, 1)
        actions, _ = self.decide({"m1": seen(report("working", "first", outbox))}, memory)
        self.assertEqual(actions, [Send("m1", ("o1",))])

    # Slow machines

    def looks(self, readings, spec=SPEC, done=0, reported=True):
        """What decide does at each look at m1 at work: given when, on which step, at what rate and how long into
        the step for each look; with reported false, the step has reported no progress at all."""
        memory, looks = working(), []
        for at, step, rate, seconds in readings:
            progress = {"done": done, "total": 1_000_000, "rate": rate} if reported else None
            answer = {**report("working", step, seconds=seconds), "progress": progress}
            actions, memory = decide(spec, Record(), memory, {"m1": seen(answer)}, [], at)
            looks.append(actions)
        return looks

    def test_hands_over_a_machine_below_its_step_rate_for_long_when_a_new_one_saves_time(self):
        warm, slow = POLICY.warmup, POLICY.slow
        self.assertEqual(self.looks([(NOW, "first", 30.0, warm), (NOW + slow - 1, "first", 30.0, warm + slow - 1)]),
                         [[], []])
        self.assertEqual(self.looks([(NOW, "first", 30.0, warm), (NOW + slow, "first", 30.0, warm + slow)]),
                         [[], [Stop("m1")]])

    def test_bears_with_a_slow_machine_near_the_end_of_the_steps(self):
        warm, slow = POLICY.warmup, POLICY.slow
        looks = self.looks([(NOW, "first", 30.0, warm), (NOW + slow, "first", 30.0, warm + slow)], done=999_990)
        self.assertEqual(looks, [[], []])

    def test_adds_up_the_slow_time_from_step_to_step_without_the_time_it_could_not_judge(self):
        spec = Spec.read({**SPEC_VALUE, "steps": [
            {"name": "first", "command": ["train"], "outputs": ["out/a"], "rate": 100.0, "units": 1_000_000},
            {"name": "second", "command": ["prepare"], "inputs": ["out/a"], "outputs": ["out/b"]},
            {"name": "third", "command": ["train"], "inputs": ["out/b"], "outputs": ["out/c"], "rate": 100.0,
             "units": 1_000_000}]})
        warm, half = POLICY.warmup, POLICY.slow / 2
        # Half the time slow on first; a step without a rate; third's warmup; then slow on third.
        readings = [(NOW, "first", 30.0, warm), (NOW + half, "first", 30.0, warm + half),
                    (NOW + half + 60, "second", 30.0, 60), (NOW + 2 * half, "third", 30.0, 60),
                    (NOW + 2 * half + warm, "third", 30.0, warm)]
        third = NOW + 2 * half + warm
        self.assertEqual(self.looks([*readings, (third + half - 1, "third", 30.0, warm + half - 1)], spec),
                         [[]] * 6)
        self.assertEqual(self.looks([*readings, (third + half, "third", 30.0, warm + half)], spec),
                         [[]] * 5 + [[Stop("m1")]])

    def test_counts_the_slow_time_again_from_nothing_once_a_machine_is_seen_at_its_step_rate(self):
        warm, slow = POLICY.warmup, POLICY.slow
        readings = [(NOW, "first", 30.0, warm), (NOW + 600, "first", 90.0, warm + 600),
                    (NOW + 660, "first", 30.0, warm + 660)]
        self.assertEqual(self.looks([*readings, (NOW + 660 + slow - 1, "first", 30.0, warm + 660 + slow - 1)]),
                         [[]] * 4)
        self.assertEqual(self.looks([*readings, (NOW + 660 + slow, "first", 30.0, warm + 660 + slow)]),
                         [[]] * 3 + [[Stop("m1")]])

    def test_takes_a_step_with_a_rate_that_reported_no_progress_by_its_warmup_for_one_going_at_nothing(self):
        warm, slow = POLICY.warmup, POLICY.slow
        looks = self.looks([(NOW, "first", None, warm), (NOW + slow, "first", None, warm + slow)], reported=False)
        self.assertEqual(looks, [[], [Stop("m1")]])

    def test_does_not_judge_a_step_whose_progress_has_not_yet_given_a_rate(self):
        warm, slow = POLICY.warmup, POLICY.slow
        self.assertEqual(self.looks([(NOW, "first", None, warm), (NOW + slow, "first", None, warm + slow)]),
                         [[], []])

    def test_releases_a_machine_handing_over_once_its_job_stopped_and_its_files_are_kept(self):
        memory = working(state="handing", reason="slow", reject=True)
        actions, _ = self.decide({"m1": seen(report("stopped", "first"))}, memory)
        self.assertEqual(actions, [Release("m1", "slow", True), Rent()])

    def test_releases_a_machine_handing_over_when_the_handover_takes_too_long(self):
        memory = working(state="handing", since=NOW - POLICY.handover - 1, reason="slow", reject=True)
        actions, _ = self.decide({"m1": seen(report("working", "first"))}, memory)
        self.assertEqual(actions, [Release("m1", "slow", True), Rent()])

    # Failures

    def test_runs_a_failed_step_again_on_a_machine_that_still_passes_its_check(self):
        actions, memory = self.decide({"m1": seen(failed())}, working())
        self.assertEqual(actions, [Start("m1")])
        self.assertEqual((memory.failures, memory.machines["m1"].failure), ({"first": 1}, 50.0))

    def test_counts_a_failure_once_and_starts_again_when_its_new_start_did_not_arrive(self):
        actions, memory = self.decide({"m1": seen(failed())}, working(failure=50.0))
        self.assertEqual(actions, [Start("m1")])
        self.assertEqual((memory.failures, memory.machines["m1"].restarts), ({}, 1))

    def test_ends_the_run_failed_when_a_step_fails_again_on_a_machine_that_passes_its_check(self):
        memory = working(failure=10.0)
        memory.failures["first"] = 1
        actions, memory = self.decide({"m1": seen(failed())}, memory)
        self.assertEqual(actions, [Release("m1", "failed", False)])
        self.assertEqual((memory.outcome, memory.detail),
                         ("failed", "first failed 2 times on machines that pass their check"))

    def test_rejects_a_machine_that_fails_its_check_after_a_step_and_carries_the_step_on_elsewhere(self):
        memory = working()
        memory.failures["first"] = 1
        actions, memory = self.decide({"m1": seen(failed(sound=False))}, memory)
        self.assertEqual(actions, [
            Release("m1", "it failed its check after first failed: python ended with 1: no GPU", True), Rent()])
        self.assertEqual((memory.failures, memory.outcome), ({"first": 1}, None))

    def test_keeps_a_failed_step_files_before_anything_else(self):
        actions, _ = self.decide({"m1": seen(failed(sound=False, outbox=[entry("l1", kind="log")]))}, working())
        self.assertEqual(actions, [Send("m1", ("l1",))])

    def test_waits_while_the_agent_checks_the_machine_after_a_step_failed(self):
        checking = report("checking", "first", [entry("c1", kind="checkpoint")], seconds=POLICY.install - 1)
        actions, _ = self.decide({"m1": seen(checking)}, working(), checkpoint_kept(NOW - 10))
        self.assertEqual(actions, [Send("m1", ("c1",))])

    def test_rejects_a_machine_whose_check_after_a_failed_step_hangs(self):
        actions, _ = self.decide({"m1": seen(report("checking", "first", seconds=POLICY.install + 1))}, working())
        self.assertEqual(actions, [Release("m1", "its check took too long after first failed", True), Rent()])

    def test_starts_again_a_job_that_stopped_by_itself_and_fails_the_run_when_it_keeps_stopping(self):
        actions, memory = self.decide({"m1": seen(report("crashed", "first"))}, working())
        self.assertEqual(actions, [Start("m1")])
        self.assertEqual(memory.machines["m1"].restarts, 1)
        actions, memory = self.decide({"m1": seen(report("crashed", "first"))}, working(restarts=POLICY.restarts))
        self.assertEqual(actions, [Release("m1", "failed", False)])
        self.assertEqual(memory.detail, "its job stopped by itself (crashed), 3 times on one machine")

    def test_keeps_what_a_machine_holds_before_failing_the_run_for_a_job_that_keeps_stopping(self):
        idle = report("ready", outbox=[entry("c1", kind="checkpoint")])
        actions, memory = self.decide({"m1": seen(idle)}, working(restarts=POLICY.restarts))
        self.assertEqual(actions, [Send("m1", ("c1",))])
        self.assertIsNone(memory.outcome)

    def test_keeps_what_a_job_left_before_starting_it_again(self):
        actions, memory = self.decide({"m1": seen(report("crashed", "first", [entry("c1", kind="checkpoint")]))},
                                      working())
        self.assertEqual(actions, [Send("m1", ("c1",))])
        self.assertEqual(memory.machines["m1"].restarts, 0)

    def test_starts_again_when_the_store_lacks_what_finished_steps_left(self):
        actions, _ = self.decide({"m1": seen("finished")}, working())
        self.assertEqual(actions, [Start("m1")])

    def install_failed(self, ident, memory):
        answer = report("install_failed", failure={"error": "RuntimeError", "detail": "the check failed: no GPU"})
        memory.machines[ident] = Machine("installing", NOW)
        return self.decide({ident: seen(answer)}, memory)

    def test_sends_back_unrejected_a_machine_whose_install_fails_before_any_passed_and_rents_another_instead(self):
        actions, memory = self.install_failed("m1", Memory())
        self.assertEqual(actions, [Release("m1", "its install failed: the check failed: no GPU", False),
                                   Rent(("m1",))])
        self.assertEqual(memory.install_failures, 1)

    def test_rejects_a_machine_whose_install_failed_once_another_passes_it(self):
        _, memory = self.install_failed("m1", Memory())
        actions, memory = self.decide({"m2": seen("ready")}, memory)
        self.assertEqual(actions, [
            Reject("m1", "its install failed: the check failed: no GPU, which another machine of the run passed"),
            Start("m2")])
        self.assertEqual((memory.suspects, memory.installed), ({}, True))

    def test_rejects_a_machine_whose_install_fails_after_another_passed_it(self):
        actions, memory = self.install_failed("m2", Memory(installed=True))
        self.assertEqual(actions, [Release("m2", "its install failed: the check failed: no GPU", True), Rent()])
        self.assertEqual(memory.install_failures, 0)

    def test_ends_the_run_failed_when_the_install_fails_on_machines_and_passes_on_none_rejecting_none(self):
        _, memory = self.install_failed("m1", Memory())
        actions, memory = self.install_failed("m2", memory)
        self.assertEqual(actions, [Release("m2", "failed", False)])
        self.assertEqual(memory.detail, "the install failed or took too long on 2 machines and passed on none")

    def install_slow(self, ident, memory):
        memory.machines[ident] = Machine("installing", NOW - POLICY.install - 1)
        return self.decide({ident: seen("installing")}, memory)

    def test_ends_the_run_failed_when_the_install_fails_or_takes_too_long_on_machines_and_passes_on_none(self):
        _, memory = self.install_failed("m1", Memory())
        actions, memory = self.install_slow("m2", memory)
        self.assertEqual(actions, [Release("m2", "failed", False)])
        self.assertEqual(memory.detail, "the install failed or took too long on 2 machines and passed on none")

    def test_keeps_renting_when_installs_take_too_long_after_another_machine_passed_the_install(self):
        _, memory = self.install_slow("m1", Memory(installed=True))
        actions, memory = self.install_slow("m2", memory)
        self.assertEqual(actions, [Release("m2", "its install took too long", False), Rent(("m1", "m2"))])
        self.assertIsNone(memory.outcome)

    def test_sends_back_unrejected_a_machine_whose_install_takes_too_long_and_rents_it_no_more(self):
        memory = working(state="installing", since=NOW - POLICY.install - 1)
        actions, memory = self.decide({"m1": seen("installing")}, memory)
        self.assertEqual(actions, [Release("m1", "its install took too long", False), Rent(("m1",))])
        actions, _ = self.decide({}, memory)
        self.assertEqual(actions, [Rent(("m1",))])

    def test_waits_while_no_offer_fits(self):
        actions, memory = self.decide({}, facts=[NoOffer()])
        self.assertEqual((actions, memory.waiting_since), ([Rent()], NOW))
        actions, memory = self.decide({}, Memory(waiting_since=NOW - 100 * 3600), facts=[NoOffer()])
        self.assertEqual((actions, memory.waiting_since), ([Rent()], NOW - 100 * 3600))

    def test_ends_the_run_failed_once_no_offer_has_fit_for_as_long_as_its_policy_waits(self):
        spec = replace(SPEC, policy=replace(POLICY, wait=3600.0))
        actions, _ = self.decide({}, Memory(waiting_since=NOW - 3599), facts=[NoOffer()], spec=spec)
        self.assertEqual(actions, [Rent()])
        actions, _ = self.decide({}, Memory(waiting_since=NOW - 3600), facts=[NoOffer()], spec=spec)
        self.assertEqual(actions, [End("failed", "no offer fit for 1.0 hours")])

    def test_ends_the_run_failed_when_renting_keeps_failing_otherwise_than_for_want_of_an_offer(self):
        actions, memory = self.decide({}, facts=[RentFailed("the image did not start")])
        self.assertEqual((actions, memory.rent_failures), ([Rent()], 1))
        _, memory = self.decide({"m1": seen("empty")}, memory)
        self.assertEqual(memory.rent_failures, 0)
        memory = Memory(rent_failures=POLICY.rent_failures - 1)
        actions, memory = self.decide({}, memory, facts=[RentFailed("the image did not start")])
        self.assertEqual(actions, [End("failed", "renting failed 2 times: the image did not start")])

    # The end

    def test_ends_the_run_complete_once_the_store_keeps_every_step_outputs_and_its_machines_are_gone(self):
        actions, memory = self.decide({"m1": seen("finished")}, working(), finished("first", "second"))
        self.assertEqual(actions, [Release("m1", "complete", False)])
        self.assertEqual((memory.outcome, memory.ended), ("complete", False))
        actions, memory = self.decide({}, memory, finished("first", "second"), facts=[Released("m1", 0.2)])
        self.assertEqual(actions, [End("complete", "every step's outputs are in the store")])
        self.assertEqual((memory.ended, memory.spent), (True, 0.2))

    def test_ends_the_run_over_its_budget(self):
        memory = working()
        memory.spent = 9.5
        actions, memory = self.decide({"m1": seen(report("working", "first"), cost=0.6)}, memory)
        self.assertEqual(actions, [Release("m1", "over budget", False)])
        self.assertEqual(memory.detail, "10.10 dollars spent")

    def test_hands_over_every_machine_when_asked_to_stop_and_rents_no_other(self):
        memory = working()
        memory.machines["m2"] = Machine("installing", NOW)
        world = {"m1": seen(report("working", "first")), "m2": seen("installing")}
        actions, memory = self.decide(world, memory, facts=[StopAsked("asked to stop")])
        self.assertEqual(actions, [Stop("m1"), Stop("m2"), Release("m2", "the run stops: asked to stop", False)])
        self.assertEqual((memory.machines["m1"].state, memory.machines["m1"].reject, memory.outcome),
                         ("handing", False, None))

    def test_ends_the_run_stopped_once_its_machines_handed_over_and_are_gone(self):
        memory = working(state="handing", reason="the run stops: asked to stop")
        memory.stopping = "asked to stop"
        actions, memory = self.decide({"m1": seen(report("stopped", "first"))}, memory)
        self.assertEqual(actions, [Release("m1", "the run stops: asked to stop", False)])
        self.assertEqual((memory.outcome, memory.detail), ("stopped", "asked to stop"))
        actions, memory = self.decide({}, memory)
        self.assertEqual(actions, [End("stopped", "asked to stop")])

    def test_releases_a_machine_it_did_not_know_of_once_the_run_has_its_outcome(self):
        memory = Memory(outcome="complete", detail="every step's outputs are in the store")
        actions, memory = self.decide({"m9": seen("ready")}, memory)
        self.assertEqual(actions, [Release("m9", "complete", False)])
        self.assertIn("m9", memory.leaving)

    def test_counts_what_a_machine_cost_once_the_provider_no_longer_lists_it(self):
        actions, memory = self.decide({}, working(cost=1.5))
        self.assertEqual(actions, [Rent()])
        self.assertEqual(memory.spent, 1.5)

    def test_counts_the_dollars_the_provider_reports_for_a_released_machine(self):
        memory = Memory(leaving={"m1": Leaving(NOW - 1, 1.0)})
        _, memory = self.decide({}, memory, facts=[Released("m1", 1.2)])
        self.assertEqual(memory.spent, 1.2)

    def test_asks_again_to_release_a_machine_the_provider_still_lists(self):
        memory = Memory(leaving={"m1": Leaving(NOW - POLICY.unreachable - 1, 1.0)})
        actions, _ = self.decide({"m1": seen(None, cost=1.0)}, memory)
        self.assertEqual(actions, [Release("m1", "still listed after its release", False), Rent()])

    def test_does_nothing_once_the_run_is_over(self):
        actions, _ = self.decide({}, Memory(outcome="complete", ended=True))
        self.assertEqual(actions, [])

    def test_remembers_what_it_decided_across_a_restart(self):
        memory = working(failure=50.0)
        memory.leaving["m0"] = Leaving(NOW - 5, 0.3)
        memory.uploads["o1"] = Upload("m1", NOW - 5, 1, True)
        memory.suspects["m0"] = "its install failed: no GPU"
        memory.stopping = "asked to stop"
        self.assertEqual(Memory.read(memory.write()), memory)

    def test_takes_up_a_memory_another_version_wrote_with_what_this_one_knows_of_it(self):
        written = {**working().write(), "renting": True}
        written["machines"]["m1"]["slow_since"] = NOW - 60
        self.assertEqual(Memory.read(written), working())


if __name__ == "__main__":
    unittest.main()

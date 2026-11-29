"""Carry a run to its end: observe, decide, act, until the run is over.

The controller is the run's only authority. It alone holds the store's key: a
machine gets a presigned URL for each transfer when the transfer is due, on
standard input, and only the controller writes the record, the run's truth, to
the store. Its memory and a log of what it did, events.jsonl, stay in the run's
directory beside spec.json. Whatever it does not expect stops it; started again,
it takes the run up from the record and its memory, and the machines it no
longer watches go back at their deadlines. It stops as well once the store's key
would not outlast a URL it gives, so that whatever gives it its keys starts it
again with new ones. A request to stop the run, the file `stop` in the
directory, ends the run once its machines have handed over what they hold.
"""

import hashlib
import io
import json
import math
import tarfile
import time
from pathlib import Path

from .decide import KeepFailed, Memory, NoOffer, Released, RentFailed, Seen, Spent, StopAsked, decide
from .provider import RentError, Unreachable
from .record import Record
from .spec import Spec

AGENT = '"$HOME/.job-runner/bootstrap.sh" {command}'
SHIP = 'mkdir -p "$HOME/.job-runner" && tar -x -C "$HOME/.job-runner"'
MACHINE_FILES = ("agent.py", "bootstrap.sh")
# The file in a run's directory that asks the run to stop, with why: {"reason": ...}.
STOP = "stop"
# The shell's exit code for a command it cannot find, as the agent's entry before it is shipped.
NOT_FOUND = 127
# Seconds a command on a machine may take: a status answers at once, and the first command may install uv and Python.
STATUS_SECONDS, COMMAND_SECONDS = 120, 600


def digest(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1 << 20):
            checksum.update(chunk)
    return checksum.hexdigest(), Path(path).stat().st_size


def etag(parts):
    """The store's ETag for an object sent whole, [[0, MD5]], or in parts, [[number, MD5], ...]."""
    if len(parts) == 1 and parts[0][0] == 0:
        return parts[0][1]
    return f"{hashlib.md5(b''.join(bytes.fromhex(md5) for _, md5 in parts)).hexdigest()}-{len(parts)}"


def machine_files():
    """The agent and its entry, as the tarball the first command unpacks on a machine."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        for name in MACHINE_FILES:
            bundle.add(Path(__file__).with_name(name), arcname=name)
    return archive.getvalue()


class Controller:
    def __init__(self, directory, provider, store, clock=time.time, sleep=time.sleep):
        self.directory = Path(directory)
        self.spec = Spec.load(self.directory / "spec.json")
        self.provider, self.store, self.clock, self.sleep = provider, store, clock, sleep
        path = self.directory / "memory.json"
        self.memory = Memory.read(json.loads(path.read_text()) if path.exists() else None)
        saved = store.read(self.key("record.json"))
        self.record = Record.read(json.loads(saved) if saved else None)
        self.facts, self.reports, self.code, self.unlisted = [], {}, None, False

    def key(self, relative):
        return f"{self.spec.prefix}/{relative}"

    def event(self, name, **details):
        with (self.directory / "events.jsonl").open("a") as log:
            log.write(json.dumps({"at": round(self.clock(), 3), "event": name, **details}) + "\n")

    def save(self):
        temporary = self.directory / ".memory.json"
        temporary.write_text(json.dumps(self.memory.write(), indent=1) + "\n")
        temporary.replace(self.directory / "memory.json")

    def missing(self):
        """The files the steps read that the store does not hold."""
        return [item["path"] for item in self.spec.files if self.store.size(item["key"]) != item["bytes"]]

    def key_lasts(self):
        """Whether the store's key outlasts a URL given now."""
        return self.store.expires is None or self.store.expires - self.clock() >= self.spec.policy.url

    def check(self):
        """What would keep the run from starting now, found without renting or writing anything."""
        problems = [] if (self.directory / self.spec.code).is_file() else [f"there is no {self.spec.code}"]
        problems += [f"the store lacks {path}" for path in self.missing()]
        if not self.key_lasts():
            problems.append(f"the store's key expires within {self.spec.policy.url:g} seconds")
        if self.provider.machines(self.spec.name) is None:
            problems.append("the provider does not list the machines")
        return problems

    def prepare(self):
        """Put the code in the store, and check it holds every file the steps read, before renting anything."""
        sha256, size = digest(self.directory / self.spec.code)
        self.code = {"key": self.key(f"code/{sha256}.tar.gz"), "sha256": sha256, "bytes": size}
        if self.store.size(self.code["key"]) != size:
            self.store.upload(self.code["key"], self.directory / self.spec.code)
        if missing := self.missing():
            raise SystemExit(f"the store lacks what the steps read: {', '.join(missing)}")

    def run(self):
        """Carry the run until it is over, True; False when the store's key runs out first."""
        self.prepare()
        self.event("controlling", finished=self.record.finished(self.spec))
        while not self.memory.ended:
            if not self.key_lasts():
                self.event("key_running_out", expires=self.store.expires)
                return False
            self.tick()
            if not self.memory.ended:
                self.sleep(self.spec.policy.tick)
        return True

    def tick(self):
        rows = self.provider.machines(self.spec.name)
        if rows is None:
            # Nothing is known of the machines without the provider's list; look again next time.
            if not self.unlisted:
                self.event("unlisted")
            self.unlisted = True
            return
        self.unlisted = False
        world = {}
        for row in rows:
            ident = row["id"]
            asked = not self.memory.outcome and ident not in self.memory.leaving
            world[ident] = Seen(row["cost"], row["deadline"], self.status(ident) if asked else None)
        facts, self.facts = self.facts, []
        stop = self.directory / STOP
        if stop.exists():
            facts.append(StopAsked(json.loads(stop.read_text())["reason"]))
        actions, self.memory = decide(self.spec, self.record, self.memory, world, facts, self.clock())
        for action in actions:
            # Each action has the method of its name: Rent, rent; Keep, keep.
            getattr(self, type(action).__name__.lower())(action)
        self.save()

    # Commands on a machine

    def remote(self, ident, command, data, seconds=COMMAND_SECONDS):
        """Run a command on a machine: its exit code and output, or None when the machine does not answer."""
        try:
            return self.provider.run(ident, command, data, seconds)
        except Unreachable:
            return None

    def ask(self, ident, command, payload=None):
        """Run an agent command: its answer, or None when the machine did not answer or the agent refused."""
        data = None if payload is None else json.dumps(payload).encode()
        seconds = STATUS_SECONDS if command == "status" else COMMAND_SECONDS
        ran = self.remote(ident, AGENT.format(command=command), data, seconds)
        if ran is None:
            self.event("unanswered", machine=ident, command=command)
            return None
        code, output = ran
        if command == "status" and code == NOT_FOUND:
            # No agent there yet, and so nothing of the job.
            return {"phase": "empty"}
        lines = output.strip().splitlines()
        answer = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else None
        if code or answer is None or "error" in answer:
            self.event("refused", machine=ident, command=command, exit_code=code,
                       error=(answer or {}).get("error"), detail=(answer or {}).get("detail"))
            return None
        return answer

    def status(self, ident):
        report = self.ask(ident, "status")
        if report is not None:
            if ident not in self.reports and report.get("gpus"):
                self.event("machine", machine=ident, gpus=report["gpus"], disk_free=report.get("disk_free"))
            self.reports[ident] = report
        return report

    def entry(self, ident, id_):
        return next(item for item in self.reports[ident]["outbox"] if item["id"] == id_)

    # Actions

    def rent(self, action):
        try:
            ident, dollars = self.provider.rent(self.spec.name, self.spec.provider, self.spec.policy.lease / 3600,
                                                action.avoid)
        except RentError as error:
            self.event("rent_failed", detail=str(error))
            self.facts.append(RentFailed(str(error)))
            if error.dollars:
                self.facts.append(Spent(error.dollars))
            return
        if dollars:
            self.facts.append(Spent(dollars))
        if ident is None:
            if self.memory.waiting_since is None:
                self.event("waiting", reason="no offer fits")
            self.facts.append(NoOffer())
        else:
            self.event("rented", machine=ident)

    def install(self, action):
        shipped = self.remote(action.machine, SHIP, machine_files())
        if shipped is None or shipped[0]:
            self.event("unanswered" if shipped is None else "refused", machine=action.machine, command="ship")
            return
        url = self.store.presign("GET", self.code["key"], self.spec.policy.url)
        code = {"url": url, "sha256": self.code["sha256"], "bytes": self.code["bytes"]}
        payload = {"code": code, "setup": [list(item) for item in self.spec.setup],
                   "check": [list(item) for item in self.spec.check]}
        if self.ask(action.machine, "install", payload) is not None:
            self.event("installing", machine=action.machine)

    def start(self, action):
        seconds = self.spec.policy.url
        files = [{**item, "url": self.store.presign("GET", item["key"], seconds)}
                 for item in self.record.fetch(self.spec)]
        steps = [{"name": step.name, "command": list(step.command), "environment": step.environment,
                  "outputs": list(step.outputs)}
                 for step in self.record.remaining(self.spec)]
        payload = {"files": files, "steps": steps, "check": [list(item) for item in self.spec.check],
                   "rate_seconds": self.spec.policy.rate_window}
        if self.ask(action.machine, "start", payload) is not None:
            self.event("started", machine=action.machine, steps=[step["name"] for step in steps], files=len(files))

    def send(self, action):
        seconds, uploads = self.spec.policy.url, []
        for id_ in action.ids:
            entry = self.entry(action.machine, id_)
            key = self.key(Record.key(entry))
            # A store takes at most 10,000 parts of an upload.
            size = max(min(self.spec.policy.part_bytes, self.store.max_put), math.ceil(entry["bytes"] / 10_000))
            if entry["bytes"] <= size:
                uploads.append({"id": id_, "url": self.store.presign("PUT", key, seconds)})
                continue
            upload = self.store.start_upload(key)
            uploads.append({"id": id_, "upload": upload, "parts": [
                {"number": number, "start": start, "length": min(size, entry["bytes"] - start),
                 "url": self.store.presign("PUT", key, seconds, {"partNumber": number, "uploadId": upload})}
                for number, start in enumerate(range(0, entry["bytes"], size), 1)
            ]})
        if self.ask(action.machine, "send", {"uploads": uploads}) is not None:
            self.event("sending", machine=action.machine, files=len(uploads))

    def keep(self, action):
        kept, named = [], {item["key"] for item in self.record.checkpoints.values()}
        for id_ in action.ids:
            entry = self.entry(action.machine, id_)
            key = self.key(Record.key(entry))
            # The ETag names the bytes: an upload already finished, as before a restart, is not finished twice,
            # and an older file at the key is not taken for this one.
            expected = etag(entry["etags"])
            if entry.get("upload") and self.store.etag(key) != expected:
                try:
                    self.store.finish_upload(key, entry["upload"], entry["etags"])
                except (OSError, ValueError):
                    # As for an upload the store no longer knows; the file goes again.
                    pass
            if self.store.etag(key) != expected:
                self.event("keep_failed", machine=action.machine, kind=entry["kind"], step=entry["step"])
                self.facts.append(KeepFailed(action.machine, id_))
                continue
            self.record = self.record.kept(entry, key, self.clock())
            kept.append(entry)
        if kept:
            written = json.dumps(self.record.write()).encode()
            self.store.write(self.key("record.json"), written)
            # A copy beside the memory, for `job-runner status`; the store's is the truth.
            (self.directory / "record.json").write_bytes(written)
            # A checkpoint the record no longer names, as a newer one took its place, is fetched no more.
            for key in named - {item["key"] for item in self.record.checkpoints.values()}:
                try:
                    self.store.delete(key)
                except OSError:
                    # Left in the store, unnamed; the run goes on from the record.
                    pass
            for entry in kept:
                # The seconds the machine took to send the file, which the ticks between its events do not tell.
                self.event("kept", machine=action.machine, kind=entry["kind"], step=entry["step"],
                           path=entry["path"], bytes=entry["bytes"], seconds=entry.get("seconds"))
            self.ask(action.machine, "forget", {"ids": [entry["id"] for entry in kept]})

    def stop(self, action):
        if self.ask(action.machine, "stop") is not None:
            self.event("stopping", machine=action.machine)

    def extend(self, action):
        deadline = self.provider.extend(action.machine, self.spec.policy.lease / 3600)
        self.event("extended" if deadline is not None else "unextended", machine=action.machine, deadline=deadline)

    def release(self, action):
        if action.reject:
            self.provider.reject(action.machine, action.reason)
        dollars = self.provider.release(action.machine)
        self.facts.append(Released(action.machine, dollars))
        self.event("released", machine=action.machine, reason=action.reason, rejected=action.reject,
                   dollars=dollars)

    def reject(self, action):
        self.provider.reject(action.machine, action.reason)
        self.event("rejected", machine=action.machine, reason=action.reason)

    def end(self, action):
        self.event("ended", outcome=action.outcome, detail=action.detail, dollars=round(self.memory.spending(), 4))

---
name: job-runner
description: Prepare and manage jobs on rented machines with the job-runner CLI. Use when writing a job-runner spec.json, checking prerequisites or offers, or starting, monitoring, resuming, or stopping a run.
---

# job-runner

Use `job-runner --help` for setup and options. To use the CLI directly from a checkout, run `./bin/job-runner`.

## Prepare a run

1. Give each new run its own directory, `name` (the machine label), and `store.prefix`. Put `spec.json` and the code archive identified by `code.path` in that directory. For the schema, see `job_runner/spec.py` in the job-runner checkout.
2. Define the machine requirements under `provider` and the commands in `steps`, in execution order. Declare each step's inputs and outputs. Inputs must come from `files` already in the store or from earlier steps. Review `policy.budget`, the spending threshold in USD for starting shutdown, and `policy.wait`, how many seconds a run without a machine waits for a matching offer. Both default to none: no spending cap, and waiting without end.
3. Write each step's command to the contract under "What a step's command does for the run" in `job_runner/agent.py`: report progress, keep checkpoints, save on SIGTERM, and redo nothing when run again. A step without kept checkpoints starts over on every new machine. Give a step `rate` and `units` so that a slow machine is replaced. A step with a rate that reports no progress by `policy.warmup` counts as going at nothing.
4. Run `job-runner check DIRECTORY` to check the archive, input files, storage credential lifetime, and provider access without renting or writing data. Resolve any reported problems. Where the provider supports it, `job-runner offers DIRECTORY` shows matching offers before renting.

## Run and monitor

Start the controller as the service that `job-runner --help` shows, with `systemd-run` and `Restart=on-failure`, so that it outlives your shell and starts again after it stops. It can rent and renew billable machines, and a stopped controller leaves them billing until their lease ends. From another shell, use `job-runner status DIRECTORY` to see completed steps, machines still in use or being returned, spending, and recent events.

`run` exits with code `75` when the storage credential is about to expire. Renew the credential and run the command again with the same directory to resume.

## Stop and confirm return

Use `job-runner stop DIRECTORY` to request a stop. Keep the controller running so it can handle the request and return the machines. Use `job-runner status DIRECTORY` to confirm `over` is `true` and read the `outcome`. For scripts, `job-runner wait DIRECTORY` waits for `over` and exits successfully when the outcome is `complete`.

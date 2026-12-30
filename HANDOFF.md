# Handoff: Route D lifecycle, Route F projection contract and the shared job layer

This note records the operational contract that code comments and tests rely
on. Read it before changing `cae_route_d.py`, `cae_fit_jobs.py`,
`cae_jobs.py` or packaging a release.

## Two calling contracts

Route D has exactly one implementation,
`cae_surrogate_advisor/cae_route_d.py`; Route F fit jobs live in
`cae_fit_jobs.py`; both share the process layer in `cae_jobs.py`. They are
reachable in two ways:

| Caller | Error behaviour | Typical environment |
|---|---|---|
| Direct module call (`import cae_surrogate_advisor.cae_route_d`) | every public function returns a dict; failures are `{"error": ..., ...details}` | Linux training containers, CLI scripts, smoke tests |
| MCP tool call (`cae_server` tool) | the same dict is adapted to the SDK's `ToolError` channel | agent sessions with the `mcp` SDK installed |

The direct path is a production path, not a test-only shortcut: a PhysicsNeMo
training container needs torch but not the MCP SDK. Tests therefore assert the
dict contract against the module, and assert the `ToolError` adaptation only
when the SDK is importable. CI has a dedicated `smoke-no-mcp` Ubuntu job that
installs `requirements-core.txt` + torch CPU, installs the package with
`--no-deps`, asserts `importlib.util.find_spec("mcp") is None`, and runs the
full smoke suite.

## Process model

`run_training` (Route D training) and `fit_surrogate(wait=False)` (Route F
fit) are the only entry points that start a process. Planning, scaffolding
and synchronous fits never start one. Both write the same `job.json`
schema through `cae_jobs.py`: `kind` is `route_d_training` (absent in files
written before v0.28, which `job_kind` reads as Route D) or `route_f_fit`;
`result.json`, the detach rules, pid identity, `_finalize`, `_status_payload`
and `cancel_training` are shared. `run_training` and `import_fit_result`
refuse a job directory of the other kind.

| Platform | Launch | Survives agent exit? |
|---|---|---|
| POSIX | `start_new_session=True` | yes |
| Windows | try `DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB`, then `DETACHED_PROCESS`, then `CREATE_NEW_PROCESS_GROUP` | first two: yes; process group: no, console close terminates it |

`job.json` records the mode actually used in `detach.mode` and the answer in
`detach.survives_agent_exit`. Do not assume a Windows job outlives the agent
when the mode is `process_group`.

`run_training(runner=...)` decides *where* `train.py` runs. `native` uses the
advisor's interpreter and is an explicit development fallback (NVIDIA
distributes PhysicsNeMo as a container). `docker` writes `config.docker.json`
(job at `/work`, data read-only at `/data`, an entrypoint outside the job at
`/entry`) and
starts `docker run --rm --name <container> [--gpus ...] --ipc=host -v ...
-w /work <physicsnemo image> python /work/train.py ...` with the same detach
rules; the recorded pid is the Docker CLI, and `job.json.runner` carries
`{mode, image, image_source, gpus, container, executable, config}`, where
`image_source` is `parameter` (the `image=` argument of `run_training`),
`env` (`CAE_DOCKER_IMAGE`) or `default` (the route's image). Docker is the
official Route D path: `auto` uses the resolved image only when the daemon
answers *and* that image is already local
(`route_feasibility["D"].execution_mode == "docker"`); it never pulls and
never falls back to native. A reachable daemon without the image, or an
unusable daemon, is an error naming the pull command or `docker.install_hint`
(`route_feasibility["D"].recommended_runner` is `docker`).
`runner="docker"` is the explicit path that may pull; `runner="native"` is
an explicit development fallback. `route_feasibility["D"].docker.pull_command`
and `env_probe`'s `docker.recommended_image` follow the same precedence. The thread caps in the
generated `train.py` read the cgroup quota (`cpu.max`, v1 `cfs_quota_us`) or
the affinity mask and leave the libraries alone when neither is visible.

## Process identity and cancellation

`job.json` stores `pid` and `pid_create_time` (Windows `GetProcessTimes`,
Linux `/proc/<pid>/stat` starttime). `job_status` treats a `running` job as
finished when the pid is gone or the creation time no longer matches, which
closes the pid-reuse hole that used to leave jobs `running` forever. Old job
files without `pid_create_time` still work: the check is skipped.

`cancel_training(job_dir, timeout=10, force=False)` terminates a live job
(SIGTERM then SIGKILL on POSIX, `taskkill` escalation on Windows), marks it
`cancelled`, and finalizes an already-exited job instead. On Windows the call
is bounded by `timeout` plus at most two `taskkill` invocations (each capped
at 5 s) and a 2 s forced wait; a nonzero `taskkill` exit code skips the
graceful wait instead of polling for the full timeout. `run_training`
removes a stale `result.json` before starting, so a failed retry can never
look completed.

Two honesty rules: a job whose `pid_create_time` is unknown (the process
exited before the stamp could be read) cannot be told from a recycled pid, so
`cancel_training` refuses unless `force=True`; and an async job's exit code
is never observed by this process, so `job_status` / `cancel_training` report
`returncode: null` for it rather than inventing 0 or 1.

`run_training` applies the same rule: when a job says `running` but the
process is gone, it finalizes that attempt with `returncode: null` and starts
a new one in the same call, returning the new pid with
`note: "previous process was gone; restarted"`.

`fit_surrogate(wait=False)` on the same directory applies it too: a `running`
fit whose process is gone is finalized with `returncode: null` and restarted
in the same call (`note: "previous fit process was gone; restarted"`); a
`cancelled` attempt restarts; `completed` / `not_deployable` directories are
refused because the package is already there (use a new `output`). A stale
`result.json` / `progress.json` is removed before every start.

## Training entrypoint contract

The entrypoint implements `run(config)` or `main(config)` and writes into the
job directory:

```text
checkpoint.pt      torch state_dict
architecture.json  builder, input/output schema, input ranges, example input
metrics.json       deployable (bool), max_rel_l2
result.json        written by the generated runner: completed / not_deployable / error
```

`metrics.deployable: false` propagates to `import_fit_result` as
`status: "not_deployable"` and `deployable: false`; the checkpoint is still
importable for inspection. A fit that fails validation never becomes an
`ok` package.

## Return keys

The state key is `status`, never `state`. `scaffolded`, `running`,
`completed`, `not_deployable`, `failed` and `cancelled` are the only values.
Poll `job_status` until `status` leaves `running`; a job is `completed` or
`not_deployable` only after the entrypoint wrote a valid `result.json`.

`run_training`, `job_status` and `cancel_training` share one status payload:

| Key | Meaning |
|---|---|
| `status` | job state (see above) |
| `kind` | `route_d_training` or `route_f_fit` (resolved by `job_kind`; missing in pre-v0.28 files) |
| `job_dir`, `pid`, `pid_create_time` | identity; `pid_create_time` guards against pid reuse |
| `alive` | `true` only while `status` is `running` and the process exists |
| `attempt` | 1-based count of starts (`run_training` / `fit_surrogate(wait=False)`) |
| `started_at`, `finished_at` | ISO timestamps; `finished_at` is `null` while running |
| `returncode` | process exit code, or `null` when it was never observed (async exit, stale finalize) |
| `imported_to` | package path after a successful `import_fit_result` |
| `detach` | `{mode, survives_agent_exit}` actually used on this platform |
| `runner` | `null` before the first start, then `{mode: "native"}` or `{mode: "docker", image, image_source, gpus, container, executable, config}` |
| `note` | optional human hint (`still running after Ns`, `previous process was gone; restarted`, ...) |
| `progress` | optional, when the entrypoint writes `progress.json`: `epoch`, `epochs`, `epoch_time_s`, `elapsed_s`, `loss`, `val_loss`, plus the advisor-derived `projected_total_s = epoch_time_s * epochs`. For a Route F job it is the fitter's `route_<label>/progress.json` (`phase`, `samples_done`, `samples_total`, `substeps`, `t_solve`, ...) |
| `fit` | Route F only (`job_status`): `fit_summary` - while running `status` plus `progress`; once finished the fit result, compact by default or the full `result.json` in `report` mode |
| `package_dir` | Route F, once finished: the exported package inside the job directory |
| `next` | `"import_fit_result"` once `status` is `completed` / `not_deployable` (Route D); `"job_status"` on the start payload of a Route F job, absent afterwards because the fit already exported its package |

`job_status` adds `log_tail` and `result` (`{status, deployable, architecture,
error}` for Route D and `{status, deployable, package_dir, fit_dir, error}`
for Route F in compact mode; the full `job` and `result` objects in `report`
mode). `cancel_training` returns the same payload with `note` explaining
what happened (`job is not running`, `process already exited`, `process did
not stop within the timeout`).

`import_fit_result` returns the importer's result plus `job_dir`,
`output_dir` and `returncode`:

| Key | Meaning |
|---|---|
| `status` | `ok`, `not_deployable` or `error` |
| `model_type` | always `neural_operator` |
| `architecture` | from `architecture.json` |
| `load_verified`, `parameter_count`, `forward_smoke` | what the importer actually checked |
| `validation` | `metrics.json` as reported by the entrypoint (compact mode drops it) |
| `exports.pt` | `{status: "source", path, sha256, dtype, validation, runtime}` |
| `builder`, `builder_file`, `torch_version` | how the model was reconstructed |
| `deployable` | copied from the job result when known |
| `warning` | present for `not_deployable` |
| `builder_error` | `{error, error_type}` when the builder fails on a `not_deployable` job; the status stays `not_deployable` |
| `error_tail` | present on `error` |

Every public function can also return `{"error": ..., ...details}` (direct
call) or raise `ToolError` (MCP call); nothing is signalled through a
`status` value.

## Portable package

`import_fit_result` writes a `neural_operator` package:
`model/checkpoint.pt`, `model/architecture.json`, `model/selected_model.json`,
`inference/load_model.py`, `inference/predict.py`, metadata and validation.
`metadata/manifest.json` records `exports.pt` with `status: "source"`, the
checkpoint SHA-256, tensor dtype, reported validation and
`runtime: "torch"`. The importer verifies checkpoint load and a forward smoke
test, but the reported `max_rel_l2` is the training entrypoint's number.

## Route F (projection ROM) contract

Route F is the second executable route that is not a sampled-dataset fit.
`fit_surrogate(route="F", data_dir=<.mat | .npz | .red | dir>)` runs
`scripts/route_fits/route_f_projection.py` in a subprocess (the MCP process
never imports pyMOR) and packages the result as `continuous_lti_state_space`
through the same exporter as Route C LTI.

### Synchronous or job

By default the fit is synchronous: the call blocks for up to `timeout`
seconds and the truth budget is half of it. `fit_surrogate(route="F", ...,
output=<job dir>, wait=False, timeout=0)` instead records the validated
request in `<job dir>/job.json` (`kind: route_f_fit`), writes `fit_job.py`
next to it and starts it detached; `output` is required and nothing goes
through a temp directory. The child runs `cae_fitting._execute_fit` and
`_present_fit(..., "report")` with the server interpreter, writes
`result.json` and exits. Directory: `job.json`, `fit_job.py`, `fit.log`,
`route_f/progress.json`, `result.json`, `surrogate_package_f/`. Read it with
`job_status` (`fit`, `progress`, `package_dir`; no import step), stop it with
`cancel_training`. The restart rules are the ones under *Process identity and
cancellation*.

### Truth budget

`cae_fitting._truth_budget` resolves the budget before the fitter starts:
`truth_budget_seconds=` in `params` (`explicit_parameter`; must stay below a
synchronous `timeout`), else half of `timeout` for a synchronous call
(`half_of_timeout`), else `DEFAULT_TRUTH_BUDGET` = 900 s for a job
(`fixed_default`; it mirrors `route_f_projection._DEFAULT_TRUTH_BUDGET` and a
test keeps them equal). Both come back as `truth_budget_seconds` /
`truth_budget_rule` on the fit result; the fitter's own
`projection.truth_substeps_rule` (`wall_clock_budget` / `explicit_parameter`
/ `exact_reference`) says how the substep count was chosen from that budget.

| `params` key | Default | Meaning |
|---|---|---|
| `method` | `krylov` | `krylov` (scipy only), `irka` (pyMOR) or `both` |
| `orders` | `24,48,72` | candidate ladder; `g0_audit.next_step` proposes powers of two below the full order for small systems, `24,48,72,96` otherwise |
| `shift` / `shifts` | `0` | Krylov shifts; a singular default falls back to the dominant stable pole and records `shift_rule` |
| `horizon` | `6 / slowest stable pole` | explicit seconds override; `horizon_factor` and `steps` (600) shape the default |
| `deployable_rel_l2` | `1e-4` | selection threshold; the smallest order under it wins |
| `irka_projection` | `orth` | `orth` leaves `E != I`; the fitter returns to standard form and rejects `cond(E) > 1e12` |
| `irka_dense_limit` / `irka_stage_factor` | 3000 / 2.0 | larger systems run IRKA on a Krylov stage basis |

Return keys added on top of the shared fit payload (`status`, `route`,
`method`, `model_type`, `validation`, `exports`, `package_dir`):

| Key | Meaning |
|---|---|
| `metrics.order_scan` | every candidate: `order`, `method`, `stable`, `max_rel_l2`, `mean_rel_l2`, `seconds`, `spectral_abscissa`, optional `error` / `irka` (`converged`, `iterations`, `conv_crit_last`, `reduced_e_condition_number`) |
| `metrics.projection` | `shifts`, `shift_rule`, `horizon`, `steps`, `dt`, `horizon_rule`, `poles_source`, `steps_requested`, `dt_rule`, `samples_per_fastest_period`, `steps_capped`, `fastest_pole_source`, `reference_discretization` (`exact_zoh_expm` / `bdf2_substeps`), `truth`, `truth_substeps_per_sample`, `truth_substeps_rule` (`exact_reference` / `wall_clock_budget` / `explicit_parameter`), `truth_substeps_capped`, `truth_budget_seconds`, `truth_t_solve`, `truth_t_factor`, `truth_budget_exceeded`, `truth_seconds`, `reference_error_estimate`, `orders_dropped`, `deployable_vetoes`, `stage_order` |
| `metrics.official_comparison` | `status` (`compared` / `no_vendor_baseline` / `missing`), `vendors[]` (name, order, `simulated`, `max_rel_l2`, nominal fidelity) and `best_max_rel_l2` |
| `metrics.dead_inputs` | zero columns of `B`; `channels[]` marks them `dead_input: true`, `selected_order: 0` |
| `metrics.fom` | full order, input/output counts, sparsity, `E_form`, standardization |
| `metrics.train_metrics` | `implicit_euler_deviates_from_package_by`, `dt_times_max_abs_pole`, `validation_scheme`, `validation_rel_l2`, `validation_effective_relative_l2`, `reference_error_estimate`, `truth_substeps_per_sample`, `truth_substeps_rule`, `truth_budget_seconds`, `truth_seconds`, `deployable_threshold`, `candidates`, `failed_candidates`, `total_seconds` |
| `deployables` | `LTI_ROM.mo` copied into `package/model/` |

The packaged `domain_guard` is `time_domain_only`: the ROM reproduces the
unit-step response on `[0, horizon]`; no amplitude range was sampled, so
amplitude linearity is the caller's check. `validation` is the selected
candidate's exact-ZOH rollout against `reference_discretization` on the
full-order model (`exact_zoh_expm` up to 1000 states, otherwise
`bdf2_substeps`: second-order BDF2 on `dt / truth_substeps_per_sample`,
started by two backward-Euler half steps, one sparse solve per substep).
`effective_relative_l2 = max_rel_l2 + reference_error_estimate` is the
number the deployable threshold is compared against; the estimate is the
same BDF2 rollout on the selected ROM versus its exact ZOH, and it is a
veto when it exceeds half the threshold or could not be computed.
`deployable_vetoes` therefore comes from `samples_per_fastest_period < 10`
or from the reference estimate; `implicit_euler_deviates_from_package_by`
is informational only (it describes a Modelica integrator that defaults to
implicit Euler). `fit_model.json` is written next to `progress.json`,
whose last `phase` is one of `load` / `basis` / `truth` / `rollout` /
`fit_complete` / `export` / `done` / `failed`; `run_fitter` attaches it to
the error payload when the fitter is killed by the timeout.

## Release hygiene

Setuptools never prunes `build/`. Before cutting a release, delete `build/`,
`dist/` and `*.egg-info/`, or build from a clean `git archive`; otherwise
modules removed in an earlier version are packaged next to the current ones.

CI type-checks with the newest mypy and numpy, not the lower bounds in the
requirements files. Run the same check in a scratch environment
(`python -m pip install --upgrade mypy numpy`) before pushing, so a new
typeshed release does not surface for the first time in CI.

Push the commit to `master` and wait for every CI job (including
`wheel-install`) to be green before creating the tag. v0.22.0, v0.23.0 and
v0.23.1 were tagged on red CI because the development machine had every
optional library installed; the local run alone is not the release gate.

## Not in scope

Route D ships no built-in trainers and no model zoo: the model family belongs
to PhysicsNeMo. `physicsnemo-discover` proposes the live-verified menu, the
user confirms one family, and the official example is adapted into a project
`training_entrypoint` (the dev-machine Pump case used a hand-written
entrypoint; that is the intended extension path). `scaffold_training`
requires `training_entrypoint` and a confirmed `architecture` label (`auto`
is rejected); `run_training(runner="docker")` is the official execution path.

Route F is executable for first-order state-space matrices only. Parametric
or nonlinear operators (POD-Galerkin / LSPG with hyper-reduction, pyMOR
greedy sampling) remain plan-level: they need the solver environment.

"""Route D Docker runner, thread limits, time-axis precheck and MGN template.

Docker is replaced by a fake CLI that records its argv and re-executes the
container command with this interpreter, so the whole chain (probe ->
scaffold -> run(runner="docker") -> status -> cancel / import inside the
"image") runs on machines without Docker.  Real container and GPU flags are
verified on the development machine.
"""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

import test_route_d
from smoke_lib import cae_runtime, mcp_mod, np

from cae_surrogate_advisor import cae_docker
from cae_surrogate_advisor import cae_route_d as route_d

HAVE_TORCH = cae_runtime.installed("torch")
HAVE_PYVISTA = importlib.util.find_spec("pyvista") is not None

# A stand-in for the docker CLI: answers the probe, translates container
# paths back to the host with the -v mounts, and runs the command here.
FAKE_DOCKER = r'''import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

state = Path(__file__).resolve().parent / "state"
state.mkdir(exist_ok=True)
args = sys.argv[1:]
if args[:1] == ["version"]:
    print("24.0.7")
    sys.exit(0)
if args[:1] == ["images"]:
    if (state / "custom_image").exists():
        print("nvcr.io/nvidia/physicsnemo/physicsnemo-norne:26.03")
    if not (state / "no_image").exists():
        print("nvcr.io/nvidia/physicsnemo/physicsnemo:26.03")
    print("<none>:<none>")
    print("alpine:latest")
    sys.exit(0)
if args[:1] == ["kill"]:
    with (state / "kills.txt").open("a", encoding="utf8") as handle:
        handle.write((args[1] if len(args) > 1 else "") + "\n")
    sys.exit(0)
if args[:1] != ["run"]:
    sys.exit(125)

mounts = {}
workdir = None
gpus = None
index = 1
while index < len(args):
    token = args[index]
    if token in ("--rm", "--ipc=host"):
        index += 1
    elif token == "--name":
        index += 2
    elif token == "--gpus":
        gpus = args[index + 1]
        index += 2
    elif token in ("-w", "--workdir"):
        workdir = args[index + 1]
        index += 2
    elif token == "-v":
        match = re.match(r"^(.*):(/[^:]*)(?::(ro|rw))?$", args[index + 1])
        if not match:
            sys.exit(125)
        mounts[match.group(2)] = match.group(1)
        index += 2
    elif token == "-e":
        key, _, value = args[index + 1].partition("=")
        os.environ[key] = value
        index += 2
    else:
        break
image = args[index]
command = args[index + 1:]


def translate(value):
    for container, host in sorted(
        mounts.items(), key=lambda item: -len(item[0])
    ):
        if value == container:
            return host
        if value.startswith(container + "/"):
            return str(Path(host) / value[len(container) + 1:])
    return value


def walk(value):
    if isinstance(value, str):
        return translate(value) if value.startswith("/") else value
    if isinstance(value, list):
        return [walk(item) for item in value]
    if isinstance(value, dict):
        return {key: walk(item) for key, item in value.items()}
    return value


command = [translate(item) for item in command]
if "--config" in command:
    source = Path(command[command.index("--config") + 1])
    if source.is_file():
        translated = state / f"config.{int(time.time() * 1000)}.json"
        translated.write_text(json.dumps(
            walk(json.loads(source.read_text(encoding="utf-8-sig"))), indent=2
        ), encoding="utf8")
        command[command.index("--config") + 1] = str(translated)
if command and command[0] == "python":
    command[0] = sys.executable
cwd = translate(workdir) if workdir else None
with (state / "calls.jsonl").open("a", encoding="utf8") as handle:
    handle.write(json.dumps({
        "image": image, "gpus": gpus, "workdir": workdir, "cwd": cwd,
        "mounts": mounts, "command": command,
    }) + "\n")
sys.exit(subprocess.run(command, cwd=cwd).returncode)
'''


def _wait_until(predicate, timeout=90.0, interval=0.2):
    deadline = time.time() + timeout
    value = predicate()
    while not value and time.time() < deadline:
        time.sleep(interval)
        value = predicate()
    return value


def _finished(job_dir):
    state = route_d.job_status(str(job_dir))
    return state if state.get("status") != "running" else None


_MGN_PROBE = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("route_d_mgn_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    operator = module._import_operator()
except Exception as exc:
    print("ERR:" + type(exc).__name__ + ": " + str(exc))
    sys.exit(0)
print("OK:" + operator.__name__)
"""


def _probe_mgn_operator(template_path):
    """Resolve MeshGraphNet in a subprocess; returns (class name or None, error).

    The suite process must not import the GPU stack: a torch/physicsnemo
    import here would make the remaining checks depend on it and hide the
    very failure this probe is meant to name.
    """
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        [sys.executable, "-c", _MGN_PROBE, str(template_path)], timeout=300,
    )
    lines = [line.strip() for line in str(stdout or "").splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if last.startswith("OK:"):
        return last[3:], ""
    if last.startswith("ERR:"):
        return None, last[4:]
    tail = (str(stderr or "").strip() or str(stdout or "").strip())[-400:]
    return None, f"probe returncode {returncode}: {tail}"


class _FakeDocker:
    """Puts a fake ``docker`` first on PATH and resets the probe cache."""

    def __init__(self, work: Path):
        self.bin = work / "fake_docker_bin"
        self.bin.mkdir(parents=True, exist_ok=True)
        script = self.bin / "fake_docker.py"
        script.write_text(FAKE_DOCKER, encoding="utf8")
        self.state = self.bin / "state"
        if sys.platform == "win32":
            shim = self.bin / "docker.cmd"
            shim.write_text(
                f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf8"
            )
        else:
            shim = self.bin / "docker"
            shim.write_text(
                f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n',
                encoding="utf8",
            )
            mode = shim.stat().st_mode
            shim.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self._old_path: str | None = None

    def __enter__(self) -> "_FakeDocker":
        self._old_path = os.environ.get("PATH")
        os.environ["PATH"] = str(self.bin) + os.pathsep + (self._old_path or "")
        cae_docker.reset_cache()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._old_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = self._old_path
        cae_docker.reset_cache()

    def calls(self) -> list[dict[str, Any]]:
        path = self.state / "calls.jsonl"
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf8").splitlines()
            if line.strip()
        ]

    def kills(self) -> list[str]:
        path = self.state / "kills.txt"
        if not path.is_file():
            return []
        return [line for line in path.read_text(encoding="utf8").split()
                if line.strip()]


def _write_npz(path: Path, n_samples=8, n_points=30, n_params=2, n_channels=2):
    rng = np.random.default_rng(11)
    coords = rng.normal(size=(n_points, 3))
    mu = rng.uniform(-1.0, 1.0, size=(n_samples, n_params))
    targets = np.zeros((n_samples, n_points, 1, n_channels))
    for index in range(n_samples):
        targets[index, :, 0, 0] = 1.5 + 0.4 * mu[index, 0] - 0.2 * coords[:, 2]
        targets[index, :, 0, 1] = -0.5 + 0.7 * mu[index, 1] * np.tanh(coords[:, 1])
    np.savez(
        path, coords=coords, mu=mu, y=targets,
        field_names=np.array(["disp_x", "stress_vm"]),
        input_names=np.array(["thickness", "angle"]),
    )
    return path


THREAD_ENTRY = test_route_d.NO_TORCH_ENTRY.replace(
    '    job = Path(config["job_dir"])\n',
    '    job = Path(config["job_dir"])\n'
    '    (job / "thread_env.json").write_text(json.dumps({\n'
    '        name: os.environ.get(name)\n'
    '        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")\n'
    '    }), encoding="utf8")\n',
).replace("import json\n", "import json\nimport os\n", 1)


def run(ctx):
    work = ctx.work
    check = ctx.check

    # Pure helpers: no CLI involved.
    names = cae_docker.parse_images_output(
        "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03\n<none>:<none>\n"
        "alpine:latest\nalpine:latest\n\n"
    )
    container = cae_docker.container_name(Path(work / "My Job (1)"), 3)
    argv = cae_docker.run_argv(
        "docker", "img:1", [(work, "/work", "rw")], "/work", "job",
        "none", {"B": "2", "A": "1"}, ["python", "train.py"],
    )
    gpu_argv = cae_docker.run_argv(
        "docker", "img:1", [], "/work", "job", "all", None, ["true"],
    )
    check("docker helpers build argv without a shell",
          names == [
              "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03", "alpine:latest"
          ]
          and container.startswith("cae-route-d-My-Job--1-3-")
          and all(ch.isalnum() or ch in "_.-" for ch in container)
          and argv[:2] == ["docker", "run"]
          and "--gpus" not in argv
          and "--gpus" in gpu_argv
          and argv[argv.index("-v") + 1] == f"{os.path.abspath(work)}:/work:rw"
          and argv[argv.index("-e") + 1:argv.index("-e") + 4:2]
              == ["A=1", "B=2"]
          and argv[-5:] == ["-w", "/work", "img:1", "python", "train.py"],
          json.dumps({"names": names, "container": container, "argv": argv}))

    # No docker CLI at all: structured answers, never a traceback.
    real_which = cae_docker.docker_executable
    cae_docker.docker_executable = lambda: None
    cae_docker.reset_cache()
    try:
        status = cae_docker.docker_status()
        feasibility = cae_runtime.route_feasibility()["D"]
        mode, docker_info, note = route_d._select_runner("docker")
        probe = mcp_mod.env_probe(response_format="compact")
        missing_dir = work / "route_d_no_docker"
        entry = work / "no_docker_entry.py"
        entry.write_text(
            test_route_d.NO_TORCH_ENTRY if not HAVE_TORCH
            else test_route_d.ROUTE_D_ENTRY,
            encoding="utf8",
        )
        route_d.scaffold_training(
            data_dir=str(ctx.fx["route_b_lowrank"]), output=str(missing_dir),
            architecture="custom", training_entrypoint=str(entry),
        )
        refused = route_d.run_training(str(missing_dir), runner="docker")
        auto_mode, _auto_docker, auto_note = route_d._select_runner("auto")
        check("docker-less machine reports missing instead of failing",
              status.get("status") == "missing"
              and "install_hint" in status
              and feasibility.get("feasible_via_docker") is False
              and feasibility.get("docker", {}).get("status") == "missing"
              and feasibility.get("feasible")
              == feasibility.get("feasible_native")
              and feasibility.get("execution_mode") == (
                  "native" if feasibility.get("feasible_native") else None
              )
              and mode == "" and docker_info is not None
              and docker_info.get("status") == "missing" and note == ""
              and probe.get("docker_available") is False
              and probe.get("docker_daemon_reachable") is False
              and probe.get("docker", {}).get("status") == "missing"
              and (("docker CLI was not found" in str(probe.get("docker_note")))
                   if not feasibility.get("feasible_native")
                   else "runs natively" in str(probe.get("docker_note")))
              and "error" in refused
              and "Docker is not usable" in str(refused.get("error"))
              and refused.get("docker", {}).get("status") == "missing"
              and auto_mode == "native"
              and (feasibility.get("feasible_native")
                   or "Docker is not usable" in auto_note),
              json.dumps({
                  "feasibility": feasibility, "refused": refused,
                  "auto": [auto_mode, auto_note],
              })[:600])
    finally:
        cae_docker.docker_executable = real_which
        cae_docker.reset_cache()

    no_mode_note = mcp_mod._docker_note(
        {"D": {
            "feasible": False, "feasible_native": False,
            "feasible_via_docker": False, "execution_mode": None,
            "missing_min": ["torch", "physicsnemo"],
            "docker": {"status": "missing", "image": "img:1",
                       "image_present": False, "pull_command": "docker pull img:1"},
        }},
    )
    check("docker note explains a machine with no runnable mode",
          "no runnable mode" in no_mode_note
          and "torch, physicsnemo" in no_mode_note
          and "docker CLI was not found" in no_mode_note,
          no_mode_note)

    # The fake CLI: probe, run, status, import and cancel inside the "image".
    with _FakeDocker(work) as fake:
        probe = mcp_mod.env_probe(response_format="compact", refresh_docker=True)
        docker = probe.get("docker") or {}
        feasibility = cae_runtime.route_feasibility(refresh_docker=True)["D"]
        check("env_probe sees a reachable daemon and the PhysicsNeMo image",
              docker.get("status") == "ok"
              and docker.get("image_present") is True
              and "physicsnemo:26.03" in str(docker.get("physicsnemo_images"))
              and probe.get("execution_modes", {}).get("D")
              == ("native" if feasibility.get("feasible_native") else "docker")
              and feasibility.get("feasible") is True
              and feasibility.get("feasible_via_docker") is True
              and feasibility.get("docker", {}).get("image_present") is True,
              json.dumps({"docker": docker, "feasibility": feasibility})[:500])

        entry = work / "docker_entry.py"
        entry.write_text(
            test_route_d.ROUTE_D_ENTRY if HAVE_TORCH
            else test_route_d.NO_TORCH_ENTRY,
            encoding="utf8",
        )
        job_dir = work / "route_d_docker_job"
        route_d.scaffold_training(
            data_dir=str(ctx.fx["route_b_lowrank"]), output=str(job_dir),
            architecture="custom", training_entrypoint=str(entry),
        )
        launched = route_d.run_training(str(job_dir), runner="docker")
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8-sig"))
        runner_info = dict(job.get("runner") or {})
        docker_config = (
            json.loads((job_dir / "config.docker.json").read_text(
                encoding="utf-8-sig"))
            if (job_dir / "config.docker.json").is_file() else {}
        )
        check("run_training(runner='docker') records image, container and mounts",
              launched.get("status") == "running"
              and launched.get("runner") == runner_info
              and runner_info.get("mode") == "docker"
              and str(runner_info.get("image", "")).endswith("physicsnemo:26.03")
              and str(runner_info.get("container", "")).startswith("cae-route-d-")
              and runner_info.get("gpus") == "all"
              and runner_info.get("executable")
              and runner_info.get("image_source") == "default"
              and docker_config.get("job_dir") == "/work"
              and docker_config.get("data_dir") == "/data"
              and docker_config.get("training_entrypoint")
              == "/entry/docker_entry.py"
              and docker_config.get("host_job_dir") == str(job_dir),
              json.dumps({"launched": launched, "config": docker_config})[:600])
        state = _wait_until(lambda: _finished(job_dir)) \
            or route_d.job_status(str(job_dir))
        calls = fake.calls()
        first_call = calls[0] if calls else {}
        check("the container command ran the job through the mounts",
              state.get("status") in ("completed", "not_deployable")
              and first_call.get("gpus") == "all"
              and first_call.get("workdir") == "/work"
              and first_call.get("cwd") == str(job_dir)
              and first_call.get("mounts", {}).get("/work") == str(job_dir)
              and first_call.get("mounts", {}).get("/data")
              == str(ctx.fx["route_b_lowrank"])
              and first_call.get("mounts", {}).get("/entry") == str(work)
              and str(job_dir / "train.py") in first_call.get("command", [])
              and (job_dir / "result.json").is_file()
              and json.loads((job_dir / "result.json").read_text(
                  encoding="utf-8-sig")).get("status")
              in ("completed", "not_deployable"),
              (job_dir / "train.log").read_text(errors="replace")[-500:]
              if (job_dir / "train.log").is_file() else json.dumps(first_call))

        # N5: an explicit image= overrides the route default end to end.
        custom_image = "nvcr.io/nvidia/physicsnemo/physicsnemo-norne:26.03"
        custom_dir = work / "route_d_docker_job_custom_image"
        route_d.scaffold_training(
            data_dir=str(ctx.fx["route_b_lowrank"]), output=str(custom_dir),
            architecture="custom", training_entrypoint=str(entry),
        )
        calls_before = len(fake.calls())
        launched_custom = route_d.run_training(
            str(custom_dir), runner="docker", image=custom_image,
        )
        custom_job = json.loads(
            (custom_dir / "job.json").read_text(encoding="utf-8-sig")
        )
        custom_info = dict(custom_job.get("runner") or {})
        custom_call = _wait_until(
            lambda: (fake.calls()[calls_before:]
                     if len(fake.calls()) > calls_before else None), 30
        )
        check("run_training(image=...) overrides the route's default image",
              launched_custom.get("status") == "running"
              and custom_info.get("mode") == "docker"
              and custom_info.get("image") == custom_image
              and custom_info.get("image_source") == "parameter"
              and custom_call
              and custom_call[0].get("image") == custom_image
              and custom_call[0].get("mounts", {}).get("/work")
              == str(custom_dir),
              json.dumps({"launched": launched_custom, "runner": custom_info,
                          "calls": custom_call})[:600])

        package = work / "surrogate_package_route_d_docker"
        imported = route_d.import_fit_result(str(job_dir), output=str(package))
        if HAVE_TORCH:
            request = work / "docker_request.json"
            response = work / "docker_response.json"
            request.write_text(json.dumps({
                "inputs": {"x": [[1.0, 2.0]]}, "ood_policy": "error",
            }), encoding="utf8")
            rc, out = ctx.run([
                str(package / "inference" / "predict.py"),
                "--package", str(package),
                "--request", str(request),
                "--out", str(response),
            ])
            prediction = (
                json.loads(response.read_text(encoding="utf-8-sig"))
                if response.is_file() else {}
            )
            check("a docker-trained job imports inside the image and predicts",
                  imported.get("status") == "ok"
                  and imported.get("load_verified") is True
                  and "imported inside image" in str(imported.get("note"))
                  and any("import_neural_operator.py" in " ".join(
                      call.get("command", [])) for call in fake.calls())
                  and rc == 0
                  and abs(prediction.get("outputs", {}).get(
                      "y", [[0.0]])[0][0] + 2.5) < 1e-5,
                  json.dumps(imported)[:300] + " | " + out[-300:])
        else:
            check("a docker-trained job import reports the missing torch runtime",
                  imported.get("status") == "error"
                  and "torch" in imported.get("missing_libraries", []),
                  json.dumps(imported)[:300])

        native_ok = bool(feasibility.get("feasible_native"))
        mode, _info, note = route_d._select_runner("auto")
        check("runner='auto' prefers the native stack when it is complete",
              (mode == "native") if native_ok else (
                  mode == "docker" and "running inside Docker image" in note),
              json.dumps({"native_ok": native_ok, "mode": mode, "note": note}))
        real_feasibility = cae_runtime.route_feasibility

        def _no_native(refresh_docker: bool = False) -> dict[str, Any]:
            # What route_feasibility would return on a machine without the
            # native stack: execution_mode follows the image, not the
            # (complete) stack of the machine running the tests.
            routes = dict(real_feasibility(refresh_docker=refresh_docker))
            route_d_status = routes["D"]
            routes["D"] = {
                **route_d_status, "feasible_native": False,
                "missing_min": ["torch", "physicsnemo"],
                "execution_mode": (
                    "docker"
                    if route_d_status.get("feasible_via_docker")
                    and route_d_status["docker"].get("image_present")
                    else None
                ),
            }
            return routes

        cae_runtime.route_feasibility = _no_native
        try:
            mode, info, note = route_d._select_runner("auto")
        finally:
            cae_runtime.route_feasibility = real_feasibility
        check("runner='auto' falls back to the image when the stack is missing",
              mode == "docker" and (info or {}).get("status") == "ok"
              and "running inside Docker image" in note
              and "torch" in note and "physicsnemo:26.03" in note,
              json.dumps({"mode": mode, "note": note}))

        # Daemon reachable but the image is not pulled: auto must stay
        # native (no implicit multi-GB download) and say how to proceed.
        (fake.state / "no_image").write_text("", encoding="utf8")
        cae_docker.reset_cache()
        try:
            no_image_docker = cae_docker.docker_status()
            no_image_feasibility = _no_native(refresh_docker=True)["D"]
            cae_runtime.route_feasibility = _no_native
            try:
                mode, info, note = route_d._select_runner("auto")
            finally:
                cae_runtime.route_feasibility = real_feasibility
            note_text = mcp_mod._docker_note({"D": no_image_feasibility})
            check(
                "runner='auto' never pulls: a reachable daemon without the "
                "image stays native",
                no_image_docker.get("status") == "ok"
                and no_image_docker.get("image_present") is False
                and no_image_feasibility.get("feasible") is True
                and no_image_feasibility.get("feasible_native") is False
                and no_image_feasibility.get("feasible_via_docker") is True
                and no_image_feasibility.get("execution_mode") is None
                and no_image_feasibility.get("docker", {}).get("image_present")
                is False
                and mode == "native" and info is None
                and "not pulled" in note
                and no_image_docker["pull_command"] in note
                and "runner='docker'" in note
                and "not pulled" in note_text
                and no_image_docker["pull_command"] in note_text,
                json.dumps({
                    "docker": no_image_docker,
                    "feasibility": no_image_feasibility,
                    "auto": [mode, note], "note": note_text,
                })[:700])
        finally:
            (fake.state / "no_image").unlink(missing_ok=True)
            cae_docker.reset_cache()

        # N5: auto follows the resolved image, not only the route default.
        norne = "nvcr.io/nvidia/physicsnemo/physicsnemo-norne:26.03"
        old_env_image = os.environ.get("CAE_DOCKER_IMAGE")
        try:
            os.environ.pop("CAE_DOCKER_IMAGE", None)
            check("resolve_image: argument > CAE_DOCKER_IMAGE > default",
                  cae_docker.resolve_image("a:1") == ("a:1", "parameter")
                  and cae_docker.resolve_image(None)
                  == (cae_docker.DEFAULT_IMAGE, "default"))
            os.environ["CAE_DOCKER_IMAGE"] = "b:2"
            check("resolve_image: CAE_DOCKER_IMAGE beats the default",
                  cae_docker.resolve_image(None) == ("b:2", "env")
                  and cae_docker.resolve_image("a:1") == ("a:1", "parameter"))
        finally:
            if old_env_image is None:
                os.environ.pop("CAE_DOCKER_IMAGE", None)
            else:
                os.environ["CAE_DOCKER_IMAGE"] = old_env_image

        (fake.state / "custom_image").write_text("", encoding="utf8")
        cae_docker.reset_cache()
        try:
            cae_runtime.route_feasibility = _no_native
            try:
                mode, info, note = route_d._select_runner("auto", image=norne)
            finally:
                cae_runtime.route_feasibility = real_feasibility
            check("auto uses a non-default image that is already local",
                  mode == "docker" and (info or {}).get("status") == "ok"
                  and norne in note,
                  json.dumps({"mode": mode, "note": note}))
            (fake.state / "custom_image").unlink(missing_ok=True)
            cae_docker.reset_cache()
            cae_runtime.route_feasibility = _no_native
            try:
                mode, info, note = route_d._select_runner("auto", image=norne)
                mode_default, _info_default, note_default = \
                    route_d._select_runner("auto")
            finally:
                cae_runtime.route_feasibility = real_feasibility
            check("auto stays native when the requested image is not pulled",
                  mode == "native" and info is None
                  and "not pulled" in note
                  and f"docker pull {norne}" in note,
                  json.dumps({"mode": mode, "note": note}))
            check("auto still uses the route default when it is local",
                  mode_default == "docker"
                  and "physicsnemo:26.03" in note_default,
                  json.dumps({"mode": mode_default, "note": note_default}))
        finally:
            (fake.state / "custom_image").unlink(missing_ok=True)
            cae_docker.reset_cache()

        slow_entry = work / "docker_slow_entry.py"
        slow_entry.write_text(test_route_d.SLOW_ENTRY, encoding="utf8")
        slow_dir = work / "route_d_docker_slow"
        route_d.scaffold_training(
            data_dir=str(ctx.fx["route_b_lowrank"]), output=str(slow_dir),
            architecture="custom", training_entrypoint=str(slow_entry),
        )
        route_d.run_training(str(slow_dir), runner="docker")
        slow_job = json.loads(
            (slow_dir / "job.json").read_text(encoding="utf-8-sig")
        )
        started = _wait_until(lambda: (slow_dir / "started.txt").is_file(), 30)
        cancelled = route_d.cancel_training(str(slow_dir), timeout=20)
        check("cancel_training stops a docker job by container name",
              bool(started)
              and cancelled.get("status") == "cancelled"
              and slow_job.get("runner", {}).get("container") in fake.kills()
              and not (slow_dir / "result.json").exists()
              and cancelled.get("alive") is False,
              json.dumps({"started": bool(started), "cancelled": cancelled,
                          "kills": fake.kills()})[:500])

    # Native run: thread pools follow the CPU allowance, preset values win.
    thread_entry = work / "thread_entry.py"
    thread_entry.write_text(THREAD_ENTRY, encoding="utf8")
    old_omp = os.environ.get("OMP_NUM_THREADS")
    old_mkl = os.environ.get("MKL_NUM_THREADS")
    old_cgroup = os.environ.get("CAE_CGROUP_ROOT")
    os.environ["OMP_NUM_THREADS"] = "3"
    os.environ.pop("MKL_NUM_THREADS", None)
    os.environ.pop("CAE_CGROUP_ROOT", None)

    def _thread_run(name: str) -> tuple[dict, dict, dict]:
        thread_dir = work / name
        route_d.scaffold_training(
            data_dir=str(ctx.fx["route_b_lowrank"]), output=str(thread_dir),
            architecture="custom", training_entrypoint=str(thread_entry),
        )
        launched = route_d.run_training(str(thread_dir), wait=True, timeout=180)
        result = (
            json.loads((thread_dir / "result.json").read_text(encoding="utf-8-sig"))
            if (thread_dir / "result.json").is_file() else {}
        )
        env_dump = (
            json.loads((thread_dir / "thread_env.json").read_text(encoding="utf-8-sig"))
            if (thread_dir / "thread_env.json").is_file() else {}
        )
        return launched, dict(result.get("runtime") or {}), env_dump

    try:
        # No allowance visible: affinity (POSIX) or nothing (Windows); the
        # libraries keep their defaults instead of being pinned to one thread.
        plain, plain_rt, plain_env = _thread_run("route_d_threads")
        # A cgroup v2 quota of four CPUs caps every pool at four.
        fake_cgroup = work / "fake_cgroup"
        fake_cgroup.mkdir(exist_ok=True)
        (fake_cgroup / "cpu.max").write_text("400000 100000\n", encoding="utf8")
        os.environ["CAE_CGROUP_ROOT"] = str(fake_cgroup)
        limited, limited_rt, limited_env = _thread_run("route_d_threads_cgroup")
    finally:
        for name, old in (("OMP_NUM_THREADS", old_omp), ("MKL_NUM_THREADS", old_mkl),
                          ("CAE_CGROUP_ROOT", old_cgroup)):
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
    affinity = plain_rt.get("affinity_cpus")
    limited_expected = 4 if not isinstance(affinity, int) or affinity >= 4 else affinity
    check("route d runner caps thread pools without overriding the caller",
          plain.get("status") in ("completed", "not_deployable")
          and plain.get("returncode") == 0
          and plain_rt.get("cgroup_cpu_quota") is None
          and plain_rt.get("thread_pools") == (
              affinity if isinstance(affinity, int) and affinity > 0 else None)
          and plain_env.get("OMP_NUM_THREADS") == "3"
          and plain_env.get("MKL_NUM_THREADS") == (
              str(affinity) if isinstance(affinity, int) and affinity > 0 else None)
          and limited.get("status") in ("completed", "not_deployable")
          and limited_rt.get("cgroup_cpu_quota") == 4
          and limited_rt.get("thread_pools") == limited_expected
          and limited_env.get("OMP_NUM_THREADS") == "3"
          and limited_env.get("MKL_NUM_THREADS") == str(limited_expected),
          json.dumps({"plain": plain_rt, "plain_env": plain_env,
                      "limited": limited_rt, "limited_env": limited_env,
                      "status": [plain.get("status"), limited.get("status")]}))

    # time_index="all" precheck.
    from cae_surrogate_advisor.scripts import route_d_precheck

    data_npz = _write_npz(work / "mgn_data.npz")
    npz_check = route_d_precheck.check(data_npz)
    npz_scaffold = route_d.scaffold_training(
        data_dir=str(data_npz), output=str(work / "precheck_npz_job"),
        architecture="mgn", params="time_index=all",
    )
    check("time_index='all' precheck treats an npz as one shared time axis",
          npz_check.get("status") == "unsupported"
          and npz_check.get("layout") == "npz"
          and npz_scaffold.get("status") == "scaffolded"
          and npz_scaffold.get("precheck", {}).get("status") == "unsupported"
          and "warning" not in npz_scaffold,
          json.dumps(npz_scaffold)[:300])
    if HAVE_PYVISTA:
        import pyvista as pv  # noqa: PLC0415

        stamps = (
            ("disp", "0.010"), ("disp", "0.120"),
            ("stress_vm", "0.010"), ("stress_vm", "0.120"),
        )

        def _write_vtp_samples(root, count, skip=()):
            for index in range(count):
                sample_dir = root / f"case_{index}"
                sample_dir.mkdir(parents=True)
                mesh = pv.PolyData(
                    np.arange(36, dtype=np.float32).reshape(12, 3) / 10.0
                )
                for field, stamp in stamps:
                    if (index, stamp) in skip:
                        continue
                    mesh.point_data[f"{field}_t{stamp}"] = np.full(
                        12, float(index), dtype=np.float32
                    )
                mesh.save(str(sample_dir / "case.vtp"))
                (sample_dir / "params.json").write_text(
                    json.dumps({"thickness": 1.0 + index}), encoding="utf8"
                )
            return root

        bad_root = _write_vtp_samples(
            work / "precheck_bad", 3, skip={(2, "0.120")}
        )
        bad = route_d_precheck.check(bad_root)
        scaffold_bad = route_d.scaffold_training(
            data_dir=str(bad_root), output=str(work / "precheck_bad_job"),
            architecture="mgn", params="time_index=all",
        )
        ok_root = _write_vtp_samples(work / "precheck_ok", 3)
        scaffold_ok = route_d.scaffold_training(
            data_dir=str(ok_root), output=str(work / "precheck_ok_job"),
            architecture="mgn", params="time_index=all",
        )
        check("time_index='all' precheck blocks samples with different steps",
              bad.get("status") == "inconsistent"
              and bad.get("sample_count") == 3
              and bad.get("time_count") == 2
              and bad.get("reference_times") == [0.01, 0.12]
              and [row.get("sample") for row in bad.get("inconsistent") or []]
                  == ["case_2"]
              and (bad.get("inconsistent") or [{}])[0].get("missing") == [0.12]
              and "same time steps" in str(scaffold_bad.get("error"))
              and "case_2" in str(scaffold_bad.get("error"))
              and "t=0.12" in str(scaffold_bad.get("error"))
              and scaffold_bad.get("precheck", {}).get("status")
                  == "inconsistent"
              and not (work / "precheck_bad_job" / "job.json").exists(),
              json.dumps({"bad": bad, "scaffold": scaffold_bad})[:500])
        check("time_index='all' precheck passes aligned samples",
              scaffold_ok.get("status") == "scaffolded"
              and scaffold_ok.get("precheck", {}).get("status") == "ok"
              and scaffold_ok["precheck"].get("time_count") == 2
              and scaffold_ok["precheck"].get("fields") == ["disp", "stress_vm"]
              and scaffold_ok["precheck"].get("reference_field_times")
                  == {"disp": [0.01, 0.12], "stress_vm": [0.01, 0.12]}
              and scaffold_ok["precheck"].get("scan", {}).get("method") == "xml_tags"
              and scaffold_ok["precheck"].get("scan", {}).get("fallback_samples") == []
              and scaffold_ok["precheck"].get("field_inconsistent") == []
              and "warning" not in scaffold_ok
              and (work / "precheck_ok_job" / "entry_mgn.py").is_file(),
              json.dumps(scaffold_ok)[:300])
        check("time_index='all' precheck names the field behind each missing step",
              [(row["sample"], row["field"], row["kind"], row["missing"])
               for row in bad.get("field_inconsistent") or []]
                  == [("case_2", "disp", "missing_step", [0.12]),
                      ("case_2", "stress_vm", "missing_step", [0.12])]
              and "field 'disp' missing t=0.12" in str(scaffold_bad.get("error"))
              and "field 'stress_vm' missing t=0.12" in str(scaffold_bad.get("error")),
              json.dumps({"fields": bad.get("field_inconsistent"),
                          "error": scaffold_bad.get("error")})[:500])
    else:
        check("time_index='all' precheck blocks samples with different steps",
              None, "pyvista required")
        check("time_index='all' precheck passes aligned samples",
              None, "pyvista required")

    # Built-in MGN template.
    mgn_params = (
        "epochs=1;message_passing_steps=2;n_hidden=16;n_layers=1;"
        "k_neighbors=4;device=cpu;deployable_rel_rmse=0.05"
    )
    mgn_dir = work / "route_d_mgn"
    mgn_scaffold = route_d.scaffold_training(
        data_dir=str(data_npz), output=str(mgn_dir),
        architecture="mgn", params=mgn_params,
    )
    requirements = (
        (mgn_dir / "requirements.txt").read_text(encoding="utf8")
        if (mgn_dir / "requirements.txt").is_file() else ""
    )
    mgn_config = (
        json.loads((mgn_dir / "config.json").read_text(encoding="utf-8-sig"))
        if (mgn_dir / "config.json").is_file() else {}
    )
    mgn_custom_dir = work / "route_d_mgn_custom"
    mgn_custom = route_d.scaffold_training(
        data_dir=str(data_npz), output=str(mgn_custom_dir),
        architecture="mgn", training_entrypoint=str(entry),
    )
    check("route d built-in mgn scaffold",
          mgn_scaffold.get("status") == "scaffolded"
          and mgn_scaffold.get("executable") is True
          and (mgn_dir / "entry_mgn.py").is_file()
          and all(name in requirements for name in (
              "nvidia-physicsnemo", "warp-lang<1.13", "torch-geometric",
              "torch-scatter"))
          and mgn_config.get("architecture") == "mgn"
          and mgn_config.get("params", {}).get("k_neighbors") == 4
          and "MeshGraphNet" in str(mgn_scaffold.get("architecture_guidance"))
          and mgn_custom.get("executable") is True
          and not (mgn_custom_dir / "entry_mgn.py").exists()
          and str(mgn_custom.get("training_entrypoint", "")).endswith(
              "docker_entry.py"),
          json.dumps({"scaffold": mgn_scaffold.get("status"),
                      "requirements": requirements,
                      "custom": mgn_custom.get("training_entrypoint")}))

    if HAVE_TORCH:
        spec = importlib.util.spec_from_file_location(
            "route_d_mgn_template",
            cae_runtime.scripts_dir() / "route_d_templates" / "mgn.py",
        )
        assert spec is not None and spec.loader is not None
        template = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(template)
        rng = np.random.default_rng(3)
        points = rng.normal(size=(20, 3))
        edges = template._knn_edges(points, 4)
        pairs = set(map(tuple, edges.T.tolist()))
        symmetric = all((target, source) in pairs for source, target in pairs)
        features = template._edge_features(points, edges)
        complete = template._knn_edges(points, 50)
        try:
            template._knn_edges(points[:1], 4)
            single_error = ""
        except ValueError as exc:
            single_error = str(exc)
        check("mgn k-NN graph is symmetric, loop-free and k-bounded",
              edges.shape[0] == 2 and edges.dtype == np.int64
              and 80 <= edges.shape[1] <= 160
              and symmetric and not np.any(edges[0] == edges[1])
              and complete.shape[1] == 380
              and "at least two points" in single_error,
              json.dumps({"edges": int(edges.shape[1]),
                          "complete": int(complete.shape[1]),
                          "single": single_error}))
        check("mgn edge features carry displacement and distance",
              features.shape == (edges.shape[1], 4)
              and bool(np.all(np.isfinite(features)))
              and bool(np.allclose(
                  np.linalg.norm(features[:, :3], axis=1), features[:, 3]))
              and bool(np.all(features[:, 3] > 0)),
              str(features.shape))
        operator_name, operator_error = _probe_mgn_operator(
            cae_runtime.scripts_dir() / "route_d_templates" / "mgn.py")
        # Which runtime is missing depends on the machine (CI's no-mcp job
        # has torch but no physicsnemo; others lack torch_scatter).
        missing_runtime_named = any(
            name in operator_error
            for name in ("physicsnemo", "torch_scatter", "torch_geometric",
                         "MeshGraphNet")
        )
        check("mgn template resolves MeshGraphNet or names the missing runtime",
              operator_name == "MeshGraphNet" or missing_runtime_named,
              (operator_name or operator_error)[:200])
        if operator_name is None:
            check("mgn template trains and exports end to end",
                  None, operator_error[:160])
        else:
            mgn_job = work / "route_d_mgn_job"
            route_d.scaffold_training(
                data_dir=str(data_npz), output=str(mgn_job),
                architecture="mgn", params=mgn_params,
            )
            route_d.run_training(str(mgn_job))
            wait_started = time.time()
            state = _wait_until(lambda: _finished(mgn_job), 600) \
                or route_d.job_status(str(mgn_job))
            waited_s = round(time.time() - wait_started, 1)
            arch = (
                json.loads((mgn_job / "architecture.json").read_text(
                    encoding="utf-8-sig"))
                if (mgn_job / "architecture.json").is_file() else {}
            )
            log = (
                (mgn_job / "train.log").read_text(errors="replace")[-600:]
                if (mgn_job / "train.log").is_file() else ""
            )
            result_path = mgn_job / "result.json"
            result_error_tail = ""
            if result_path.is_file():
                try:
                    result_payload = json.loads(
                        result_path.read_text(encoding="utf-8-sig"))
                    result_error_tail = str(
                        result_payload.get("error")
                        or (result_payload.get("validation") or {}).get("warning")
                        or ""
                    )[-800:]
                except (OSError, ValueError) as exc:
                    result_error_tail = f"result.json unreadable: {exc}"
            arch_ok = arch.get("architecture") == "mgn" \
                and arch.get("builder") == "entry_mgn:build_model"
            graph_ok = arch.get("graph", {}).get("construction") == "knn" \
                and arch.get("graph", {}).get("k_neighbors") == 4
            check("mgn template trains and writes the delivery contract",
                  state.get("status") in ("completed", "not_deployable")
                  and arch_ok and graph_ok
                  and (mgn_job / "checkpoint.pt").is_file()
                  and (mgn_job / "data_stats.pt").is_file(),
                  json.dumps({
                      "status": state.get("status"), "runner": state.get("runner"),
                      "returncode": state.get("returncode"),
                      "arch_ok": arch_ok, "graph_ok": graph_ok,
                      "checkpoint": (mgn_job / "checkpoint.pt").is_file(),
                      "data_stats": (mgn_job / "data_stats.pt").is_file(),
                      "result_error_tail": result_error_tail,
                      "log_tail": log[-400:], "waited_s": waited_s,
                  }))
            if state.get("status") in ("completed", "not_deployable"):
                mgn_package = work / "surrogate_package_mgn"
                mgn_imported = route_d.import_fit_result(
                    str(mgn_job), output=str(mgn_package)
                )
                with np.load(data_npz, allow_pickle=False) as data:
                    coords = data["coords"].tolist()
                    params = data["mu"].mean(axis=0).tolist()
                mgn_request = work / "mgn_request.json"
                mgn_response = work / "mgn_response.json"
                mgn_request.write_text(json.dumps({
                    "inputs": {"coords": coords, "params": params},
                    "ood_policy": "error",
                }), encoding="utf8")
                mgn_rc, mgn_out = ctx.run([
                    str(mgn_package / "inference" / "predict.py"),
                    "--package", str(mgn_package),
                    "--request", str(mgn_request),
                    "--out", str(mgn_response),
                ])
                mgn_prediction = (
                    json.loads(mgn_response.read_text(encoding="utf-8-sig"))
                    if mgn_response.is_file() else {}
                )
                fields = mgn_prediction.get("outputs", {}).get("fields")
                check("mgn package builds and predicts",
                      mgn_imported.get("status") in ("ok", "not_deployable")
                      and mgn_imported.get("load_verified") is True
                      and mgn_rc == 0
                      and isinstance(fields, list) and len(fields) == 30
                      and len(fields[0]) == 2
                      and bool(np.all(np.isfinite(
                          np.asarray(fields, dtype=float)))),
                      json.dumps(mgn_imported)[:300] + " | " + mgn_out[-300:])
                # v0.25: torch_scatter is imported inside physicsnemo, so only
                # the template declaration can put it into the package.
                mgn_manifest_path = mgn_package / "metadata" / "manifest.json"
                mgn_manifest = (
                    json.loads(mgn_manifest_path.read_text(encoding="utf-8-sig"))
                    if mgn_manifest_path.is_file() else {}
                )
                mgn_runtime = mgn_manifest.get("inference", {}).get("runtime_requirements", {})
                mgn_req_path = mgn_package / "inference" / "requirements.txt"
                mgn_req_lines = (
                    mgn_req_path.read_text(encoding="utf8").splitlines()
                    if mgn_req_path.is_file() else []
                )
                mgn_by_name = {
                    str(item.get("distribution")): item
                    for item in mgn_runtime.get("packages") or []
                }
                check("mgn package declares torch-scatter for the runtime",
                      mgn_by_name.get("torch-scatter", {}).get("declared") is True
                      and str(mgn_runtime.get("source", "")).endswith("+template_declared")
                      and "torch-scatter" in mgn_req_lines
                      and "nvidia-physicsnemo" in mgn_req_lines
                      and "static_imports:" in str(mgn_runtime.get("source_note", ""))
                      and "template_declared:" in str(mgn_runtime.get("source_note", "")),
                      json.dumps({"source": mgn_runtime.get("source"),
                                  "packages": mgn_runtime.get("packages"),
                                  "requirements": mgn_req_lines})[:400])
    else:
        check("mgn k-NN graph is symmetric, loop-free and k-bounded",
              None, "torch required")
        check("mgn template trains and exports end to end",
              None, "torch required")
        check("mgn package declares torch-scatter for the runtime",
              None, "torch required")

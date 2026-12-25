"""PhysicsNeMo upstream drift check: comparison, report and exit codes.

Everything here runs offline: ``snapshot`` is replaced by canned states so
the checks exercise the comparison and the CLI contract, not GitHub.
"""
from __future__ import annotations

import contextlib
import io
import json
from unittest import mock

from cae_surrogate_advisor.scripts import check_physicsnemo_upstream as upstream


def _state(commit="a" * 40, skills=None, domains=("cfd", "weather"), entries=None):
    return {
        "schema_version": upstream.SCHEMA_VERSION,
        "repository": upstream.REPOSITORY,
        "branch": upstream.BRANCH,
        "checked_at": "2026-12-25T03:00:00+00:00",
        "commit": commit,
        "commit_date": "2026-12-20T10:00:00Z",
        "skills": skills if skills is not None else {
            "physicsnemo-discover": {
                "path": "skills/physicsnemo-discover/SKILL.md",
                "sha256": "1" * 64, "git_blob_sha": "b1", "size": 10,
            },
            "physicsnemo-shard-tensor": {
                "path": "skills/physicsnemo-shard-tensor/SKILL.md",
                "sha256": "2" * 64, "git_blob_sha": "b2", "size": 20,
            },
        },
        "examples": {
            "domains": list(domains),
            "entries": entries if entries is not None else {
                "cfd": ["aero_graph_net", "figconvnet"],
                "weather": ["weather_model"],
            },
        },
    }


def _cli(*args: str) -> int:
    """Run the CLI quietly; the checks assert on the exit code and files."""
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        return upstream.main(list(args))


def run(ctx):
    check = ctx.check
    work = ctx.work

    base = _state()
    same = upstream.compare(base, _state(commit="c" * 40))
    check("a moved commit alone is informational, not drift",
          same["drifted"] is False and same["commit_changed"] is True
          and same["skills"] == {"added": [], "removed": [], "changed": []},
          json.dumps(same)[:300])

    live = _state(
        skills={
            "physicsnemo-discover": {
                "path": "skills/physicsnemo-discover/SKILL.md",
                "sha256": "9" * 64, "git_blob_sha": "b9", "size": 11,
            },
            "physicsnemo-new": {
                "path": "skills/physicsnemo-new/SKILL.md",
                "sha256": "3" * 64, "git_blob_sha": "b3", "size": 5,
            },
        },
        domains=("cfd", "healthcare"),
        entries={
            "cfd": ["aero_graph_net", "xaeronet"], "healthcare": ["new_thing"],
        },
    )
    diff = upstream.compare(base, live)
    text = upstream.markdown(base, live, diff)
    check("skill, domain and example entry changes are all drift",
          diff["drifted"] is True
          and diff["skills"] == {
              "added": ["physicsnemo-new"],
              "removed": ["physicsnemo-shard-tensor"],
              "changed": ["physicsnemo-discover"],
          }
          and diff["domains"] == {"added": ["healthcare"], "removed": ["weather"]}
          and diff["examples"] == [
              {"domain": "cfd", "added": ["xaeronet"], "removed": ["figconvnet"]},
              {"domain": "healthcare", "added": ["new_thing"], "removed": []},
              {"domain": "weather", "added": [], "removed": ["weather_model"]},
          ],
          json.dumps(diff)[:400])
    check("the markdown report names every drifted item and the next steps",
          "**DRIFT**" in text
          and "`physicsnemo-discover` | changed" in text
          and "`physicsnemo-new` | added" in text
          and "`physicsnemo-shard-tensor` | removed" in text
          and "domains added: `healthcare`" in text
          and "domains removed: `weather`" in text
          and "`cfd`: + `xaeronet`; - `figconvnet`" in text
          and "--update-snapshot" in text,
          text[:600])
    clean = upstream.markdown(base, _state(), upstream.compare(base, _state()))
    check("a clean report says so and carries no next steps",
          "**no drift**" in clean and "unchanged: `physicsnemo-discover`" in clean
          and "What to do" not in clean,
          clean[:300])

    # ---- CLI contract with the network replaced by canned states.
    snap = work / "physicsnemo_upstream.json"
    reports = work / "upstream_report"
    with mock.patch.object(upstream, "snapshot", return_value=_state(commit="c" * 40)):
        code = _cli("--snapshot", str(snap), "--update-snapshot")
    check("--update-snapshot writes the live state and exits 0",
          code == 0
          and json.loads(snap.read_text(encoding="utf8"))["commit"] == "c" * 40
          and json.loads(snap.read_text(encoding="utf8"))["checked_at"]
          == _state()["checked_at"],
          f"exit {code}")
    with mock.patch.object(upstream, "snapshot", return_value=live):
        code = _cli("--snapshot", str(snap), "--report-dir", str(reports))
    written = reports / (upstream.REPORT_STEM + ".json")
    check("drift exits 1 and writes the Markdown and JSON report",
          code == 1
          and (reports / (upstream.REPORT_STEM + ".md")).is_file()
          and json.loads(written.read_text(encoding="utf8"))["drifted"] is True
          and json.loads(written.read_text(encoding="utf8"))["live"]["commit"]
          == live["commit"],
          f"exit {code}")
    with mock.patch.object(upstream, "snapshot", return_value=_state(commit="d" * 40)):
        code = _cli("--snapshot", str(snap), "--fail-on-commit")
    check("--fail-on-commit turns a moved commit into exit 1",
          code == 1, f"exit {code}")
    with mock.patch.object(upstream, "snapshot", return_value=_state(commit="d" * 40)):
        code = _cli("--snapshot", str(snap))
    check("without --fail-on-commit a moved commit alone exits 0",
          code == 0, f"exit {code}")
    with mock.patch.object(
        upstream, "snapshot",
        side_effect=upstream.UpstreamError("GET x -> HTTP 403 rate limit", 403),
    ):
        code = _cli("--snapshot", str(snap))
    check("an unreadable upstream exits 2", code == 2, f"exit {code}")
    with mock.patch.object(upstream, "snapshot", return_value=_state()):
        code = _cli("--snapshot", str(work / "missing.json"))
    check("a missing snapshot exits 1", code == 1, f"exit {code}")
    bad = work / "bad_snapshot.json"
    bad.write_text(json.dumps({"schema_version": "0"}), encoding="utf8")
    with mock.patch.object(upstream, "snapshot", return_value=_state()):
        code = _cli("--snapshot", str(bad))
    check("an unsupported snapshot schema exits 1", code == 1, f"exit {code}")
    check("the default snapshot lives under references/ next to the mappings",
          upstream.DEFAULT_SNAPSHOT.name == "physicsnemo_upstream.json"
          and upstream.DEFAULT_SNAPSHOT.parent.name == "references",
          str(upstream.DEFAULT_SNAPSHOT))

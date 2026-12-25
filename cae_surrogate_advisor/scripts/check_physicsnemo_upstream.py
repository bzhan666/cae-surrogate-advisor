"""Detect drift between this project's PhysicsNeMo mappings and upstream.

Route D recommendations were verified against a specific state of
``NVIDIA/physicsnemo`` ``main``: the ``skills/*/SKILL.md`` pairings and the
``examples/<domain>/`` layout indexed by ``references/PHYSICSNEMO_EXAMPLES.md``.
NVIDIA ships several releases a year, so this script compares that recorded
state (``references/physicsnemo_upstream.json``) with the live tree through
the GitHub REST API using only the standard library, and writes a Markdown
+ JSON report.

    python cae_surrogate_advisor/scripts/check_physicsnemo_upstream.py
    python cae_surrogate_advisor/scripts/check_physicsnemo_upstream.py --update-snapshot

Exit codes: ``0`` no drift, ``1`` drift or an unusable snapshot, ``2`` the
upstream could not be read (the comparison is unknown, not clean).  A moved
commit on its own is informational: only changed skills or examples mean the
mappings need review.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API_ROOT = "https://api.github.com"
REPOSITORY = "NVIDIA/physicsnemo"
BRANCH = "main"
SKILLS_PATH = "skills"
EXAMPLES_PATH = "examples"
SKILL_FILE = "SKILL.md"
SCHEMA_VERSION = "1"
USER_AGENT = "cae-surrogate-advisor-upstream-check"
REQUEST_TIMEOUT = 30
REPORT_STEM = "physicsnemo_upstream_report"
DEFAULT_SNAPSHOT = (
    Path(__file__).resolve().parents[2] / "references" / "physicsnemo_upstream.json"
)


class UpstreamError(RuntimeError):
    """The upstream tree could not be read; the comparison is unknown."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _get_json(path: str, token: str) -> Any:
    request = urllib.request.Request(
        f"{API_ROOT}/repos/{REPOSITORY}/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8", "replace"))
            detail = str(body.get("message") or "") if isinstance(body, dict) else ""
        except Exception:  # noqa: BLE001 - the status code is enough
            pass
        raise UpstreamError(
            f"GET {path} -> HTTP {exc.code} {detail}".rstrip(), exc.code
        ) from exc
    except (OSError, ValueError) as exc:
        raise UpstreamError(f"GET {path} -> {exc}") from exc


def _directories(path: str, token: str) -> list[dict[str, Any]]:
    """Subdirectories of ``path`` on the watched branch."""
    value = _get_json(f"contents/{path}?ref={BRANCH}", token)
    if not isinstance(value, list):
        raise UpstreamError(f"contents/{path} did not return a directory listing")
    return [
        entry for entry in value
        if isinstance(entry, dict) and entry.get("type") == "dir"
    ]


def _skill_file(path: str, token: str) -> dict[str, Any]:
    try:
        value = _get_json(f"contents/{path}?ref={BRANCH}", token)
    except UpstreamError as exc:
        if exc.status == 404:
            # A skill directory without SKILL.md is upstream state, not a
            # failure of the check: record it so the report can name it.
            return {"path": path, "sha256": None, "git_blob_sha": None, "size": None}
        raise
    if not isinstance(value, dict) or value.get("type") != "file":
        raise UpstreamError(f"contents/{path} is not a file")
    if value.get("encoding") != "base64" or not value.get("content"):
        raise UpstreamError(f"contents/{path} came without inline base64 content")
    data = base64.b64decode(str(value["content"]))
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha": str(value.get("sha") or ""),
        "size": int(value.get("size") or len(data)),
    }


def _skills(token: str) -> dict[str, dict[str, Any]]:
    skills: dict[str, dict[str, Any]] = {}
    for entry in _directories(SKILLS_PATH, token):
        name = str(entry.get("name"))
        skills[name] = _skill_file(f"{SKILLS_PATH}/{name}/{SKILL_FILE}", token)
    return dict(sorted(skills.items()))


def _examples(token: str) -> dict[str, Any]:
    domains = sorted(str(entry.get("name")) for entry in _directories(EXAMPLES_PATH, token))
    return {
        "domains": domains,
        "entries": {
            domain: sorted(
                str(child.get("name"))
                for child in _directories(f"{EXAMPLES_PATH}/{domain}", token)
            )
            for domain in domains
        },
    }


def _commit(token: str) -> dict[str, str]:
    value = _get_json(f"commits/{BRANCH}", token)
    if not isinstance(value, dict) or not value.get("sha"):
        raise UpstreamError(f"commits/{BRANCH} did not return a commit")
    commit_value = value.get("commit")
    commit: dict[str, Any] = commit_value if isinstance(commit_value, dict) else {}
    committer_value = commit.get("committer")
    committer: dict[str, Any] = (
        committer_value if isinstance(committer_value, dict) else {}
    )
    return {
        "commit": str(value["sha"]),
        "commit_date": str(committer.get("date") or ""),
    }


def snapshot(token: str) -> dict[str, Any]:
    """Live state of the watched upstream tree."""
    return {
        "schema_version": SCHEMA_VERSION,
        "repository": REPOSITORY,
        "branch": BRANCH,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **_commit(token),
        "skills": _skills(token),
        "examples": _examples(token),
    }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def compare(reference: dict[str, Any], live: dict[str, Any]) -> dict[str, Any]:
    """Drift between a recorded snapshot and the live state."""
    ref_skills = _mapping(reference.get("skills"))
    live_skills = _mapping(live.get("skills"))
    skills = {
        "added": sorted(set(live_skills) - set(ref_skills)),
        "removed": sorted(set(ref_skills) - set(live_skills)),
        "changed": sorted(
            name for name in set(ref_skills) & set(live_skills)
            if _mapping(ref_skills[name]).get("sha256")
            != _mapping(live_skills[name]).get("sha256")
        ),
    }
    ref_examples = _mapping(reference.get("examples"))
    live_examples = _mapping(live.get("examples"))
    ref_domains = set(ref_examples.get("domains") or [])
    live_domains = set(live_examples.get("domains") or [])
    ref_entries = _mapping(ref_examples.get("entries"))
    live_entries = _mapping(live_examples.get("entries"))
    examples: list[dict[str, Any]] = []
    for domain in sorted(set(ref_entries) | set(live_entries)):
        before = set(ref_entries.get(domain) or [])
        after = set(live_entries.get(domain) or [])
        if before != after:
            examples.append({
                "domain": domain,
                "added": sorted(after - before),
                "removed": sorted(before - after),
            })
    drifted = bool(
        skills["added"] or skills["removed"] or skills["changed"]
        or ref_domains != live_domains or examples
    )
    return {
        "drifted": drifted,
        "commit_changed": reference.get("commit") != live.get("commit"),
        "skills": skills,
        "domains": {
            "added": sorted(live_domains - ref_domains),
            "removed": sorted(ref_domains - live_domains),
        },
        "examples": examples,
    }


def markdown(
    reference: dict[str, Any], live: dict[str, Any], diff: dict[str, Any],
) -> str:
    """Human-readable report: what moved, and what to do about it."""
    skills = diff["skills"]
    ref_skills = _mapping(reference.get("skills"))
    live_skills = _mapping(live.get("skills"))
    verdict = "DRIFT" if diff["drifted"] else "no drift"
    if diff["commit_changed"] and not diff["drifted"]:
        verdict += " (commit moved; skills/ and examples/ unchanged)"
    lines = [
        "# PhysicsNeMo upstream drift report",
        "",
        f"- Upstream: `{REPOSITORY}@{BRANCH}`",
        f"- Snapshot: commit `{str(reference.get('commit') or 'unknown')[:12]}`"
        f" (checked {reference.get('checked_at') or 'unknown'})",
        f"- Live: commit `{str(live.get('commit') or 'unknown')[:12]}`"
        f" ({live.get('commit_date') or 'date unknown'})",
        f"- Verdict: **{verdict}**",
        "",
        "## skills/",
        "",
    ]
    if not any(skills.values()):
        lines.append(
            "- unchanged: " + ", ".join(f"`{name}`" for name in sorted(live_skills))
        )
    else:
        lines += ["| Skill | State | Detail |", "|---|---|---|"]
        for name in skills["added"]:
            lines.append(f"| `{name}` | added | `{live_skills[name].get('path')}` |")
        for name in skills["changed"]:
            before, after = _mapping(ref_skills[name]), _mapping(live_skills[name])
            lines.append(
                f"| `{name}` | changed | sha256 {str(before.get('sha256'))[:12]} -> "
                f"{str(after.get('sha256'))[:12]}, size {before.get('size')} -> "
                f"{after.get('size')} |"
            )
        for name in skills["removed"]:
            lines.append(f"| `{name}` | removed | `{ref_skills[name].get('path')}` |")
    domains = diff["domains"]
    lines += ["", "## examples/", ""]
    if not (domains["added"] or domains["removed"] or diff["examples"]):
        live_domains = _mapping(live.get("examples")).get("domains") or []
        lines.append(f"- unchanged: {len(live_domains)} domains")
    else:
        if domains["added"]:
            lines.append(
                "- domains added: " + ", ".join(f"`{n}`" for n in domains["added"])
            )
        if domains["removed"]:
            lines.append(
                "- domains removed: " + ", ".join(f"`{n}`" for n in domains["removed"])
            )
        for change in diff["examples"]:
            parts = []
            if change["added"]:
                parts.append("+ " + ", ".join(f"`{n}`" for n in change["added"]))
            if change["removed"]:
                parts.append("- " + ", ".join(f"`{n}`" for n in change["removed"]))
            lines.append(f"- `{change['domain']}`: " + "; ".join(parts))
    if diff["drifted"]:
        lines += [
            "",
            "## What to do",
            "",
            "1. Re-verify the affected rows of `references/PHYSICSNEMO_EXAMPLES.md` and the",
            "   Route D architecture mapping (`references/ROUTE_AND_DISCOVERY.md`,",
            "   `references/G3_NEURAL_ARCHITECTURE.md`) against the live commit above.",
            "2. If a skill changed, sync the installed copy (`cae_discovery.check_discover_skill_version`",
            "   compares the same file) and re-read its routing guidance.",
            "3. After reviewing, run this script with `--update-snapshot` and commit",
            "   `references/physicsnemo_upstream.json` together with the mapping edits.",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare NVIDIA/physicsnemo skills/ and examples/ with the "
            "checked-in snapshot."
        ),
    )
    parser.add_argument(
        "--snapshot", type=Path, default=DEFAULT_SNAPSHOT,
        help="snapshot to compare against (default: references/physicsnemo_upstream.json)",
    )
    parser.add_argument(
        "--update-snapshot", action="store_true",
        help="record the live upstream state as the new snapshot and exit 0",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=None,
        help="also write physicsnemo_upstream_report.md and .json here",
    )
    parser.add_argument(
        "--token-env", default="GITHUB_TOKEN",
        help="environment variable holding a GitHub token for API rate limits (never printed)",
    )
    parser.add_argument(
        "--fail-on-commit", action="store_true",
        help="treat a moved upstream commit alone as drift (default: informational)",
    )
    args = parser.parse_args(argv)
    try:
        live = snapshot(os.getenv(args.token_env, ""))
    except UpstreamError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            f"hint: set {args.token_env} to raise the GitHub API rate limit",
            file=sys.stderr,
        )
        return 2
    if args.update_snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(json.dumps(live, indent=2) + "\n", encoding="utf8")
        print(
            f"snapshot written: {args.snapshot} "
            f"(commit {live['commit'][:12]}, {len(live['skills'])} skills, "
            f"{len(live['examples']['domains'])} example domains)"
        )
        return 0
    try:
        reference = json.loads(args.snapshot.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        print(
            f"error: snapshot missing: {args.snapshot}; review the mappings, "
            "then run --update-snapshot",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: snapshot unreadable: {args.snapshot}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(reference, dict) or reference.get("schema_version") != SCHEMA_VERSION:
        found = reference.get("schema_version") if isinstance(reference, dict) else None
        print(
            f"error: snapshot schema {found!r} is not supported ({SCHEMA_VERSION}); "
            "regenerate it with --update-snapshot",
            file=sys.stderr,
        )
        return 1
    diff = compare(reference, live)
    drifted = diff["drifted"] or (args.fail_on_commit and diff["commit_changed"])
    text = markdown(reference, live, diff)
    print(text)
    if args.report_dir is not None:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        (args.report_dir / f"{REPORT_STEM}.md").write_text(text, encoding="utf8")
        (args.report_dir / f"{REPORT_STEM}.json").write_text(
            json.dumps({"schema_version": SCHEMA_VERSION, **diff, "live": live}, indent=2)
            + "\n",
            encoding="utf8",
        )
        print(f"report written: {args.report_dir / (REPORT_STEM + '.md')} (+ .json)")
    return 1 if drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())

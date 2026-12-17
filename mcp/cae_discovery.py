"""Optional PhysicsNeMo discovery skill version verification."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DISCOVER_URL = (
    "https://raw.githubusercontent.com/NVIDIA/physicsnemo/main/"
    "skills/physicsnemo-discover/SKILL.md"
)


def _discover_skill_dir() -> Path:
    direct = os.getenv("PHYSICSNEMO_DISCOVER_SKILL_DIR")
    if direct:
        return Path(direct).expanduser()
    skill_root = os.getenv("CAE_ADVISOR_SKILL_ROOT")
    if skill_root:
        return Path(skill_root).expanduser() / "physicsnemo-discover"
    return HERE.parent.parent / "physicsnemo-discover"


def check_discover_skill_version() -> dict | None:
    """Check the local discover skill against its configured remote URL."""
    local_file = _discover_skill_dir() / "SKILL.md"
    if not local_file.exists():
        return None
    local_hash = hashlib.sha256(local_file.read_bytes()).hexdigest()
    try:
        url = os.getenv(
            "PHYSICSNEMO_DISCOVER_SKILL_URL",
            DEFAULT_DISCOVER_URL,
        )
        with urllib.request.urlopen(url, timeout=10) as response:
            remote_data = response.read()
        remote_hash = hashlib.sha256(remote_data).hexdigest()
        if local_hash != remote_hash:
            return {
                "local_sha256": local_hash[:12],
                "remote_sha256": remote_hash[:12],
                "sync_needed": True,
                "url": url,
                "message": (
                    "physicsnemo-discover SKILL.md differs from the configured "
                    "remote; sync from NVIDIA/physicsnemo/skills/"
                ),
            }
        return {
            "local_sha256": local_hash[:12],
            "sync_needed": False,
            "url": url,
        }
    except Exception:
        return {
            "local_sha256": local_hash[:12],
            "sync_needed": None,
            "url": os.getenv("PHYSICSNEMO_DISCOVER_SKILL_URL", DEFAULT_DISCOVER_URL),
            "message": (
                "could not reach the configured remote to verify; manual check "
                "recommended"
            ),
        }

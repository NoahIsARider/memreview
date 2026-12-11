"""Incrementally copy Markdown from an Obsidian vault into indexed notes."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import config


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def import_vault(vault, name, *, dry_run=False):
    vault = vault.resolve(strict=True)
    if not vault.is_dir():
        raise ValueError("vault must be a directory")
    if not name or name.startswith(".") or Path(name).name != name or "\\" in name or ":" in name:
        raise ValueError("name must be one non-hidden directory name")
    destination = (Path(config.NOTES_DIR) / name).resolve()
    if not destination.is_relative_to(Path(config.NOTES_DIR).resolve()):
        raise ValueError("destination must stay within the notes directory")
    if destination.is_relative_to(vault) or vault.is_relative_to(destination):
        raise ValueError("vault and destination must not overlap")
    manifest = destination / ".obsidian-import.json"
    if manifest.exists():
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state["vault"] != str(vault):
            raise ValueError("destination is already associated with a different vault")
    else:
        state = {"vault": str(vault), "notes": {}}
    notes = state["notes"]
    results = []
    for source in sorted(vault.rglob("*.md")):
        relative = source.relative_to(vault)
        if any(part.startswith(".") for part in relative.parts) or not source.is_file() or source.is_symlink():
            continue
        key = relative.as_posix()
        target = destination / relative
        if not target.resolve().is_relative_to(destination) or target.is_symlink():
            results.append({"path": key, "status": "conflict"})
            continue
        content = source.read_bytes()
        digest = _digest(content)
        current = _digest(target.read_bytes()) if target.is_file() else None
        if target.exists() and (current is None or current not in (notes.get(key), digest)):
            status = "conflict"
        else:
            status = "unchanged" if current == digest else "added" if current is None else "updated"
            if not dry_run and status != "unchanged":
                _write(target, content)
            notes[key] = digest
        results.append({"path": key, "status": status})
    if not dry_run and notes:
        _write(manifest, (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode())
    return results

"""Oggetto Run: cartella runs/<run_id>/, risoluzione sicura dei percorsi, validazione degli output.

Layout: input/ (copia in sola lettura dei dati), artifacts/ e scripts/ (scrivibili dagli agenti),
events.jsonl. Interfaccia: `Run.create(data)`, `run.log(kind, **data)`, `run.resolve(rel, write=)`,
`run.validate(outputs)`. Un tetto di spazio per run (MAX_RUN_BYTES) lo controllano i tool.
"""

import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness.events import EventLog
from harness.schemas import ARTIFACTS, DATASET_INPUT

WRITABLE_DIRS = ("artifacts", "scripts")
MAX_RUN_BYTES = 1024 * 1024 * 1024  # tetto di spazio per run; oltre, niente nuovi script


def git_state(cwd: Path) -> dict[str, Any] | None:
    """Commit e modifiche non committate del codice che esegue il run, se è un repo git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "dirty": bool(dirty)}


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")  # un nome, mai un percorso


class PathError(ValueError):
    """Percorso fuori dalla cartella del run o non scrivibile."""


class Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.input_dir = root / "input"
        self.artifacts_dir = root / "artifacts"
        self.scripts_dir = root / "scripts"
        self.events = EventLog(root / "events.jsonl")

    @property
    def id(self) -> str:
        return self.root.name

    @staticmethod
    def new_id() -> str:
        return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"

    @classmethod
    def create(cls, data: Path, base: Path = Path("runs"), run_id: str | None = None) -> "Run":
        run_id = run_id or cls.new_id()
        run = cls(base / run_id)
        run.root.mkdir(parents=True)  # niente exist_ok: un run non ne sovrascrive un altro
        for d in (run.input_dir, run.artifacts_dir, run.scripts_dir):
            d.mkdir()
        copy = run.input_dir / data.name
        shutil.copy2(data, copy)
        # Sola lettura a livello di file; il blocco vero delle scritture sta in resolve(write=True).
        copy.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        input_sha256 = hashlib.sha256(copy.read_bytes()).hexdigest()
        run.log(
            "run_start",
            run_id=run.id,
            data=str(data),
            input_file=copy.name,
            input_sha256=input_sha256,
        )
        run.update_manifest(
            run_id=run.id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            python=sys.version.split()[0],
            platform=platform.platform(),
            code=git_state(Path(__file__).resolve().parent.parent),
            input={"file": copy.name, "sha256": input_sha256},
        )
        return run

    @classmethod
    def open(cls, root: Path) -> "Run":
        """Riaggancia un run esistente (ripresa dopo un'interruzione): i file restano dov'erano."""
        run = cls(root)
        for d in (run.input_dir, run.artifacts_dir, run.scripts_dir):
            if not d.is_dir():
                raise FileNotFoundError(f"{root} non è un run valido: manca {d.name}/")
        return run

    @property
    def manifest_path(self) -> Path:
        return self.root / "run.json"

    def update_manifest(self, **data: Any) -> None:
        """Aggiunge informazioni a run.json (unione ricorsiva): modello, spec, server."""
        current = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else {}
        )
        self.manifest_path.write_text(
            json.dumps(_merge(current, data), indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

    def log(self, kind: str, **data: Any) -> None:
        self.events.log(kind, **data)

    def resolve(self, rel: str, *, write: bool) -> Path:
        path = Path(rel)
        if path.is_absolute():
            raise PathError(f"percorso assoluto non ammesso: {rel}; usa percorsi relativi al run")
        root = self.root.resolve()
        # resolve() segue anche i symlink: un link che punta fuori dal run finisce fuori da `root`.
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise PathError(f"percorso fuori dalla cartella del run: {rel}")
        if write:
            parts = target.relative_to(root).parts
            if len(parts) < 2 or parts[0] not in WRITABLE_DIRS:
                raise PathError(
                    f"scrittura ammessa solo dentro {' o '.join(d + '/' for d in WRITABLE_DIRS)}: "
                    f"{rel}"
                )
        return target

    def disk_usage(self) -> int:
        # lstat e nessun symlink seguito: conta solo ciò che sta davvero nel run.
        total = 0
        for folder, _, files in os.walk(self.root, followlinks=False):
            for name in files:
                total += os.lstat(os.path.join(folder, name)).st_size
        return total

    def missing_inputs(self, inputs: list[str]) -> list[str]:
        missing = []
        for name in inputs:
            if name == DATASET_INPUT:
                if not any(p.is_file() for p in self.input_dir.iterdir()):
                    missing.append("dataset in input/")
            elif not (self.artifacts_dir / name).is_file():
                missing.append(f"artifacts/{name}")
        return missing

    def validate(self, outputs: list[str]) -> list[str]:
        errors = []
        for name in outputs:
            path = self.artifacts_dir / name
            if not path.is_file():
                errors.append(f"{name}: file mancante in artifacts/")
                continue
            schema = ARTIFACTS.get(name)
            if schema is None:
                continue
            try:
                schema.model_validate_json(path.read_text(encoding="utf-8"))
            except ValidationError as e:
                detail = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc']) or '(radice)'}: {err['msg']}"
                    for err in e.errors()
                )
                errors.append(f"{name}: non conforme allo schema ({detail})")
        return errors

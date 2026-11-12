"""Esecuzione Python isolata per il codice scritto dagli agenti (M2).

Subprocess lanciato con `sandbox-exec` (macOS): scrittura consentita solo in artifacts/, scripts/ e
tmp/ del run, rete bloccata (anche loopback), lettura vietata per credenziali note. In più: timeout
con kill dell'intero gruppo di processi, ambiente ripulito, limiti di CPU e di dimensione file,
output troncato. Limiti noti: le letture altrove sul disco restano permesse, la memoria non è
limitata (RLIMIT_AS non è affidabile su macOS), nessun limite ai processi figli. Non è un
isolamento da container: se `sandbox-exec` manca si rifiuta di eseguire invece di girare senza.

Interfaccia: `run_python(script, root, timeout) -> SandboxResult`.
"""

import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from harness.run import WRITABLE_DIRS

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
WRITABLE_SUBDIRS = (*WRITABLE_DIRS, "tmp")
MAX_FILE_BYTES = 200 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SandboxUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int | None  # None se il processo è stato terminato per timeout
    timed_out: bool
    duration_s: float


def sandbox_available() -> bool:
    return sys.platform == "darwin" and Path(SANDBOX_EXEC).exists()


def default_denied_reads() -> list[Path]:
    home = Path.home()
    paths = [home / d for d in (".ssh", ".aws", ".gnupg", ".unsloth")]
    paths += [PROJECT_ROOT / ".env"]
    return paths


def _q(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_profile(root: Path, denied_reads: Iterable[Path]) -> str:
    # I percorsi vanno risolti (/var -> /private/var), altrimenti il profilo non li riconosce.
    writable = " ".join(f"(subpath {_q(root / d)})" for d in WRITABLE_SUBDIRS)
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        f'(deny file-write* (require-not (require-any {writable} (literal "/dev/null"))))',
    ]
    for p in denied_reads:
        kind = "subpath" if p.is_dir() else "literal"
        lines.append(f"(deny file-read* ({kind} {_q(p.resolve())}))")
    return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head, tail = int(limit * 0.6), int(limit * 0.4)
    cut = len(text) - head - tail
    # Si tengono inizio e fine: nelle traceback l'informazione utile è in coda.
    return f"{text[:head]}\n...[troncati {cut} caratteri]...\n{text[-tail:]}"


def _limits(cpu_seconds: int):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def run_python(
    script: Path,
    root: Path,
    timeout: float,
    max_output_chars: int = 10_000,
    denied_reads: Iterable[Path] | None = None,
) -> SandboxResult:
    if not sandbox_available():
        raise SandboxUnavailableError(
            "sandbox-exec non disponibile: il codice generato non viene eseguito senza isolamento"
        )
    root = root.resolve()
    script = script.resolve()
    if not script.is_relative_to(root):
        raise ValueError(f"lo script deve stare dentro il run: {script}")
    scratch = root / "tmp"
    scratch.mkdir(exist_ok=True)
    profile = build_profile(root, default_denied_reads() if denied_reads is None else denied_reads)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "MPLCONFIGDIR": str(scratch),
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "LANG": "en_US.UTF-8",
    }
    # -E/-s: ignora variabili PYTHON* e site utente. Output su file anonimi: un print infinito
    # non riempie la memoria dell'harness (il limite RLIMIT_FSIZE ferma la scrittura).
    cmd = [SANDBOX_EXEC, "-p", profile, sys.executable, "-E", "-s", "-B", str(script)]
    started = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(  # noqa: S603  comando costruito da noi, nessuna shell
            cmd,
            cwd=root,
            env=env,
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=_limits(int(timeout) + 5),  # noqa: PLW1509
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)  # tutto il gruppo, compresi eventuali figli
            proc.wait()
        duration = time.monotonic() - started
        out.seek(0)
        err.seek(0)
        stdout = out.read(max_output_chars * 4 + 1).decode("utf-8", "replace")
        stderr = err.read(max_output_chars * 4 + 1).decode("utf-8", "replace")
    return SandboxResult(
        stdout=_clip(stdout, max_output_chars),
        stderr=_clip(stderr, max_output_chars),
        exit_code=None if timed_out else proc.returncode,
        timed_out=timed_out,
        duration_s=duration,
    )

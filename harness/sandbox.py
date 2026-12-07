"""Esecuzione Python isolata per il codice scritto dagli agenti.

Subprocess lanciato con `sandbox-exec` (macOS). Il profilo vieta:
- rete (anche loopback);
- scritture fuori da artifacts/, scripts/ e tmp/ del run, e creazione di symlink e FIFO;
- letture fuori dal run, dall'installazione di Python e dalle librerie di sistema (lista bianca):
  niente home, dischi esterni, file temporanei di altri programmi, preferenze;
- segnali verso qualunque altro processo, harness compreso;
- servizi di sistema (`mach-lookup`: LaunchServices, appunti, WindowServer);
- fork e avvio di programmi diversi dall'interprete: senza processi figli non esistono discendenti
  che sopravvivano al timeout.
In più: timeout con kill del gruppo di processi, ambiente ripulito, limiti di CPU e dimensione file,
memoria letta dall'harness ogni 0,25 s con un tetto (R5.6), output troncato con testa e coda reali.
Conseguenza voluta: niente multiprocessing né `n_jobs > 1` con backend a processi (i thread
funzionano). Limiti noti: la memoria ha solo un freno (RLIMIT_AS non è affidabile su macOS: tra due
letture uno script può superare il tetto), `sandbox-exec` è deprecato e solo macOS, i metadati dei
file (nomi e dimensioni con `stat`) restano visibili ovunque. Non è un isolamento da container: se
`sandbox-exec` manca si rifiuta di eseguire.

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
MAX_MEMORY_MB = 4096  # tetto della memoria di uno script (R5.6): RLIMIT_AS su macOS non funziona
MEMORY_POLL_S = 0.25  # la memoria si legge dall'harness: un freno, non un limite rigido
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Letture di sistema per interprete e librerie (dyld, framework, fuso orario, locale).
SYSTEM_READS = ("/usr/lib", "/usr/share", "/System", "/Library/Frameworks", "/dev",
                "/private/var/db/timezone")  # fmt: skip
# "/" da sola (non le sottocartelle): senza, dyld non carica l'interprete.
SYSTEM_LITERALS = ("/", "/private/etc/localtime")


class SandboxUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int | None  # None se il processo è stato terminato per timeout
    timed_out: bool
    duration_s: float
    peak_memory_mb: float = 0.0
    memory_exceeded: bool = False  # terminato perché oltre MAX_MEMORY_MB


def sandbox_available() -> bool:
    return sys.platform == "darwin" and Path(SANDBOX_EXEC).exists()


def default_denied_reads() -> list[Path]:
    # Il `.env` è già dentro la home; è nominato per restare protetto se il progetto sta altrove.
    return [PROJECT_ROOT / ".env"]


def _q(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_profile(root: Path, extra_denied_reads: Iterable[Path] = ()) -> str:
    """Profilo SBPL. Le regole successive prevalgono sulle precedenti: l'ordine conta."""
    # I percorsi vanno risolti (/var -> /private/var), altrimenti il profilo non li riconosce.
    interpreter = Path(sys.executable).resolve()
    readable = [root, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
    readable += [Path(p) for p in SYSTEM_READS]
    writable = " ".join(f"(subpath {_q(root / d)})" for d in WRITABLE_SUBDIRS)
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        f'(deny file-write* (require-not (require-any {writable} (literal "/dev/null"))))',
        "(deny file-write-create (vnode-type SYMLINK))",
        "(deny file-write-create (vnode-type FIFO))",
        "(deny file-read*)",
        "(allow file-read* " + " ".join(f"(subpath {_q(p)})" for p in readable) + ")",
        "(allow file-read* " + " ".join(f"(literal {_q(Path(p))})" for p in SYSTEM_LITERALS) + ")",
        # Senza i metadati Python non riesce nemmeno a percorrere il path dell'interprete.
        "(allow file-read-metadata)",
        "(deny signal)",
        "(allow signal (target self))",
        # Senza servizi di sistema: da LaunchServices si aprirebbero URL e programmi fuori.
        "(deny mach-lookup)",
        "(deny process-fork)",
        "(deny process-exec*)",
        f"(allow process-exec* (literal {_q(interpreter)}))",
    ]
    # Il Python di python.org parte da un lanciatore che esegue un secondo binario (Python.app).
    launcher = Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python"
    if launcher.is_file():
        lines.append(f"(allow process-exec* (literal {_q(launcher.resolve())}))")
    for p in extra_denied_reads:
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


def _read_clipped(f, limit: int) -> str:
    """Legge un file di output tenendo testa e coda reali, senza caricarlo tutto in memoria."""
    size = f.seek(0, os.SEEK_END)
    f.seek(0)
    if size <= limit * 4:  # entra in memoria anche a 4 byte per carattere
        return _clip(f.read().decode("utf-8", "replace"), limit)
    head_n = int(limit * 0.6)
    tail_n = limit - head_n
    head = f.read(head_n)
    f.seek(size - tail_n)
    tail = f.read(tail_n)
    omitted = size - head_n - tail_n
    return (
        head.decode("utf-8", "replace")
        + f"\n...[troncati {omitted} byte]...\n"
        + tail.decode("utf-8", "replace")
    )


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
    max_memory_mb: float = MAX_MEMORY_MB,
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
        "OMP_NUM_THREADS": "1",  # il pool di thread di OpenMP fallisce nella sandbox (R5)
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
        timed_out, over, peak = _watch(proc, started + timeout, max_memory_mb)
        duration = time.monotonic() - started
        stdout = _read_clipped(out, max_output_chars)
        stderr = _read_clipped(err, max_output_chars)
    return SandboxResult(
        stdout=stdout,
        stderr=stderr,
        exit_code=None if timed_out or over else proc.returncode,
        timed_out=timed_out,
        duration_s=duration,
        peak_memory_mb=round(peak, 1),
        memory_exceeded=over,
    )


def _rss_mb(pid: int) -> float:
    """Memoria residente del processo (sandbox-exec diventa l'interprete: stesso pid)."""
    out = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                         text=True, check=False).stdout.strip()  # fmt: skip
    return int(out) / 1024 if out.isdigit() else 0.0


def _watch(
    proc: subprocess.Popen, deadline: float, max_memory_mb: float
) -> tuple[bool, bool, float]:
    """Attende la fine leggendo la memoria ogni MEMORY_POLL_S: (timeout, memoria oltre, picco)."""
    peak = 0.0
    while True:
        try:
            proc.wait(timeout=MEMORY_POLL_S)
            return False, False, peak
        except subprocess.TimeoutExpired:
            pass
        peak = max(peak, _rss_mb(proc.pid))
        over, late = peak > max_memory_mb, time.monotonic() > deadline
        if over or late:
            os.killpg(proc.pid, signal.SIGKILL)  # il profilo vieta il fork: un solo processo
            proc.wait()
            return late and not over, over, peak

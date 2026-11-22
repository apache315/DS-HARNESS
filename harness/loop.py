"""Ciclo agentico generico: modello -> tool -> ripeti, nel rispetto di max_steps e budget di token.

Interfaccia: `run_agent(spec, task, run, client, registry, prices) -> AgentResult`.
Ogni agente parte con contesto pulito (solo il task). Gli output dichiarati si validano alla fine,
con un ritorno all'agente se non sono validi; oltre il 75% della finestra i risultati vecchi si
abbreviano. L'agente si ferma appena ha riscritto tutte le uscite e sono valide. Guardrail: step,
token, tempo.
"""

import time
from typing import Any, Literal

from pydantic import BaseModel

from harness.events import ModelPrice, cost_usd
from harness.models import (
    Message,
    ModelClient,
    ModelError,
    ServerUnavailableError,
    ToolResult,
    Usage,
)
from harness.run import Run
from harness.schemas import DATASET_INPUT, AgentSpec
from harness.tools import COMPACT_MARK, ToolRegistry

# Tetto di output per chiamata; il budget totale (spec.max_tokens) può restringerlo.
OUTPUT_TOKEN_CAP = 8192
# Un solo ritorno all'agente con l'errore di schema: i JSON malformati sono un fallimento frequente.
OUTPUT_RETRIES = 1
# Budget di contesto: oltre COMPACT_AT della finestra si abbreviano i risultati dei tool più vecchi.
# 0.75: con 0.6 il Data Engineer compattava al passo 4 del lavoro normale e si confondeva (R5.2);
# al 75% restano ~2.000 token per scrivere uno script (~1.100 misurati).
COMPACT_AT = 0.75
# La prossima richiesta = l'ultima + la risposta + i nuovi risultati dei tool. Un risultato grande
# saltava oltre la finestra in un colpo (R5.6, run IEEE: 4.344 caratteri = ~2.300 token, 8.848 su
# 8.192): si stima prima di chiamare, con 2 caratteri per token (JSON e numeri, misurato).
CHARS_PER_TOKEN = 2
COMPACT_HARD = 0.9  # se dopo la prima passata la stima resta oltre, si tiene un solo risultato
KEEP_RECENT_RESULTS = 2
COMPACT_PREVIEW_CHARS = 200
COMPACT_ARG_CHARS = 300  # sotto questa lunghezza un argomento resta intero
ARG_PREVIEW_CHARS = 300
RESULT_PREVIEW_CHARS = 200


class AgentResult(BaseModel):
    status: Literal[
        "completed", "max_steps", "budget_exceeded", "time_exceeded", "invalid_output", "error"
    ]
    steps: int
    usage: Usage
    cost_usd: float | None
    duration_s: float
    final_text: str
    errors: list[str]
    # True se l'esecuzione si è fermata per un errore del client del modello (rete, server, HTTP).
    model_error: bool = False
    # True se il servizio non ha risposto nemmeno dopo i retry: infrastruttura, non agente.
    server_unavailable: bool = False


def compact_messages(messages: list[Message], keep_recent: int = KEEP_RECENT_RESULTS) -> int:
    """Abbrevia in place i turni vecchi (risultati e argomenti lunghi).

    Restituisce i caratteri risparmiati.

    Deterministico e idempotente: l'agente può sempre rileggere un file se gli serve di nuovo.
    """
    result_idx = [i for i, m in enumerate(messages) if m.tool_results]
    protected = set(result_idx[-keep_recent:]) if keep_recent else set()
    last_result = result_idx[-1] if result_idx else -1
    saved = 0
    for i, m in enumerate(messages):
        if m.tool_results and i not in protected:
            new_results = []
            for r in m.tool_results:
                if len(r.content) > COMPACT_PREVIEW_CHARS + 100 and not r.content.startswith(
                    COMPACT_MARK
                ):
                    short = (
                        f"{COMPACT_MARK}{r.content[:COMPACT_PREVIEW_CHARS]}... "
                        f"(troncato: {len(r.content)} caratteri)"
                    )
                    saved += len(r.content) - len(short)
                    r = r.model_copy(update={"content": short})
                new_results.append(r)
            messages[i] = m.model_copy(update={"tool_results": new_results})
        elif m.tool_calls and i < last_result - 1:
            new_calls = []
            for c in m.tool_calls:
                args = {}
                for k, v in c.args.items():
                    if (
                        isinstance(v, str)
                        and len(v) > COMPACT_ARG_CHARS + 100
                        and not v.startswith(COMPACT_MARK)
                    ):
                        # Senza l'inizio del testo: con l'inizio di uno script, Gemma lo credeva
                        # troncato e lo riscriveva in ciclo, copiando anche la marca (R5.2).
                        short = (
                            f"{COMPACT_MARK}{len(v)} caratteri già inviati con questa chiamata, "
                            "omessi per spazio: il file è stato scritto, non va riscritto"
                        )
                        saved += len(v) - len(short)
                        v = short
                    args[k] = v
                new_calls.append(c.model_copy(update={"args": args}))
            messages[i] = m.model_copy(update={"tool_calls": new_calls})
    return saved


def _stamps(run: Run, outputs: list[str]) -> dict[str, tuple[int, int] | None]:
    stamps: dict[str, tuple[int, int] | None] = {}
    for name in outputs:
        path = run.artifacts_dir / name
        stamps[name] = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
    return stamps


def _initial_message(spec: AgentSpec, task: str, run: Run, outputs: list[str]) -> Message:
    lines = [task, "", "Percorsi, relativi alla radice del run:"]
    for name in spec.inputs:
        if name == DATASET_INPUT:
            lines += [
                f"- dati in input (sola lettura): input/{p.name}" for p in run.input_dir.iterdir()
            ]
        else:
            lines.append(f"- input: artifacts/{name}")
    lines += [f"- da scrivere: artifacts/{name}" for name in outputs]
    return Message(role="user", text="\n".join(lines))


def _preview_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > ARG_PREVIEW_CHARS:
            v = f"{v[:ARG_PREVIEW_CHARS]}... (+{len(v) - ARG_PREVIEW_CHARS} caratteri)"
        out[k] = v
    return out


def run_agent(
    spec: AgentSpec,
    task: str,
    run: Run,
    client: ModelClient,
    registry: ToolRegistry,
    prices: dict[str, ModelPrice] | None = None,
    outputs: list[str] | None = None,
) -> AgentResult:
    """Esegue un agente; `outputs` sostituisce quelli della spec (li decide l'orchestratore)."""
    prices = prices or {}
    expected_outputs = spec.outputs if outputs is None else outputs
    last_input_tokens = last_output_tokens = pending_chars = 0
    tools = registry.subset(
        spec.tools
    )  # un tool fuori dalla spec non è nemmeno visibile al modello
    started = time.monotonic()
    usage = Usage()
    cost: float | None = None
    steps = 0
    status: Literal[
        "completed", "max_steps", "budget_exceeded", "time_exceeded", "invalid_output", "error"
    ]
    status = "max_steps"
    errors: list[str] = []
    final_text = ""
    model_error = False
    server_unavailable = False
    retries_left = OUTPUT_RETRIES
    before = _stamps(run, expected_outputs)

    run.log(
        "agent_start",
        agent=spec.name,
        model=spec.model,
        tools=spec.tools,
        inputs=spec.inputs,
        outputs=expected_outputs,
        max_steps=spec.max_steps,
        max_tokens=spec.max_tokens,
        max_seconds=spec.max_seconds,
    )

    run.update_manifest(
        agents={
            spec.name: {
                "model": spec.model,
                "spec_sha256": spec.source_sha256,
                "tools": spec.tools,
                "max_steps": spec.max_steps,
                "max_tokens": spec.max_tokens,
                "max_seconds": spec.max_seconds,
            }
        }
    )

    missing = run.missing_inputs(spec.inputs)
    if missing:
        status = "error"
        errors = [f"input mancanti: {', '.join(missing)}"]
        run.log("error", agent=spec.name, step=0, error=errors[0])
    messages = [_initial_message(spec, task, run, expected_outputs)] if not missing else []

    for step in range(1, spec.max_steps + 1):
        if missing:
            break
        # Il budget si controlla prima di ogni chiamata: una singola chiamata può superarlo di poco.
        remaining = spec.max_tokens - usage.total
        if remaining <= 0:
            status = "budget_exceeded"
            break
        if time.monotonic() - started > spec.max_seconds:
            status = "time_exceeded"
            errors = [f"tempo massimo superato ({spec.max_seconds} s)"]
            break

        estimate = last_input_tokens + last_output_tokens + pending_chars // CHARS_PER_TOKEN
        if estimate > COMPACT_AT * spec.max_context:
            saved = compact_messages(messages)
            if estimate - saved // CHARS_PER_TOKEN > COMPACT_HARD * spec.max_context:
                saved += compact_messages(messages, keep_recent=1)
            estimate -= saved // CHARS_PER_TOKEN
            if saved:
                run.log(
                    "context_compacted",
                    agent=spec.name,
                    step=step,
                    input_tokens=last_input_tokens,
                    estimated_tokens=estimate,
                    saved_chars=saved,
                )
        pending_chars = 0
        # Lo spazio per l'output è quello che resta nella finestra, non oltre il budget residuo.
        room = max(256, spec.max_context - estimate - 64)

        call_started = time.monotonic()
        try:
            resp = client.complete(
                spec.model,
                spec.system_prompt,
                messages,
                tools.specs(),
                min(OUTPUT_TOKEN_CAP, remaining, room),
            )
        except ModelError as e:
            status = "error"
            model_error = True
            server_unavailable = isinstance(e, ServerUnavailableError)
            errors.append(str(e))
            run.log("error", agent=spec.name, step=step, error=str(e))
            break

        steps = step
        last_input_tokens, last_output_tokens = resp.usage.input_tokens, resp.usage.output_tokens
        usage = Usage(
            input_tokens=usage.input_tokens + resp.usage.input_tokens,
            output_tokens=usage.output_tokens + resp.usage.output_tokens,
        )
        call_cost = cost_usd(spec.model, resp.usage, prices)
        if call_cost is not None:
            cost = (cost or 0.0) + call_cost
        run.log(
            "model_call",
            agent=spec.name,
            step=step,
            model=spec.model,
            response_model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cost_usd=call_cost,
            latency_s=round(time.monotonic() - call_started, 3),
            stop_reason=resp.stop_reason,
        )
        messages.append(resp.message)
        final_text = resp.message.text

        if resp.stop_reason == "tool_use" and resp.message.tool_calls:
            results: list[ToolResult] = []
            for call in resp.message.tool_calls:
                tool_started = time.monotonic()
                result = tools.execute(call.name, call.args, run, call_id=call.id)
                results.append(result)
                run.log(
                    "tool_call",
                    agent=spec.name,
                    step=step,
                    tool=call.name,
                    call_id=call.id,
                    args=_preview_args(call.args),
                    ok=not result.is_error,
                    duration_s=round(time.monotonic() - tool_started, 3),
                    result_chars=len(result.content),
                    result_preview=result.content[:RESULT_PREVIEW_CHARS],
                )
            messages.append(Message(role="user", tool_results=results))
            pending_chars = sum(len(r.content) for r in results)
            # Lavoro finito = ogni uscita riscritta in questo giro e valida. Senza questo stop
            # Gemma rifaceva il lavoro e a contesto pieno entrava in ciclo (R5.2).
            now = _stamps(run, expected_outputs)
            if (
                expected_outputs
                and not any(r.is_error for r in results)
                and all(now[n] is not None and now[n] != before[n] for n in expected_outputs)
                and not run.validate(expected_outputs)
            ):
                status = "completed"
                run.log("outputs_complete", agent=spec.name, step=step, outputs=expected_outputs)
                break
            continue

        if resp.stop_reason == "end_turn":
            errors = run.validate(expected_outputs)
            if errors and retries_left > 0:
                retries_left -= 1
                run.log("output_retry", agent=spec.name, step=step, errors=errors)
                messages.append(
                    Message(
                        role="user",
                        text="Output non valido: "
                        + "; ".join(errors)
                        + ". Correggi i file richiesti e termina.",
                    )
                )
                errors = []
                continue
            status = "invalid_output" if errors else "completed"
        else:
            status = "error"
            errors.append(f"interruzione inattesa del modello (stop_reason={resp.stop_reason})")
            run.log("error", agent=spec.name, step=step, error=errors[-1])
        break

    duration = time.monotonic() - started
    run.log(
        "agent_end",
        agent=spec.name,
        status=status,
        steps=steps,
        duration_s=round(duration, 3),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=cost,
        errors=errors,
    )
    return AgentResult(
        status=status,
        steps=steps,
        usage=usage,
        cost_usd=cost,
        duration_s=duration,
        final_text=final_text,
        errors=errors,
        model_error=model_error,
        server_unavailable=server_unavailable,
    )

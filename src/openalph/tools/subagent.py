"""Sub-agent executor for OpenAlph.

Multi-turn LLM call for focused, isolated tasks. Sub-agents get the parent's
tools (minus subagent itself, preventing recursion) and can iterate up to
a circuit breaker limit (default 100 iterations).
"""

import asyncio
import contextvars
import json
import logging
import os
import re
import time
from dataclasses import replace
from pathlib import Path

from openalph.provider import ProviderError, compute_cost
from openalph.provider import stream as _provider_stream
from openalph.tools import ToolDef, ToolResult, truncate_result, wrap_tool_result
from openalph.config import AgentConfig
from openalph.handoff import apply_handoff_to_messages

logger = logging.getLogger("openalph.subagent")

# im7t.83: per-run poke slot for the sub streaming wrapper. Set by
# run_subagent to a no-op-safe callable that resets the PARENT's stall
# watchdog; read per stream event by complete(). ContextVar => per-task
# isolation (concurrent background subs never see each other's poke).
_SUB_PROGRESS_POKE: contextvars.ContextVar = contextvars.ContextVar(
    "sub_progress_poke", default=None)


async def _sub_reset_nop(_info):
    """kdsn.345 display-reset seam for sub calls: subs have no room display
    to reset, so the reset is a no-op — its PRESENCE is what arms the
    provider-level midstream retry."""
    return None


async def complete(*, config, system, messages, tools, max_tokens, thinking,
                   metrics_labels=None, **_ignored):
    """im7t.83: sub LLM entry — STREAMS.

    Replaces the direct provider.complete() binding at the SAME module-level
    name and call shape, so the sub loop's call sites and every test patching
    'openalph.tools.subagent.complete' keep working unchanged. Streams because
    Synthetic Infinite Mode (workspace-im7t.80-.82) requires stream:true;
    collects the done-event Response; arms the kdsn.345 midstream retry via
    _sub_reset_nop; pokes the parent stall watchdog once per stream event via
    _SUB_PROGRESS_POKE (raw reset — deliberately NOT _milestone, whose
    documented contract is completions/tool-iterations). Raises ProviderError
    if the stream ends without a done event (the sub loop's existing failure
    handling keys on it).
    """
    poke = _SUB_PROGRESS_POKE.get()
    final = None
    async for evt in _provider_stream(
        config=config, system=system, messages=messages, tools=tools,
        max_tokens=max_tokens, thinking=thinking,
        metrics_labels=metrics_labels,
        on_stream_reset=_sub_reset_nop,
    ):
        if callable(poke):
            try:
                _res = poke()
                if asyncio.iscoroutine(_res):
                    _res.close()
            except Exception:
                logger.debug("subagent stream poke raised (ignored)", exc_info=True)
        if evt.type == "done":
            final = evt.response
    if final is None:
        raise ProviderError("sub stream ended without a done event")
    return final

# BUG-3: the schema, config default and docstring all say 100, but the real
# fallback used to be this module constant at 200 -- double the documented cap
# and double the worst-case runaway cost. Aligned to the documented default;
# the config's `default_max_iterations` is now actually threaded through
# (see execute_tool), so operator tuning of that key takes effect.
MAX_ITERATIONS = 100

# kdsn.305.14: the subagent tool's `effort` vocabulary — byte-parity with
# config.py's valid_thinking (the same 6 levels the /effort command accepts).
# config.py's valid_thinking is a function-local, so the sub path keeps its
# own module constant.
_EFFORT_LEVELS = ("off", "low", "medium", "high", "xhigh", "max")

# kdsn.338: the omitted-param default (kdsn.305.14 ruling) as a named
# constant — BOTH the sync resolution below and the async dispatch ledger
# record (agent.dispatch_background_subagent) resolve against it, so the
# record always states the effort the sub will actually run at.
DEFAULT_EFFORT = "medium"

# Safety preamble loaded once at import time — shared across all subagent invocations.
# This file contains hard safety constraints that every subagent must follow.
_PREAMBLE_PATH = Path("/srv/openalph/shared/skills/subagent-preamble.md")
_SAFETY_PREAMBLE: str | None = None

def _load_safety_preamble() -> str:
    """Load the safety preamble from disk, caching after first read."""
    global _SAFETY_PREAMBLE
    if _SAFETY_PREAMBLE is None:
        try:
            _SAFETY_PREAMBLE = _PREAMBLE_PATH.read_text().strip()
            logger.info("Loaded subagent safety preamble (%d chars)", len(_SAFETY_PREAMBLE))
        except FileNotFoundError:
            logger.warning("Subagent safety preamble not found at %s", _PREAMBLE_PATH)
            _SAFETY_PREAMBLE = ""
        except Exception as e:
            logger.warning("Failed to load subagent safety preamble: %s", e)
            _SAFETY_PREAMBLE = ""
    return _SAFETY_PREAMBLE


def _build_system_prompt(custom_prompt: str | None) -> str:
    """Build the full system prompt: safety preamble + custom/default prompt."""
    preamble = _load_safety_preamble()
    user_part = custom_prompt if custom_prompt is not None else ""
    if preamble and user_part:
        return f"{preamble}\n\n---\n\n{user_part}"
    return preamble or user_part or "You are a helpful assistant."


def _sanitize_call_id(call_id: str) -> str:
    """Replace non-alphanumeric characters with underscores for safe filenames."""
    return re.sub(r"[^a-zA-Z0-9]", "_", call_id)


def _resolve_sub_context_window(config: AgentConfig, model_str: str) -> int:
    """3-layer context-window resolution for the sub's active model.

    Mirrors Agent._resolve_model_limit_for (alias expansion -> [model_limits]
    override -> curated provider table -> model_max_tokens fallback) without
    needing an Agent instance — subs get only the parent config. No warn-once
    set: sub runs are short-lived; a fallback window is inherently
    conservative only if model_max_tokens is itself conservative, so callers
    should treat this as an estimate (the GC threshold is derived from it).
    """
    if model_str in config.model_aliases:
        model_str = config.model_aliases[model_str]
    if model_str in config.model_limits:
        return config.model_limits[model_str]
    from openalph.provider import model_context_window
    w = model_context_window(model_str)
    if w is not None:
        return w
    return config.model_max_tokens


def _context_char_total(msgs: list[dict]) -> int:
    """Char total of a sub-run messages list (kdsn.329 single walk).

    The ONE walk both `_estimate_context_tokens` (heuristic = chars // 4)
    and the anchor-cursor capture at the usage-accumulate block consume —
    one walk, one semantics, no drift between the estimator and the anchor
    cursor.
    """
    total_chars = 0
    for msg in msgs:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, (list, tuple)):
            for part in content:
                if isinstance(part, dict):
                    for v in part.values():
                        if isinstance(v, str):
                            total_chars += len(v)
                elif isinstance(part, str):
                    total_chars += len(part)
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                raw = tc.get("input")
            else:
                raw = getattr(tc, "input", None)
            if isinstance(raw, dict):
                for v in raw.values():
                    if isinstance(v, str):
                        total_chars += len(v)
        # kdsn.305.14: count thinking chars — without this the auto threshold
        # fires late exactly on reasoning-heavy runs.
        for tb in msg.get("thinking") or []:
            if isinstance(tb, dict) and isinstance(tb.get("thinking"), str):
                total_chars += len(tb["thinking"])
    return total_chars


def _estimate_context_tokens(msgs: list[dict],
                             anchor: tuple[int, int | None] | None = None) -> int:
    """Estimate token count from messages list (1 token ≈ 4 chars).

    Counts str content, list-content parts (vision blocks: string values
    incl. base64 image data), assistant tool_call INPUT string values, and
    assistant thinking-block text (kdsn.305.14: reasoning-heavy runs burn
    exactly the context this estimate gates — the same blindness class the
    wave-2 audit fixed for str-only content counting).

    kdsn.329: `anchor` = (true_prompt_tokens, char_cursor) — the last
    provider-reported true prompt size for this list plus its char total at
    capture time (char_cursor None = floor-only anchor). Merge rule:
        heuristic = chars // 4
        anchored  = tokens0 if chars0 is None
                    else tokens0 + max(0, chars - chars0) // 4
        return max(heuristic, anchored)
    Anchoring only ever RAISES the estimate (fires tiers earlier, never
    later); shrink-without-invalidation clamps to the floor (fail-high).
    Without an anchor the result is byte-identical to the legacy heuristic.
    """
    total_chars = _context_char_total(msgs)
    heuristic = total_chars // 4
    if anchor is None:
        return heuristic
    tokens0, chars0 = anchor
    anchored = (tokens0 if chars0 is None
                else tokens0 + max(0, total_chars - chars0) // 4)
    return max(heuristic, anchored)




async def run_subagent(
    task: str,
    config: AgentConfig,
    tools: list[ToolDef] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    max_iterations: int | None = None,
    call_id: str | None = None,
    parent_room_id: str | None = None,
    callbacks: dict | None = None,
    effort: str | None = None,
    tool_executors: dict | None = None,
) -> ToolResult:
    """Execute a multi-turn LLM call as a sub-agent.

    Uses the parent agent's config for API key and provider. The sub-agent
    gets the parent's tools minus 'subagent' and minus any terminal
    `declare_done` definition (max depth = 1; the child finishes by
    returning text — only the parent main loop owns the terminal
    declaration, kdsn.350.18). Iterates until a text response or the
    circuit breaker fires.

    The safety preamble from /srv/openalph/shared/skills/subagent-preamble.md
    is always prepended to the system prompt. Custom system prompts are
    appended after the preamble.

    Two independent, append-only JSONL logs are written as the run
    progresses (workspace-kdsn.192):
      - workspace/logs/subagents/<ts>-<call_id>.jsonl — METRICS (iteration
        token counts, tool NAMES, summary). Pre-existing; untouched here.
      - workspace/sessions/subs/<date>-<call_id>.jsonl — FLIGHT RECORDER,
        a full-content transcript (assistant turns, post-redaction tool
        results, final response). New in this change. Both are pure,
        out-of-band I/O: neither can mutate `messages` or the returned
        ToolResult, and nothing either writes ever re-enters model context.

    Args:
        task: The task description for the sub-agent
        config: Parent agent's configuration (API key, provider, model)
        tools: Parent's tool list (subagent and declare_done defs will
            be filtered out — kdsn.350.18; covers discovered AND
            per-run overlay terminal defs, which arrive in this list)
        system_prompt: Custom system prompt (appended after safety preamble)
        model: Model override (default: use parent's model)
        max_tokens: Max tokens override (default: use parent's max_tokens)
        max_iterations: Max tool-call iterations (default: MAX_ITERATIONS)
        call_id: Optional identifier for cross-referencing logs (default: generated from timestamp)
        parent_room_id: Optional parent Matrix room id, recorded in the flight
            recorder transcript header and carried in the metrics-labels
            header (im7t.36.38 sub attribution). Never reused as the sub's
            own room_id — subs stay routing-unkeyed per kdsn.353.
        effort: Optional reasoning effort for the sub (kdsn.305.14). One of
            _EFFORT_LEVELS; None (param omitted) defaults to "medium". The
            sub path never consults config [agent] thinking — this param is
            the only lever (ruling 1).
        tool_executors: Optional per-tool executor override map
            (workspace-kdsn.317), forwarded into this sub's internal
            execute_tool calls — a sub inherits the parent's bridge
            automatically (A9). None (default) → plain local execution.

    Returns:
        ToolResult with the LLM's response content, or error description on failure
    """
    # kdsn.305.14: validate effort FIRST — before the system prompt, ANY
    # directory creation, or file I/O (A6 pins zero side effects on
    # rejection). The bool guard is defensive-explicit (bool is an int
    # subclass; house rule: bool is never a valid level) — the isinstance-str
    # test that follows already rejects non-str inputs, so this guard is
    # redundancy, not load-bearing.
    if effort is not None and (isinstance(effort, bool)
                               or not isinstance(effort, str)
                               or effort not in _EFFORT_LEVELS):
        return ToolResult(
            is_error=True,
            content=f"Invalid effort {effort!r} — must be one of: "
                    "off, low, medium, high, xhigh, max",
        )
    # Default-to-medium by construction: config.thinking is bypassed
    # entirely (ruling 1) — every complete() below carries an explicit
    # thinking value, never None.
    effective_effort = effort if effort is not None else DEFAULT_EFFORT

    # Build system prompt: safety preamble + custom/default
    system = _build_system_prompt(system_prompt)

    # Handle model override by creating a new config with the overridden model
    if model is not None:
        config = replace(config, default_model=model)

    # Resolve iteration limit
    iteration_limit = max_iterations if max_iterations is not None else MAX_ITERATIONS

    # Filter out the subagent tool to prevent recursion, and every
    # declare_done ToolDef so a child never inherits a terminal
    # declaration surface (workspace-kdsn.350.18): the child finishes by
    # returning text; only the parent main loop owns the terminal
    # declaration. This filters the workspace-discovered def and the
    # per-run exec terminal overlay alike — the overlay arrives in the
    # same `tools` list. Parent inventory is untouched: filtering is a
    # local copy, never a mutation of the caller's list.
    _child_excluded = frozenset({"subagent", "declare_done"})
    sub_tools = [t for t in (tools or []) if t.name not in _child_excluded]
    tools_arg = sub_tools if sub_tools else None

    # Set up JSONL log file
    run_start = time.time()
    ts = int(run_start)
    if call_id is None:
        safe_call_id = str(ts)
    else:
        safe_call_id = _sanitize_call_id(call_id)
    log_filename = f"{ts}-{safe_call_id}.jsonl"
    log_dir = Path(config.workspace) / "logs" / "subagents"
    os.makedirs(log_dir, exist_ok=True)
    log_path = log_dir / log_filename

    def _append_log(entry: dict) -> None:
        try:
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as log_exc:
            logger.warning("Failed to write subagent log: %s", log_exc)

    # --- Flight recorder: full-content, append-only transcript (workspace-kdsn.192) ---
    #
    # SEPARATE from the metrics log above (_append_log / logs/subagents) — that log
    # records iteration token counts, tool NAMES, and a summary (metrics, not content).
    # This transcript captures the actual CONTENT of the run: full assistant turns,
    # the post-redaction/post-truncation tool_result bytes, and a final entry. It is
    # PURE OUT-OF-BAND I/O — it must never mutate `messages` or the returned
    # ToolResult, and nothing it writes may ever enter a model context. Every write
    # (including directory creation) is wrapped in try/except and logs-and-continues
    # on failure: a recorder failure must NEVER break the sub run.
    transcript_date = time.strftime("%Y-%m-%d", time.localtime(run_start))
    transcript_filename = f"{transcript_date}-{safe_call_id}.jsonl"
    transcript_dir = Path(config.workspace) / "sessions" / "subs"
    transcript_path = transcript_dir / transcript_filename

    def _append_transcript(entry: dict) -> None:
        try:
            os.makedirs(transcript_dir, exist_ok=True)
            with open(transcript_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as transcript_exc:
            logger.warning("Failed to write subagent flight recorder transcript: %s", transcript_exc)

    # im7t.36.38: per-request SGLang attribution — the sub's provider calls
    # carry {"agent", "session": <parent room>, "kind": "sub"} in the
    # metrics-labels header. The parent room travels ONLY here, never in
    # room_id: subs stay routing-unkeyed (kdsn.353 deflectability) while
    # remaining attributable to their parent session in Grafana.
    _sub_metrics_labels = {"agent": config.name, "kind": "sub"}
    if parent_room_id:
        _sub_metrics_labels["session"] = parent_room_id

    def _usage_snapshot() -> dict:
        """Point-in-time token usage snapshot for the flight recorder's final entry."""
        return {
            "uncached_input_tokens": uncached_input_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "total_output_tokens": total_output_tokens,
            "peak_context_tokens": peak_context_tokens,
        }

    _append_transcript({
        "event": "meta",
        "model": config.default_model,
        "parent_room_id": parent_room_id,
        "parent_call_id": call_id,
        "task": task,
        "effort": effective_effort,
        "ts_start": int(run_start),
    })

    # --- GC auto tier (workspace-kdsn.305.4): message-list boundary ----------
    #
    # Sub contexts are in-process message lists (no JSONL, no render pass), so
    # the wave-1 session.py render transform cannot serve them. Instead the
    # pure message-list transform (openalph.handoff.apply_handoff_to_messages)
    # runs at the TOP of each iteration (turn-start auto tier; the loop is
    # between turns, so no in-flight pair exists) when the char-estimated
    # context reaches the auto threshold. Invariants:
    #   - Kill switch: parent [context] gc_enabled=False disables everything
    #     (byte-identical legacy behavior).
    #   - Monotonicity is structural: each boundary covers the FULL list, so a
    #     later boundary's index always exceeds the earlier one, and the
    #     prior snapshot is dropped as superseded by the transform itself.
    #   - Churn guard (audit _gc_auto_uncleared analog): if a boundary fails
    #     to buy runway back below the threshold, the auto tier latches OFF
    #     for the rest of the run (the task echo is durable content a
    #     boundary can never reduce).
    #   - No cooldown and no hard tier for subs (bead .305.4: boundary
    #     mechanics first, tuning last); the iteration circuit breaker is
    #     untouched and a boundary costs zero iterations.
    #   - Degenerate runway (max_tokens >= window) disables the tier: a
    #     threshold at or below zero would fire every iteration.
    _gc_cfg = getattr(config, "context", None)
    # Documented default is GC-on; production configs always carry the
    # [context] dataclass default (handoff_enabled=True). For context-less
    # config objects (test harnesses) we fail CLOSED — the same fallback as
    # the driver (handoff.py) and the callbacks seam: a mock config must not
    # get a stripping sub loop while the parent loop has boundaries disabled
    # (audit: kill-switch fallback asymmetry, kdsn.322.9).
    _gc_enabled = bool(getattr(_gc_cfg, "handoff_enabled", False))
    _gc_boundary_count = 0
    _gc_latched = False
    _gc_threshold = 0
    if _gc_enabled:
        _gc_window = _resolve_sub_context_window(config, config.default_model)
        _gc_max_tokens = max_tokens if max_tokens is not None else config.max_tokens
        _gc_usable = _gc_window - _gc_max_tokens
        _gc_auto_pct = int(getattr(_gc_cfg, "auto_pct", 85))
        if _gc_usable <= 0:
            logger.warning(
                "subagent GC disabled: usable runway %d <= 0 "
                "(window %d - max_tokens %d) for model %r",
                _gc_usable, _gc_window, _gc_max_tokens, config.default_model,
            )
            _gc_enabled = False
        else:
            _gc_threshold = int(_gc_usable * _gc_auto_pct / 100)

    # Build conversation starting with task as user message
    messages = [{"role": "user", "content": task}]

    # Tracking counters
    uncached_input_tokens = 0
    cache_read_tokens = 0
    cache_creation_tokens = 0
    total_output_tokens = 0
    total_tool_calls = 0
    completed_iterations = 0
    peak_context_tokens = 0
    # kdsn.329: live token anchor for this run's message list —
    # (true_prompt_tokens, char_cursor) from the last provider response's
    # usage, or None (no ground truth yet / invalidated by a boundary).
    _token_anchor: tuple[int, int | None] | None = None
    # Cost tracking (workspace-kdsn.218): single fixed model per sub-run
    # (config.default_model never changes mid-run -- no per-call switch
    # mechanism exists for subs), so cache_ttl_fallback="1h" is a safe
    # constant (subs have no room-level cache_ttl concept).
    sub_cost = 0.0
    sub_unpriced = 0
    # F2 (kdsn.218 remediation): provider-type gate for pricing. Resolved once
    # (single fixed model per run). Fail-soft: unknown -> not-Anthropic -> the
    # run's tokens are tallied unpriced rather than mispriced or crashing.
    _sub_api_model = config.default_model  # fallback if a response omits .model
    try:
        from openalph.provider import resolve_model_checked
        _sub_pcfg, _sub_api_model = resolve_model_checked(config.default_model, config.providers,
                                                  aliases=config.model_aliases,
                                                  skipped_providers=getattr(config, "skipped_providers", {}))
        _sub_provider_key = getattr(_sub_pcfg, "key", None)
        _sub_provider_type = getattr(_sub_pcfg, "type", None)
    except Exception:
        _sub_api_model = None
        _sub_provider_key = None
        _sub_provider_type = None

    def _write_subagent_bridge() -> None:
        """Fail-soft: write frozen sub-run cost to the callbacks bridge for
        the parent's tool-result JSONL entry. Must never raise (mirrors
        advisor.py's bridge at tools/advisor.py:~415-431).

        kdsn.330: also carries the sub's token counters (``input_tokens`` /
        ``output_tokens``) — the async terminal path (Agent finalizer) reads
        the same bridge for the ``subagent_terminal`` ledger entry. The sync
        consumer (matrix ``_tool_notice``) reads only cost_usd/unpriced_tokens
        with .get() defaults, so the extra keys are inert there (byte-
        identical sync path)."""
        try:
            if callbacks and "subagent_results" in callbacks:
                _key = (parent_room_id, call_id)
                callbacks["subagent_results"][_key] = {
                    "cost_usd": sub_cost,
                    "unpriced_tokens": sub_unpriced,
                    "model": config.default_model,
                    "input_tokens": uncached_input_tokens,
                    "output_tokens": total_output_tokens,
                }
        except Exception:
            pass

    def _accrue_cost(model_s, usage_obj) -> None:
        """Fail-soft cost accrual (F3, kdsn.218 re-audit): a compute_cost failure
        must never convert a successful sub-run into an error — log and treat as
        $0, mirroring the main path's guard in agent._record_turn_usage."""
        nonlocal sub_cost, sub_unpriced
        try:
            # re-audit LOW-1: fall back to the resolved API model if a response
            # omits .model, mirroring the advisor path's `_api_model` fallback.
            _cr = compute_cost(model_s or _sub_api_model, usage_obj,
                               cache_ttl_fallback="1h",
                               provider_key=_sub_provider_key,
                               provider_type=_sub_provider_type)
            sub_cost += _cr.cost_usd
            sub_unpriced += _cr.unpriced_tokens
        except Exception:
            logger.warning("subagent cost: compute_cost failed for model %r; recording $0", model_s)

    # Per-sub vision inbox (kdsn.276): a sub's view_image call lands in the SUB's
    # own context, never the parent's. A plain list inbox + closures; drained at
    # the top of each iteration (before complete()).
    _sub_vision_inbox: list[str] = []

    async def _sub_vision_deposit(tag: str) -> None:
        _sub_vision_inbox.append(tag)

    # Per-sub-agent isolated read registry — prevents sub from using parent's read state
    _sub_read_registry: dict[str, float] = {}
    # Per-sub-agent isolated advisor consult counter — local to this dispatch,
    # not the parent room's (a parent near-cap must not gate the sub).
    _sub_advisor_uses: dict = {}
    # F6 (kdsn.218 remediation): local advisor-cost bridge. A sub keeps the
    # advisor tool; without a bridge here a sub->advisor consult would be costed
    # by neither sub nor parent. run_advisor writes frozen cost keyed by the
    # inner call's tc.id; we drain it after each tool batch into sub_cost.
    _sub_advisor_results: dict = {}

    # --- Parent-turn liveness from REAL sub-run milestones (round-2 F3) -------
    #
    # A sub run produces no output in the parent's room, so without a liveness
    # signal the matrix-layer turn stall watchdog (MatrixBot._process_message,
    # RCA 2026-08-03) would cancel a perfectly healthy long sub run.
    #
    # The signal must be EVIDENCE OF PROGRESS, never elapsed time. The first
    # design pinged every 60s merely because run_subagent had not returned; a
    # sub parked in the same SDK rate-limit retry storm therefore reset the
    # parent watchdog forever while both parent room locks stayed held —
    # preserving the exact incident the watchdog was built to stop.
    #
    # So we fire only on things that actually happened:
    #   * every provider response returned by complete() (including the
    #     truncation-continuation and circuit-breaker summary round trips), and
    #   * every completed tool-call iteration.
    #
    # INTENDED CONSEQUENCE, not a gap: a sub parked inside ONE silent provider
    # call for longer than the parent's turn_stall_timeout_seconds emits no
    # milestone and the parent turn IS cancelled — identical treatment to a
    # stalled parent turn, and the whole point of the unwedge. Do not add a
    # timer-based fallback here.
    #
    # Fail-soft and strictly out-of-band: the hook can never mutate `messages`
    # or the returned ToolResult, and a raising/missing hook (headless + CLI
    # callers have none) must never turn a good sub run into an error.
    _progress_cb = (callbacks or {}).get("turn_progress")

    def _stream_poke():
        # im7t.83: raw watchdog reset per stream event — deliberately not
        # _milestone (its contract is completions/iterations). Same
        # coroutine-closing safety as _milestone.
        if not callable(_progress_cb):
            return
        try:
            _res = _progress_cb()
            if asyncio.iscoroutine(_res):
                _res.close()
        except Exception:
            logger.debug("subagent stream poke hook raised (ignored)", exc_info=True)

    _poke_token = _SUB_PROGRESS_POKE.set(_stream_poke)

    def _milestone(what: str) -> None:
        if not callable(_progress_cb):
            return
        try:
            _res = _progress_cb()
            # A coroutine would need awaiting; we are deliberately sync here so
            # this can be called from anywhere in the loop. Close it to avoid a
            # "never awaited" warning and log — the matrix hook is a plain
            # function by contract.
            if asyncio.iscoroutine(_res):
                _res.close()
                logger.debug(
                    "subagent milestone hook returned a coroutine (%s); "
                    "turn_progress must be a plain callable", what)
        except Exception:
            logger.debug("subagent milestone hook failed (%s)", what, exc_info=True)

    try:
        for iteration in range(iteration_limit):
            iter_start = time.time()

            # GC auto tier (kdsn.305.4): apply a message-list boundary when
            # the estimated context reaches the auto threshold. Invariants in
            # the setup block above.
            if _gc_enabled and not _gc_latched:
                _gc_est = _estimate_context_tokens(messages, anchor=_token_anchor)
                if _gc_est >= _gc_threshold:
                    _gc_outcome = apply_handoff_to_messages(
                        messages,
                        boundary_index=len(messages),
                        task_text=task,
                        trigger="auto",
                    )
                    messages = _gc_outcome["messages"]
                    # kdsn.329: wholesale message replacement — the anchor's
                    # cursor no longer prices the surviving payload.
                    _token_anchor = None
                    _gc_boundary_count += 1
                    _mf = _gc_outcome["manifest"]
                    _append_transcript({
                        "event": "gc_boundary",
                        "iteration": iteration,
                        "boundary": _gc_boundary_count,
                        "manifest": _mf,
                    })
                    _append_log({
                        "event": "gc_boundary",
                        "iteration": iteration,
                        "boundary": _gc_boundary_count,
                        "tokens_before": _mf["tokens_before"],
                        "tokens_after_est": _mf["tokens_after_est"],
                        "messages_before": _mf["messages_before"],
                        "messages_after": _mf["messages_after"],
                    })
                    logger.info(
                        "subagent handoff boundary %d at iteration %d: "
                        "tokens_before=%d tokens_after_est=%d",
                        _gc_boundary_count, iteration,
                        _mf["tokens_before"], _mf["tokens_after_est"],
                    )
                    _gc_post = _estimate_context_tokens(messages, anchor=_token_anchor)
                    if _gc_post >= _gc_threshold:
                        _gc_latched = True
                        _append_transcript({
                            "event": "gc_latched",
                            "iteration": iteration,
                            "reason": "boundary did not clear the auto threshold",
                        })
                        logger.warning(
                            "subagent GC: post-boundary estimate %d still >= "
                            "threshold %d — auto tier latched off for the "
                            "rest of this run", _gc_post, _gc_threshold,
                        )

            # Drain the per-sub vision inbox at the TOP of the iteration (before
            # complete()), so a view_image deposit from the previous batch lands as
            # ONE user message AFTER all tool results of that batch (kdsn.276).
            if _sub_vision_inbox:
                from openalph.agent import _build_user_content
                from openalph.provider import model_supports_vision as _sub_msv
                from openalph.tools.vision import frame_vision_batch
                _tags = list(_sub_vision_inbox)
                _sub_vision_inbox.clear()
                _framed = frame_vision_batch(_tags)
                if _framed:
                    from openalph.agent import MEDIA_TAG_RE as _SUB_MEDIA_RE
                    _paths = [
                        (m.group(1) if (m := _SUB_MEDIA_RE.search(t)) else t)
                        for t in _tags
                    ]
                    messages.append({
                        "role": "user",
                        "content": _build_user_content(
                            _framed, config,
                            vision=_sub_msv(config.default_model, config)),
                    })
                    _append_transcript({
                        "event": "view_image",
                        "iteration": iteration,
                        "paths": _paths,
                        "count": len(_tags),
                    })


            response = await complete(
                config=config,
                system=system,
                messages=list(messages),
                tools=tools_arg,
                max_tokens=max_tokens,
                # kdsn.305.14: always explicit — config.thinking bypassed.
                thinking=effective_effort,
                # im7t.36.38: sub attribution labels (never room_id).
                metrics_labels=_sub_metrics_labels,
            )
            # Milestone: a real provider response came back.
            _milestone("provider_response")

            # Accumulate token counts
            if response.usage:
                uncached_input_tokens += response.usage.input_tokens or 0
                cache_read_tokens += response.usage.cache_read_tokens or 0
                cache_creation_tokens += response.usage.cache_creation_tokens or 0
                total_output_tokens += response.usage.output_tokens or 0
                _accrue_cost(response.model, response.usage)
                # kdsn.329: anchor this run's estimate to the provider's
                # true prompt size (input + cache_read + cache_creation —
                # the uniform formula for both provider types). This block
                # runs BEFORE the assistant message is appended to
                # `messages`, so the char total below prices EXACTLY the
                # payload just sent. Zero true-prompt must not trample an
                # existing anchor.
                _true_prompt = ((response.usage.input_tokens or 0)
                                + (response.usage.cache_read_tokens or 0)
                                + (response.usage.cache_creation_tokens or 0))
                if _true_prompt > 0:
                    _token_anchor = (_true_prompt, _context_char_total(messages))

            # Flight recorder: record this iteration's assistant turn verbatim
            # (content + tool call name/id/input) — out-of-band, does not touch messages.
            _append_transcript({
                "event": "assistant",
                "iteration": iteration,
                "content": response.content,
                "tool_calls": [
                    {"name": tc.name, "id": tc.id, "input": tc.input}
                    for tc in (response.tool_calls or [])
                ],
                # kdsn.305.14 ruling 3: the audit log records the FULL
                # verbatim thinking (text + signature) — never truncated
                # or summarized. Always emitted (empty list when the
                # response carried no thinking).
                "thinking": [
                    {"thinking": tb.thinking, "signature": tb.signature}
                    for tb in (response.thinking or [])
                ],
            })

            # Text response — check for truncation before accepting
            if not response.tool_calls:
                # If the model was cut off by max_tokens, it may have been
                # about to issue a tool call. Inject a continuation prompt
                # and loop instead of returning truncated output.
                if response.stop_reason in ("max_tokens", "length"):
                    logger.warning(
                        "Sub-agent response truncated (stop_reason=%s) at iteration %d, "
                        "injecting continuation prompt",
                        response.stop_reason, iteration,
                    )
                    _append_log({
                        "event": "truncation_recovery",
                        "iteration": iteration,
                        "stop_reason": response.stop_reason,
                        "truncated_content_length": len(response.content),
                    })
                    # Preserve the truncated text and ask the model to continue
                    _trunc_msg = {
                        "role": "assistant",
                        "content": response.content,
                    }
                    # kdsn.305.14: attach-when-present — the continuation
                    # request must replay this turn's thinking for coherence
                    # (no key at all when nothing was emitted; B2).
                    if response.thinking:
                        _trunc_msg["thinking"] = [
                            {"thinking": tb.thinking, "signature": tb.signature}
                            for tb in response.thinking
                        ]
                    messages.append(_trunc_msg)
                    messages.append({
                        "role": "user",
                        "content": (
                            "[SYSTEM: Your previous response was truncated by the token limit "
                            "(stop_reason=" + response.stop_reason + "). You were cut off mid-output. "
                            "Do NOT repeat what you already said. Continue from where you left off, "
                            "and use tools (file_write, shell, etc.) for any large content instead of "
                            "generating it inline.]"
                        ),
                    })
                    completed_iterations += 1
                    continue

                elapsed = time.time() - run_start
                _append_log({
                    "event": "summary",
                    "status": "completed",
                    "stop_reason": response.stop_reason,
                    "total_iterations": completed_iterations,
                    "total_tool_calls": total_tool_calls,
                    "uncached_input_tokens": uncached_input_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_creation_tokens": cache_creation_tokens,
                    "total_output_tokens": total_output_tokens,
                    "peak_context_tokens": peak_context_tokens,
                    "elapsed_seconds": round(elapsed, 3),
                    "model": config.default_model,
                    "task": task,
                })
                _append_transcript({
                    "event": "final",
                    "status": "completed",
                    "response": response.content,
                    "iterations": completed_iterations,
                    "usage": _usage_snapshot(),
                    "elapsed_s": round(elapsed, 3),
                })
                _write_subagent_bridge()
                return ToolResult(content=response.content, is_error=False)

            # Tool calls — execute and loop
            assistant_msg = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": response.tool_calls,
            }
            # kdsn.305.14: attach-when-present — carry the emitted
            # thinking (text + signature) into the replayed message so the
            # next iteration's wire request carries it. No key at all when
            # the response emitted nothing (byte-shape unchanged for
            # non-reasoning models; B2 guard).
            if response.thinking:
                assistant_msg["thinking"] = [
                    {"thinking": tb.thinking, "signature": tb.signature}
                    for tb in response.thinking
                ]
            messages.append(assistant_msg)

            # Import execute_tool here to avoid circular import
            from openalph.tools import execute_tool

            tool_coros = []
            for tc in response.tool_calls:
                tool_config = {}
                for t in sub_tools:
                    if t.name == tc.name:
                        tool_config = t.config
                        break
                tool_coros.append(execute_tool(
                    name=tc.name,
                    input=tc.input,
                    tool_config=tool_config,
                    agent_config=config,
                    callbacks={
                        "read_registry": _sub_read_registry,
                        "get_transcript": lambda: (system, list(messages)),
                        "advisor_uses": _sub_advisor_uses,
                        "advisor_results": _sub_advisor_results,
                        "room_id": "__sub__",
                        # Unique per inner call so concurrent advisor consults
                        # in one batch don't collide on the bridge key (F6).
                        "call_id": tc.id,
                        # view_image seam (kdsn.276): deposit into the sub's own
                        # inbox; the model gate reads the sub's fixed default_model.
                        "vision_deposit": _sub_vision_deposit,
                        "active_model": config.default_model,
                    },
                    # workspace-kdsn.317: A9 — subs inherit the parent's
                    # per-tool executor bridge. Passed only when present so
                    # no-map subs keep the byte-identical legacy call shape.
                    **({"tool_executors": tool_executors}
                       if tool_executors is not None else {}),
                ))

            results = await asyncio.gather(*tool_coros)

            # F6: fold any nested advisor-consult cost into this sub-run's cost.
            if _sub_advisor_results:
                for _adv in _sub_advisor_results.values():
                    try:
                        sub_cost += float(_adv.get("cost_usd", 0.0) or 0.0)
                        sub_unpriced += int(_adv.get("unpriced_tokens", 0) or 0)
                    except (TypeError, ValueError):
                        pass
                _sub_advisor_results.clear()

            error_count = 0
            for tc, result in zip(response.tool_calls, results):
                if result.is_error:
                    error_count += 1
                truncated = truncate_result(result.content, config.truncation_limit)
                wrapped = wrap_tool_result(truncated, tc.name, tc.id)
                # Flight recorder: record the SAME post-redaction, post-truncation
                # `wrapped` bytes that are about to be appended to `messages` below —
                # i.e. exactly what the sub-agent itself saw, never the raw pre-redaction
                # tool output. Out-of-band: this call cannot affect `messages`.
                _append_transcript({
                    "event": "tool_result",
                    "iteration": iteration,
                    "call_id": tc.id,
                    "name": tc.name,
                    "content": wrapped,
                    "is_error": result.is_error,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": wrapped,
                    "is_error": result.is_error,
                })
                logger.debug("Sub-agent tool %s: %s (%d chars)",
                             tc.name, "error" if result.is_error else "ok",
                             len(wrapped))

            tools_called = [tc.name for tc in response.tool_calls]
            total_tool_calls += len(tools_called)
            context_tokens = _estimate_context_tokens(messages, anchor=_token_anchor)
            if context_tokens > peak_context_tokens:
                peak_context_tokens = context_tokens
            iter_elapsed = time.time() - iter_start
            _append_log({
                "event": "iteration",
                "iteration": iteration,
                "tools_called": tools_called,
                "errors": error_count,
                "stop_reason": response.stop_reason,
                "input_tokens": response.usage.input_tokens if response.usage else 0,
                "output_tokens": response.usage.output_tokens if response.usage else 0,
                "context_tokens": context_tokens,
                "elapsed_seconds": round(iter_elapsed, 3),
            })
            completed_iterations += 1
            # Milestone: a tool-call iteration actually completed (tools ran and
            # their results were folded back into the conversation).
            _milestone("tool_iteration")

        # Circuit breaker — request summary from the model
        logger.warning("Sub-agent tool call limit (%d) reached", iteration_limit)
        limit_notice = (
            "[SYSTEM: Tool call limit reached. You MUST now summarize your progress. "
            "State what you completed, what remains, and any partial results. "
            "Do NOT attempt further tool calls.]"
        )
        messages.append({"role": "user", "content": limit_notice})

        # GC auto tier, breaker pass (wave-2 audit, convergent all 3
        # lineages): the summary call ships the largest this list will ever
        # be, and its failure loses the deliverable. Apply a boundary first —
        # REGARDLESS of the turn-start latch (one last best-effort reduction
        # before the deliverable-saving call; it cannot churn: it runs once).
        if _gc_enabled:
            _gc_est = _estimate_context_tokens(messages, anchor=_token_anchor)
            if _gc_est >= _gc_threshold:
                _gc_outcome = apply_handoff_to_messages(
                    messages,
                    boundary_index=len(messages),
                    task_text=task,
                    trigger="breaker",
                )
                messages = _gc_outcome["messages"]
                # kdsn.329: wholesale message replacement — the anchor's
                # cursor no longer prices the surviving payload.
                _token_anchor = None
                _gc_boundary_count += 1
                _mf = _gc_outcome["manifest"]
                _append_transcript({
                    "event": "gc_boundary",
                    "iteration": iteration_limit,
                    "boundary": _gc_boundary_count,
                    "manifest": _mf,
                })
                _append_log({
                    "event": "gc_boundary",
                    "iteration": iteration_limit,
                    "boundary": _gc_boundary_count,
                    "tokens_before": _mf["tokens_before"],
                    "tokens_after_est": _mf["tokens_after_est"],
                    "messages_before": _mf["messages_before"],
                    "messages_after": _mf["messages_after"],
                })
                logger.info(
                    "subagent handoff boundary %d at breaker: "
                    "tokens_before=%d tokens_after_est=%d",
                    _gc_boundary_count,
                    _mf["tokens_before"], _mf["tokens_after_est"],
                )

        elapsed = time.time() - run_start
        _append_log({
            "event": "summary",
            "status": "circuit_breaker",
            "total_iterations": completed_iterations,
            "total_tool_calls": total_tool_calls,
            "uncached_input_tokens": uncached_input_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "total_output_tokens": total_output_tokens,
            "peak_context_tokens": peak_context_tokens,
            "elapsed_seconds": round(elapsed, 3),
            "model": config.default_model,
            "task": task,
        })

        try:
            summary = await complete(
                config=config,
                system=system,
                messages=list(messages),
                tools=None,  # no tools — force text response
                max_tokens=max_tokens,
                # kdsn.305.14: breaker summary round trip carries the same
                # effective effort (A8).
                thinking=effective_effort,
                # im7t.36.38: same sub attribution labels (never room_id).
                metrics_labels=_sub_metrics_labels,
            )
            # Milestone: the summary round trip is a real provider response too.
            _milestone("provider_response")
            if summary.usage:
                _accrue_cost(summary.model, summary.usage)
            final_content = (
                f"⚠️ Sub-agent hit tool call limit ({iteration_limit} iterations). "
                f"Summary:\n\n{summary.content}"
            )
            _append_transcript({
                "event": "final",
                "status": "circuit_breaker",
                "response": final_content,
                "iterations": completed_iterations,
                "usage": _usage_snapshot(),
                "elapsed_s": round(elapsed, 3),
            })
            _write_subagent_bridge()
            return ToolResult(
                content=final_content,
                is_error=True,
            )
        except Exception as e:
            logger.warning("Sub-agent summary generation failed: %s", e)
            final_content = (
                f"⚠️ Sub-agent hit tool call limit ({iteration_limit} iterations). "
                "Summary generation also failed."
            )
            _append_transcript({
                "event": "final",
                "status": "circuit_breaker",
                "response": final_content,
                "iterations": completed_iterations,
                "usage": _usage_snapshot(),
                "elapsed_s": round(elapsed, 3),
            })
            _write_subagent_bridge()
            return ToolResult(
                content=final_content,
                is_error=True,
            )

    except Exception as e:
        elapsed = time.time() - run_start
        _append_log({
            "event": "summary",
            "status": "error",
            "total_iterations": completed_iterations,
            "total_tool_calls": total_tool_calls,
            "uncached_input_tokens": uncached_input_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "total_output_tokens": total_output_tokens,
            "peak_context_tokens": peak_context_tokens,
            "elapsed_seconds": round(elapsed, 3),
            "model": config.default_model,
            "task": task,
            "error": str(e),
        })
        final_content = f"Sub-agent error: {e}"
        _append_transcript({
            "event": "final",
            "status": "error",
            "response": final_content,
            "iterations": completed_iterations,
            "usage": _usage_snapshot(),
            "elapsed_s": round(elapsed, 3),
        })
        _write_subagent_bridge()
        return ToolResult(content=final_content, is_error=True)
    finally:
        # kdsn.330 re-audit (cancelled-sub burn): the bridge write must be
        # a GUARANTEED path — the `except Exception` above does NOT catch
        # CancelledError (operator /stop, `subagent_status cancel`, umbral
        # pre-wipe, process shutdown), so without this finally a cancelled
        # sub's ACCRUED usage/cost never reaches the parent's bridge and
        # the finalizer's durable `cancelled` terminal entry carries a
        # zero burn. Idempotent for the paths that already write it
        # before returning (same key, same frozen counter values), so the
        # sync result stays byte-identical.
        _write_subagent_bridge()
        # im7t.83: clear the sub streaming poke slot on ALL exits (this
        # top-level finally is the guaranteed path — it also runs on
        # CancelledError, which the `except Exception` above does not catch).
        _SUB_PROGRESS_POKE.reset(_poke_token)

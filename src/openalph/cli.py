"""CLI for OpenAlph — manage agents via systemctl and run in dev mode."""

import argparse
import asyncio
import getpass
import json
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

from openalph.config import CONFIG_DIR, load_agent_config, load_config, ConfigError
from openalph.admin import create_agent

logger = logging.getLogger("openalph")


def list_agents() -> list[str]:
    """Return sorted list of agent names from TOML files in CONFIG_DIR."""
    if not CONFIG_DIR.exists():
        return []
    return sorted(p.stem for p in CONFIG_DIR.glob("*.toml"))


def list_headless_agents() -> list[str]:
    """Return sorted 'subdir/name' strings for *.toml files in DIRECT
    subdirectories of CONFIG_DIR (headless/station configs, kdsn.320).

    Only one level deep (deeper nesting is ignored); the 'retired'
    subdir (the agent-retirement convention) is skipped — dead agents
    are not headless configs. These are visible via `list --all` but
    never enter list_agents() (the start/stop/restart 'all' blast
    radius stays top-level-only).
    """
    if not CONFIG_DIR.exists():
        return []
    names = []
    for subdir in sorted(CONFIG_DIR.iterdir()):
        if not subdir.is_dir() or subdir.name == "retired":
            continue
        for p in subdir.glob("*.toml"):
            names.append(f"{subdir.name}/{p.stem}")
    return sorted(names)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="openalph", description="Manage OpenAlph agents.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parser.set_defaults(command=None)

    sub = parser.add_subparsers(dest="command")
    sub.required = True

    # start / stop / restart
    for cmd in ("start", "stop", "restart"):
        p = sub.add_parser(cmd)
        p.add_argument("agent")

    # status
    p = sub.add_parser("status")
    p.add_argument("agent", nargs="?", default=None)

    # list
    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true",
                   help="Also list headless/station configs from CONFIG_DIR subdirs")

    # logs
    p = sub.add_parser("logs")
    p.add_argument("agent")
    p.add_argument("-f", "--follow", action="store_true", default=False)

    # new-agent
    p = sub.add_parser("new-agent")
    p.add_argument("name")
    p.add_argument("--dry-run", action="store_true", default=False)
    # BUG-2: without this, a re-run silently replaced a live agent's config
    # and OPERATIONS.md with the CHANGE_ME skeleton.
    p.add_argument(
        "--force", action="store_true", default=False,
        help="Overwrite an existing agent's config and OPERATIONS.md "
             "(default: existing files are left alone)",
    )

    # run
    p = sub.add_parser("run")
    p.add_argument("agent")
    p.add_argument("-v", "--verbose", action="store_true", dest="verbose")

    # monitor
    p = sub.add_parser("monitor")
    p.add_argument("agent")

    # showprompt
    p = sub.add_parser("showprompt", help="Display the full assembled system prompt")
    p.add_argument("agent")

    # chat
    p = sub.add_parser("chat", help="Interactive CLI session with an agent")
    p.add_argument("agent")
    p.add_argument("--room", default=None, help="Custom room ID for session isolation")
    p.add_argument("--truncate", type=int, default=None,
                     help="Tool-result preview character limit (default 200, 0=unlimited)")

    # exec — one-shot headless turn (Stigmergy worker driver, bead workspace-e2uh.149).
    # No Matrix, no chat loop: a fresh Agent, a single handle_input, and
    # EXACTLY ONE JSON line on stdout (everything else — including all
    # logging — goes to stderr). Since kdsn.322 T3 the turn is durable:
    # cage-local SessionLog + full callbacks (see the module section
    # above).
    p = sub.add_parser("exec", help="Run one headless agent turn and emit one JSON result line")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--agent",
                   help="Agent name, top-level config in CONFIG_DIR (systemd agents only)")
    g.add_argument("--config",
                   help="Explicit path to an agent TOML (headless/station configs "
                        "in CONFIG_DIR subdirs)")
    p.add_argument("--task-file", required=True,
                   help="Path to the task prompt file, or - for stdin")
    p.add_argument("--model", default=None,
                   help="Override the agent's default model (provider/model)")
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh"),
                   default=None, help="Reasoning effort (card-native values)")
    p.add_argument("--max-turns", type=int, default=None,
                   help="Override max tool-call iterations for this run")
    p.add_argument("--soft-deadline", type=int, default=None,
                   help="Soft wall-clock deadline in seconds for this run: "
                        "at this much turn elapsed time the "
                        "deadline-winddown reminder fires (once per turn)")
    p.add_argument("--tools", default=None,
                   help="Comma-separated builtin tool names; omitted preserves "
                        "workspace discovery, while an explicit empty or "
                        "whitespace-only value selects no tools")
    p.add_argument("--room", default=None,
                   help="Room label for history isolation (default: _exec)")
    p.add_argument("--project", default=None,
                   help="Active project name (memory/projects/<name>/ must "
                        "exist): declared in the cage SessionLog before the "
                        "turn so the handoff machinery frames the durable "
                        "package from it (validated before any inference)")
    p.add_argument("--system-prompt-file", default=None,
                   help="Path to a prompt artifact delivered as the agent's "
                        "system prompt, byte-faithful (no preamble). The "
                        "injection-defense footer is appended unless the "
                        "agent's config sets injection_defense = false.")
    p.add_argument("--submit-schema", default=None,
                   help="JSON Schema file (forced-tool shape: name/strict/"
                        "description/input_schema) merged INTO the "
                        "declare_done terminal tool for this run: a valid "
                        "declaration ends the turn — its (coerced, "
                        "validated) payload becomes the result JSON line's "
                        "top-level `result` field. A schema run ending "
                        "without a successful declaration FAILS (exit 1, "
                        "no `result` field). Implies --require-declaration.")
    p.add_argument("--require-declaration", action="store_true",
                   help="Strict declaration enforcement (zero-payload "
                        "contract): ensure exactly one core declare_done "
                        "tool is registered for this run even if workspace "
                        "discovery or --tools omitted it, and require a "
                        "successful terminal declaration for a clean "
                        "ending. An undeclared/cap/other non-declared "
                        "clean-looking ending FAILS (exit 1, no `result`, "
                        "no `conclusion`). Implied by --submit-schema.")

    return parser.parse_args(argv)


def _systemctl(action: str, agent: str):
    """Run a systemctl command with helpful error on permission failure."""
    try:
        subprocess.run(
            ["systemctl", action, f"openalph@{agent}.service"],
            check=True,
        )
    except subprocess.CalledProcessError:
        import os
        if os.geteuid() != 0:
            print(f"Failed to {action} openalph@{agent}. Try: sudo openalph {action} {agent}",
                  file=sys.stderr)
        sys.exit(1)


def cmd_start(args):
    if args.agent == "all":
        agents = list_agents()
        if not agents:
            print("No agents found.", file=sys.stderr)
            sys.exit(1)
        for agent in agents:
            print(f"Starting {agent}...")
            _systemctl("start", agent)
        print(f"Started {len(agents)} agent(s).")
    else:
        _systemctl("start", args.agent)


def cmd_stop(args):
    if args.agent == "all":
        agents = list_agents()
        if not agents:
            print("No agents found.", file=sys.stderr)
            sys.exit(1)
        for agent in agents:
            print(f"Stopping {agent}...")
            _systemctl("stop", agent)
        print(f"Stopped {len(agents)} agent(s).")
    else:
        _systemctl("stop", args.agent)


def cmd_restart(args):
    if args.agent == "all":
        agents = list_agents()
        if not agents:
            print("No agents found.", file=sys.stderr)
            sys.exit(1)
        for agent in agents:
            print(f"Restarting {agent}...")
            _systemctl("restart", agent)
        print(f"Restarted {len(agents)} agent(s).")
    else:
        _systemctl("restart", args.agent)


def cmd_status(args):
    agents = [args.agent] if args.agent else list_agents()
    for agent in agents:
        subprocess.run(
            ["systemctl", "status", f"openalph@{agent}.service"],
            check=False,
        )


def cmd_list(args):
    agents = list_agents()
    if not agents:
        print("No agents configured.")
    else:
        for agent in agents:
            print(agent)
    if getattr(args, "all", False):
        headless = list_headless_agents()
        if headless:
            print()
            print("# headless/station configs (excluded from start/stop/restart 'all'):")
            for name in headless:
                print(name)


def cmd_logs(args):
    cmd = ["journalctl", "-u", f"openalph@{args.agent}.service"]
    if args.follow:
        cmd.append("-f")
    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        pass


def cmd_new_agent(args):
    ops = create_agent(
        args.name, dry_run=args.dry_run, force=getattr(args, "force", False)
    )
    if args.dry_run:
        print("Dry run — planned operations:")
        for i, op in enumerate(ops, 1):
            print(f"  {i}. [{op.kind}] {op.description}")
        print(f"\n{len(ops)} operations planned. Run without --dry-run to execute.")
    else:
        print(f"Agent '{args.name}' created successfully ({len(ops)} operations).")


def cmd_run(args):
    from openalph.agent import Agent
    from openalph.matrix import MatrixBot

    try:
        config = load_agent_config(args.agent)
    except ConfigError as e:
        logger.error("Config error: %s", e)
        sys.exit(1)

    if config.matrix is None:
        print("Error: No [matrix] section in config", file=sys.stderr)
        sys.exit(1)

    # kdsn.292: best-effort ntfy alert when the DEFAULT provider is degraded.
    # Runs before Matrix connect (alerts even if the homeserver is down) and
    # is DEFENSIVELY wrapped — a startup alert must never take the agent down;
    # maybe_notify_default_degraded is itself fail-soft, this is belt+braces.
    try:
        from openalph.notify import maybe_notify_default_degraded
        maybe_notify_default_degraded(config)
    except Exception:
        logger.exception("degraded-start ntfy alert path failed (ignored)")

    agent = Agent(config)
    bot = MatrixBot(agent, config.matrix)

    async def run():
        loop = asyncio.get_running_loop()
        stop = loop.create_future()

        def _signal_handler():
            if not stop.done():
                stop.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _signal_handler)

        bot_task = asyncio.create_task(bot.start())
        logger.info("Agent '%s' running (model: %s)", config.name, config.default_model)
        await stop
        logger.info("Shutting down...")
        await bot.stop()
        try:
            await asyncio.wait_for(bot_task, timeout=5.0)
        except asyncio.TimeoutError:
            bot_task.cancel()
            try:
                await bot_task
            except asyncio.CancelledError:
                pass

    asyncio.run(run())


def cmd_monitor(args):
    """Live tail of agent JSONL logs with formatted output."""
    import json
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    # Read workspace path directly from TOML — monitor never needs API keys,
    # so skip load_agent_config which triggers api_key_cmd (op CLI prompts).
    import tomllib
    config_path = CONFIG_DIR / f"{args.agent}.toml"
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)
    try:
        with config_path.open("rb") as f:
            toml_data = tomllib.load(f)
        workspace = Path(toml_data.get("workspace", {}).get("path", ""))
        agent_name = toml_data.get("agent", {}).get("name", args.agent)
    except Exception as e:
        print(f"Failed to read config: {e}", file=sys.stderr)
        sys.exit(1)

    logs_dir = workspace / "logs"
    if not logs_dir.is_dir():
        print(f"No logs directory: {logs_dir}", file=sys.stderr)
        sys.exit(1)

    # ANSI colors
    DIM = "\033[2m"
    BOLD = "\033[1m"
    CYAN = "\033[36m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    MAGENTA = "\033[35m"
    RESET = "\033[0m"

    def format_entry(entry: dict) -> str:
        ts = entry.get("ts", "")
        try:
            dt = datetime.fromisoformat(ts).astimezone()
            time_str = dt.strftime("%H:%M:%S")
        except (ValueError, TypeError):
            time_str = ts[:8] if ts else "??:??:??"

        model = entry.get("model", "?")
        # Shorten model name: "anthropic/claude-opus-4-6" → "opus-4-6"
        short_model = model.split("/")[-1] if "/" in model else model

        in_tok = entry.get("input_tokens", 0)
        out_tok = entry.get("output_tokens", 0)
        latency = entry.get("latency_ms", 0)
        latency_s = latency / 1000 if latency else 0

        tool_calls = entry.get("tool_calls", [])
        preview = entry.get("content_preview", "").replace("\n", " ")[:120]

        # Room ID → short form: "!ABC...XYZ:server" → "ABC..XYZ"
        room = entry.get("room_id", "")
        if room.startswith("!") and ":" in room:
            room_short = room[1:room.index(":")]
            if len(room_short) > 8:
                room_short = room_short[:4] + ".." + room_short[-4:]
        else:
            room_short = room[:10]

        lines = []

        # Header line
        header = (
            f"{DIM}{time_str}{RESET} "
            f"{CYAN}{short_model}{RESET} "
            f"{DIM}[{room_short}]{RESET} "
            f"{GREEN}{in_tok:,}→{out_tok:,}tok{RESET} "
            f"{DIM}{latency_s:.1f}s{RESET}"
        )
        lines.append(header)

        # Tool calls
        for tc in tool_calls:
            name = tc.get("name", "?")
            tc_input = tc.get("input", {})
            is_err = tc.get("is_error", False)
            color = RED if is_err else YELLOW
            status = "x" if is_err else "->"

            # Compact input preview
            if name == "shell":
                detail = tc_input.get("command", "")[:80]
            elif name == "file_read":
                detail = tc_input.get("path", "")
            elif name == "file_write":
                detail = tc_input.get("path", "")
            elif name == "file_edit":
                detail = tc_input.get("path", "")
            elif name == "web_search":
                detail = tc_input.get("query", "")[:60]
            elif name == "web_fetch":
                detail = tc_input.get("url", "")[:60]
            elif name == "subagent":
                task = tc_input.get("task", "")[:60]
                model_override = tc_input.get("model", "")
                detail = f"{model_override + ': ' if model_override else ''}{task}"
            elif name == "memory_search":
                detail = tc_input.get("query", "")[:60]
            else:
                detail = str(tc_input)[:60]

            lines.append(f"  {color}{status} {name}{RESET} {DIM}{detail}{RESET}")

        # Content preview (if any, and not just tool calls)
        if preview:
            lines.append(f"  {MAGENTA}>{RESET} {DIM}{preview}{RESET}")

        return "\n".join(lines)

    def current_log_path():
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return logs_dir / f"{agent_name}-{date_str}.jsonl"

    def follow(get_path):
        """Yield new lines from the CURRENT per-day log file, following the
        rotation across UTC midnight and waiting for the file to appear.

        BUG-11: the old tail_file() opened one fd and looped it forever, so
        after midnight -- when the agent starts a new <agent>-<date>.jsonl --
        the monitor went permanently silent (the rotation check had an empty
        body). And if today's file didn't exist yet at start (agent idle since
        midnight), it returned immediately and the command exited 0 after the
        banner, appearing to work while monitoring nothing. This re-resolves
        the path, reopens on date change, and polls for a missing file instead
        of giving up.
        """
        fh = None
        cur = None
        first_open = True
        try:
            while True:
                path = get_path()
                if fh is None or path != cur:
                    if fh is not None:
                        fh.close()
                        first_open = False  # a rotation, not the initial open
                    # Wait for the file to exist rather than exiting.
                    while not path.exists():
                        time.sleep(0.5)
                        path = get_path()
                    fh = open(path, "r")
                    # Initial open: start at end (only new lines). Rotation:
                    # start at the beginning so the new day's early entries
                    # aren't missed.
                    fh.seek(0, 2) if first_open else fh.seek(0, 0)
                    cur = path
                line = fh.readline()
                if line:
                    yield line
                elif get_path() != cur:
                    continue  # date rolled over — reopen on next loop
                else:
                    time.sleep(0.3)
        finally:
            if fh is not None:
                fh.close()

    print(f"{BOLD}Monitoring {agent_name}{RESET} — {logs_dir}", file=sys.stderr)
    print(f"{DIM}Ctrl+C to stop{RESET}\n", file=sys.stderr)

    try:
        for line in follow(current_log_path):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                print(format_entry(entry))
            except json.JSONDecodeError:
                print(f"{DIM}(malformed: {line[:80]}){RESET}")
    except KeyboardInterrupt:
        print(f"\n{DIM}Monitor stopped.{RESET}", file=sys.stderr)


def cmd_showprompt(args):
    """Display the full assembled system prompt and available tools for an agent.

    Only needs the workspace path — does not resolve API keys, so it works
    without the agent's credentials (e.g. when run as a different user).
    """
    import tomllib
    from pathlib import Path
    from openalph.prompt import assemble_prompt
    from openalph.tools import discover_tools

    config_path = CONFIG_DIR / f"{args.agent}.toml"
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    try:
        with config_path.open("rb") as f:
            toml_data = tomllib.load(f)
        workspace = Path(toml_data.get("workspace", {}).get("path", ""))
        if not workspace.is_dir():
            print(f"Workspace not found: {workspace}", file=sys.stderr)
            sys.exit(1)
    except Exception as e:
        print(f"Failed to read config: {e}", file=sys.stderr)
        sys.exit(1)

    # Extract model aliases for prompt assembly
    aliases_section = toml_data.get("model_aliases", {})
    model_aliases = {k: v for k, v in aliases_section.items() if isinstance(v, str)}

    # PHIL-1: honour the agent's own injection_defense setting, so this
    # command shows what the agent ACTUALLY receives. A prompt inspector that
    # ignores a prompt-affecting flag is worse than none -- it is the tool an
    # operator would use to check the claim.
    injection_defense = toml_data.get("agent", {}).get("injection_defense", True)
    if not isinstance(injection_defense, bool):
        injection_defense = True

    # workspace-kdsn.305: CONTINUITY.md (the 8th operator file) is gated on
    # [context] handoff_enabled — pass the same flag the live agent passes
    # (agent.py assembles with config.context.handoff_enabled). A prompt
    # inspector that ignores a prompt-affecting flag is worse than none
    # (PHIL-1, same principle as injection_defense above). The fail-loud
    # parser raises ConfigError on a bad [context] value rather than
    # previewing a prompt the agent would refuse to build.
    from openalph.config import _parse_context_handoff_config
    gc_enabled = _parse_context_handoff_config(toml_data).handoff_enabled

    prompt = assemble_prompt(
        workspace,
        model_aliases=model_aliases,
        injection_defense=injection_defense,
        gc_enabled=gc_enabled,
    )
    if prompt:
        print(prompt)
    else:
        print("(empty prompt — no workspace files found)", file=sys.stderr)

    # Show tools available via API tool parameter
    tools = discover_tools(workspace)
    if tools:
        print("\n## Available Tools (passed via API, not in prompt)\n")
        for tool in tools:
            params = ", ".join(tool.parameters.get("properties", {}).keys())
            print(f"- **{tool.name}**: {tool.description}")
            if params:
                print(f"  Parameters: {params}")
    else:
        print("\n(no tools configured)", file=sys.stderr)


# ---------------------------------------------------------------------------
# exec — one-shot headless turn (Stigmergy worker driver, bead .149)
# ---------------------------------------------------------------------------
#
# Design invariants (bead149-build-spec.md §3; kdsn.322 T3, spec §3.5):
#   * EXACTLY ONE json.dumps line on stdout. Every log line, warning, tool
#     notice, and error message goes to stderr. The Stigmergy driver parses
#     the raw stdout as one JSON object — any stray byte breaks
#     classification, so stdout discipline is load-bearing.
#   * Cage-local SessionLog + full callbacks (kdsn.322 T3 — the P1 fix):
#     the old "no SessionLog, no HeadlessSinks, no chat plumbing" invariant
#     is RETIRED. exec turns are durable (reminders, boundary markers, and
#     user/assistant/tool entries append as the turn runs) and the full
#     build_callbacks dict reaches handle_input (apply_handoff_boundary
#     seam, set_active_project, log_reminder). HeadlessSinks keep notices
#     on stderr. The SessionLog is append-only, NEVER rehydrated (spec
#     §3.5.5: durability substrate, not a resume mechanism).
#   * --model / --max-turns are config-level replacements done BEFORE Agent
#     construction (run_subagent's `replace(config, default_model=model)`
#     pattern).
#   * Exit codes: 0 done / 1 failed / 2 infra / 3 wedged (the JSON is
#     authoritative; the code is a coarse mirror).


# Charter-native effort surface → OA `thinking=` kwarg (spec §2.8). "high"
# is card-native on the Synthetic GLM/Kimi cards (lh3c.11 wire probe: 1:1
# pass-through; xhigh≈max at the model level) — SB ruling 2026-09-02
# legalizes it for the subscription worker rungs. "max" stays rejected
# (non-card-native xhigh alias).
_EXEC_EFFORT_MAP = {"none": "off", "low": "low", "medium": "medium",
                    "high": "high", "xhigh": "xhigh"}

# Stigmergy relay deny marker (bead .147/.134): a machine-readable
# x-stigmergy-deny-reason header and/or a JSON body
# {"error":{"type":"stigmergy_relay_deny","reason":...}}.
_EXEC_DENY_REASON_HEADER = "x-stigmergy-deny-reason"
_EXEC_DENY_TYPE_MARKER = "stigmergy_relay_deny"

# Bound for the result detail string (spec §3.8: 500 chars).
_EXEC_DETAIL_MAX = 500

# Bound for the tool trace (spec §3.7: names + is_error only, cap 50).
_EXEC_TOOL_TRACE_CAP = 50

# Transport / infra error classes: genuinely-forwarded upstream failures
# (spec §3.8). Checked by type-name across the exception + __cause__ chain
# so the check does not hard-import httpx/openai here (they are already
# process deps via openalph.provider, but name-matching keeps the seam
# import-free and resilient to provider re-raises).
_EXEC_INFRA_EXC_NAMES = {
    "RemoteProtocolError",   # httpx.RemoteProtocolError
    "APITimeoutError",       # openai.APITimeoutError (httpx.TimeoutException)
    "ConnectError",          # httpx.ConnectError
    "APIConnectionError",    # openai.APIConnectionError (wraps httpx connect)
    "TimeoutException",      # httpx.TimeoutException base
}
# HTTP-error marker classes: any of these in the chain is an upstream/relay
# HTTP failure; the deny marker then decides failed-vs-infra.
_EXEC_HTTP_EXC_NAMES = {
    "APIStatusError",        # openai.APIStatusError
    "APIError",              # openai.APIError (base; has .response)
    "HTTPStatusError",       # httpx.HTTPStatusError
}


def _exec_bounded_detail(detail: str) -> str:
    """Bound the result detail to _EXEC_DETAIL_MAX chars (spec §3.8)."""
    if len(detail) <= _EXEC_DETAIL_MAX:
        return detail
    return detail[:_EXEC_DETAIL_MAX]


# Audit F-A (HIGH): the JSON type keywords the dispatch-site validation
# gate understands — the loader's known-keyword set. A run schema whose
# property types fall outside this set is malformed and fails loud at
# load (never reaches the wire to silently no-op or invert the gate).
_EXEC_SCHEMA_TYPE_KEYWORDS = (
    "string", "integer", "number", "boolean", "object", "array", "null",
)


def _exec_validate_run_schema(input_schema: dict, path: str) -> None:
    """Structurally validate a --submit-schema run schema (audit F-A).

    The dispatch-site gate (_coerce_terminal_payload in agent.py)
    iterates `required` and reads each property's `type`. A schema of
    the wrong INNER shape would not just miss validation — it would
    INVERT the gate: a bare-string `required` is char-iterated (garbage
    payloads pass, real payloads fail with per-letter errors), a
    dict-shaped property `type` raises TypeError into the loop, a
    non-dict `properties` silently no-ops every check. The loader is
    the single point a run schema enters the process (per-run, never
    cached), so it is the gate's gate: fail loud here, before any model
    call (same contract as the missing-name check).

    Accepted inner shapes: `properties` absent or a dict of name ->
    dict spec; a spec's `type` absent, a known keyword
    (string|integer|number|boolean|object|array|null), or a list of
    known keywords; `required` absent or a list of strings. Any other
    shape is a ValueError naming the path.
    """
    def _known_type(t):
        if isinstance(t, str):
            return t in _EXEC_SCHEMA_TYPE_KEYWORDS
        if isinstance(t, list):
            return all(
                isinstance(x, str) and x in _EXEC_SCHEMA_TYPE_KEYWORDS
                for x in t)
        return False

    props = input_schema.get("properties")
    if props is not None and not isinstance(props, dict):
        raise ValueError(
            f"Submit schema 'input_schema.properties' must be an object "
            f"(map of property name -> spec): {path}")
    if isinstance(props, dict):
        for pname, spec in props.items():
            if not isinstance(spec, dict):
                raise ValueError(
                    f"Submit schema property '{pname}' must be an object: "
                    f"{path}")
            t = spec.get("type")
            if t is not None and not _known_type(t):
                raise ValueError(
                    f"Submit schema property '{pname}' has unknown type "
                    f"{t!r} (expected one of "
                    f"{', '.join(_EXEC_SCHEMA_TYPE_KEYWORDS)}, or a list "
                    f"of them): {path}")
    required = input_schema.get("required")
    if required is not None and not (
            isinstance(required, list)
            and all(isinstance(r, str) for r in required)):
        raise ValueError(
            f"Submit schema 'required' must be a list of strings: {path}")


def _resolve_exec_tools(names: list[str]) -> list:
    """Resolve --tools names against the BUILTIN_TOOLS registry.

    Bypasses discover_tools entirely (the worker workspace has no tools/
    dir). Raises ValueError on any unknown name; the caller maps that to
    stderr + exit 1.
    """
    from openalph.tools import BUILTIN_TOOLS, ToolDef

    defs = []
    for name in names:
        if not name:
            continue
        if name not in BUILTIN_TOOLS:
            raise ValueError(
                f"Unknown tool '{name}'. Available tools: "
                f"{', '.join(sorted(BUILTIN_TOOLS.keys()))}"
            )
        builtin = BUILTIN_TOOLS[name]
        defs.append(ToolDef(
            name=name,
            description=builtin["description"],
            parameters=builtin["parameters"].copy(),
            config=builtin["config"].copy(),
        ))
    return defs


def _exec_load_submit_schema(path: str):
    """Load a --submit-schema file into ("declare_done", merged ToolDef).

    Stigmergy Decision 18 (bead workspace-e2uh.152): the station-contract
    primitive. The file is a forced-tool-shaped JSON schema — the same
    shape as a BUILTIN_TOOLS entry plus `strict`
    ({"name", "strict", "description", "input_schema"}, e.g. stigmergy's
    submit_validation) — because that is the shape the provider
    grammar-constrains via _convert_tools_for_provider's `strict` path
    (kdsn.304). Overlay merge (workspace-kdsn.350.4, design memo §6):
    the returned ToolDef is the merged WIRE def — always named
    `declare_done`, with the run schema as its input_schema (the
    schema's own `name` is provenance only, kept in
    config["run_schema_name"]). The config carries the loop's terminal
    check: `terminal=True` (never execute — capture and end the turn),
    `strict` (the schema's own value, honored per-call by
    Agent.handle_input), and `run_schema_name`.

    Fail-loud contract (same as --task-file / --system-prompt-file):
    unreadable file, non-JSON, non-object JSON, missing/blank `name`,
    missing/non-object `input_schema`, or a structurally malformed run
    schema (audit F-A: non-dict `properties`, non-dict property spec,
    unknown/mis-shaped property `type` keyword, non-list or
    non-string-list `required`) all raise (FileNotFoundError /
    ValueError naming the path) and the caller maps them to stderr +
    exit 1 BEFORE any model call — a bad schema burns nothing, and a
    malformed schema can never reach the dispatch site to invert the
    validation gate.
    """
    from openalph.tools import ToolDef

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Submit schema file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        # OSError: unreadable mid-read (is_file passed but read failed);
        # ValueError: not JSON (json.JSONDecodeError subclasses it).
        raise ValueError(f"Submit schema file is not valid JSON: {path}") from e
    if not isinstance(data, dict):
        raise ValueError(
            f"Submit schema must be a JSON object with 'name' and "
            f"'input_schema': {path}")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Submit schema missing 'name': {path}")
    input_schema = data.get("input_schema")
    if not isinstance(input_schema, dict):
        raise ValueError(
            f"Submit schema missing 'input_schema' object: {path}")
    # Audit F-A (HIGH): the dispatch-site gate iterates `required` and
    # reads property `type`s — validate the INNER shape NOW (fail loud)
    # so a malformed schema can never invert the gate at runtime.
    _exec_validate_run_schema(input_schema, path)
    description = data.get("description")
    if not isinstance(description, str) or not description:
        description = ""
    # Overlay merge (workspace-kdsn.350.4, design memo §6): the run schema
    # merges INTO declare_done — exactly ONE terminal tool per exec run,
    # always named declare_done, with the run schema as its input_schema
    # (and its description). The schema's own `name` never reaches the
    # wire; it is retained as config["run_schema_name"] provenance only.
    return "declare_done", ToolDef(
        name="declare_done",
        description=description,
        parameters=input_schema,
        config={"terminal": True, "strict": bool(data.get("strict")),
                "run_schema_name": name},
    )


def _exec_ensure_single_declare_done(agent, terminal_def) -> None:
    """Guarantee EXACTLY ONE declare_done ToolDef in agent.tools (in place).

    workspace-kdsn.350.20 (bead .11): the single exact-one-terminal
    registration path, shared by BOTH strict-exec cases —

    * --submit-schema: `terminal_def` is the merged overlay ToolDef
      (carries config terminal=True / strict / run_schema_name); the
      caller additionally sets agent._terminal_tool.
    * --require-declaration (no schema): `terminal_def` is the CORE
      builtin zero-payload declare_done def (config carries no terminal
      key — the agent loop's tool-identity dispatch site gives it
      terminal semantics; the per-run exec _terminal_tool is NOT set).

    Either way the incoming list may be None, may carry DUPLICATES
    (e.g. --tools declare_done,declare_done — _resolve_exec_tools does
    not de-dup), or may omit declare_done entirely (fresh agent with
    discovery bypassed). The final inventory must contain exactly one:
    the supplied def takes the FIRST existing declare_done position
    (replace-in-place; every further duplicate is dropped), and is
    appended when none is present. Every non-declare_done tool keeps
    its position and count.
    """
    tools = getattr(agent, "tools", None) or []
    kept = []
    replaced = False
    for t in tools:
        if getattr(t, "name", None) == "declare_done":
            if not replaced:
                kept.append(terminal_def)
                replaced = True
            # further duplicates: dropped
        else:
            kept.append(t)
    if not replaced:
        kept.append(terminal_def)
    agent.tools = kept


def _exec_ceil_to_int(v) -> int:
    """Coerce a usage value to a non-negative int (zeros on failure)."""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 0
    return n if n >= 0 else 0


def _exec_partial_usage(agent, room_id: str) -> dict:
    """Best-effort 4-key usage {in, cached, out, reasoning} for a room.

    Reads agent.last_turn_usage(room_id) (the real Agent's per-turn delta:
    input/output/cache_read/cache_creation tokens). Zeros when unavailable —
    never fabricated, never negative. The relay JSONL is the authoritative
    meter; this is only the driver's view of what the turn reported.
    """
    ltu = None
    try:
        ltu = agent.last_turn_usage(room_id)
    except Exception:
        ltu = None
    if not isinstance(ltu, dict):
        return {"in": 0, "cached": 0, "out": 0, "reasoning": 0}
    return {
        "in": _exec_ceil_to_int(ltu.get("input_tokens", 0)),
        "cached": _exec_ceil_to_int(ltu.get("cache_read_tokens", 0)),
        "out": _exec_ceil_to_int(ltu.get("output_tokens", 0)),
        # OA does not surface a separate reasoning-token count; reasoning
        # tokens are folded into output_tokens by the provider adapters.
        # Never fabricated — fixed 0 (spec §3.7: never fabricated).
        "reasoning": 0,
    }


def _exec_iteration_cap_reached(agent, room_id: str) -> bool:
    """Return whether THIS fresh exec turn exhausted its iteration budget.

    Agent.handle_input books ``cap_exhausted`` only on its real forced-summary
    cap path. That structured per-turn evidence is authoritative: history text
    is untrusted and may quote the model-facing cap instruction in a task,
    assistant answer, or tool result without any cap having occurred.
    """
    marker_fn = getattr(agent, "last_turn_declaration", None)
    if not callable(marker_fn):
        return False
    try:
        return marker_fn(room_id) == "cap_exhausted"
    except Exception:
        return False


def _exec_collect_tool_trace() -> list:
    """Return (trace_list, async_on_tool_call) — trace holds
    {name, is_error, executed} entries bounded to _EXEC_TOOL_TRACE_CAP,
    names-only (post-mortem aid). ``executed`` is False only for calls the
    terminal tool ended before running ("not executed: turn ended by
    terminal tool", agent.py terminal-batch semantics) — bead .162 audit
    fix: the station filing tripwire counts ONLY these as batch-lost, so
    healthy in-session retries (rejected then re-called) never read as
    losses."""
    trace = []

    async def _on_tool_call(call_id, name, input_data, result, is_error):
        if len(trace) < _EXEC_TOOL_TRACE_CAP:
            not_executed = isinstance(result, str) and result.startswith(
                "not executed"
            )
            trace.append(
                {
                    "name": name,
                    "is_error": bool(is_error),
                    "executed": not not_executed,
                }
            )

    return trace, _on_tool_call


def _exec_find_deny_reason(exc: BaseException) -> str | None:
    """Walk the exception + __cause__ chain for a Stigmergy relay deny.

    Returns the reason string if found, else None. Detects BOTH the
    x-stigmergy-deny-reason header (any object carrying .response.headers or
    .headers) and the machine-readable body
    {"error":{"type":"stigmergy_relay_deny","reason":...}} (any object
    carrying .response with a readable .text/.body or .body — the body may
    be a str/bytes or an already-parsed JSON dict).
    """
    seen = set()
    chain = []
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)

    for obj in chain:
        # Header form: .response.headers or a bare .headers mapping.
        for headers in _exec_candidate_headers(obj):
            try:
                reason = headers.get(_EXEC_DENY_REASON_HEADER)
            except Exception:
                reason = None
            if isinstance(reason, str) and reason:
                return reason

        # Body form: every candidate body location (the SDK's .body may be an
        # already-parsed dict that is NOT the deny body, so scan ALL of them
        # and return the first one carrying the marker).
        for parsed in _exec_candidate_bodies(obj):
            err = parsed.get("error")
            if isinstance(err, dict) and \
                    err.get("type") == _EXEC_DENY_TYPE_MARKER:
                reason = err.get("reason")
                if isinstance(reason, str) and reason:
                    return reason
    return None


def _exec_candidate_headers(obj) -> list:
    """Return header mappings reachable from an exception object (best-effort)."""
    out = []
    resp = getattr(obj, "response", None)
    for h in (getattr(obj, "headers", None),
              getattr(resp, "headers", None)):
        if isinstance(h, dict):
            out.append(h)
        elif h is not None and hasattr(h, "get"):
            out.append(h)
    return out


def _exec_candidate_bodies(obj) -> list:
    """Best-effort extraction of error bodies from an exception object.

    Yields a parsed JSON dict for EVERY candidate location that parses as a
    JSON object: the SDK's pre-parsed .body (dict), the httpx response
    .text/.content (str/bytes of JSON), and a bare .message. The caller
    returns the first candidate carrying the deny marker, so a non-marker
    body at one location never shadows the marker at another.
    """
    resp = getattr(obj, "response", None)
    cands = [getattr(obj, "body", None),
             getattr(resp, "text", None),
             getattr(resp, "content", None),
             getattr(obj, "message", None)]
    out = []
    for cand in cands:
        if isinstance(cand, dict):
            out.append(cand)
        elif isinstance(cand, str) and cand:
            try:
                parsed = json.loads(cand)
            except (ValueError, TypeError):
                continue
            if isinstance(parsed, dict):
                out.append(parsed)
        elif isinstance(cand, (bytes, bytearray)):
            try:
                parsed = json.loads(bytes(cand).decode("utf-8", "replace"))
            except (ValueError, TypeError, UnicodeDecodeError):
                continue
            if isinstance(parsed, dict):
                out.append(parsed)
    return out


def _exec_chain_has_infra_transport(exc: BaseException) -> bool:
    """True if the exception + __cause__/__context__ chain carries a
    transport-level error (RemoteProtocolError / APITimeout / ConnectError /
    APIConnectionError / TimeoutException)."""
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in _EXEC_INFRA_EXC_NAMES:
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _exec_chain_has_http_error(exc: BaseException) -> bool:
    """True if the chain carries an HTTP-status error (openai.APIStatusError /
    httpx.HTTPStatusError / openai.APIError)."""
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in _EXEC_HTTP_EXC_NAMES:
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _exec_classify_exception(exc: BaseException) -> tuple[str, str | None, str]:
    """Classify a handle_input exception per spec §3.8.

    Returns (status, deny_reason, detail):
      * deny marker found        -> ("failed", reason, "relay-deny:<reason>")
      * HTTP error, no marker    -> ("infra", None, <bounded str(exc)>)
      * transport error          -> ("infra", None, <bounded str(exc)>)
      * anything else            -> ("failed", None, <bounded str(exc)>)
    """
    reason = _exec_find_deny_reason(exc)
    if reason is not None:
        return "failed", reason, f"relay-deny:{reason}"
    if _exec_chain_has_http_error(exc) or _exec_chain_has_infra_transport(exc):
        return "infra", None, _exec_bounded_detail(str(exc))
    return "failed", None, _exec_bounded_detail(str(exc))


def _exec_read_task(args) -> str:
    """Read the task from --task-file (or stdin for -). Raises on missing
    file; the caller maps that to stderr + exit 1."""
    if args.task_file == "-":
        return sys.stdin.read()
    path = Path(args.task_file)
    if not path.is_file():
        raise FileNotFoundError(f"Task file not found: {args.task_file}")
    return path.read_text()


def _exec_sanitize_room(label: str | None) -> str:
    """Resolve --room to a room id; default _exec."""
    if not label:
        return "_exec"
    return _sanitize_room_label(label)


def _exec_read_system_prompt(path: str) -> str:
    """Read a --system-prompt-file artifact BYTE-FAITHFULLY.

    Returns the file's bytes decoded as UTF-8 EXACTLY: no universal-newline
    translation (a CRLF stays CRLF — read_text() would collapse it to LF), no
    trailing-newline strip, no BOM strip. The artifact is hash-checked for
    provenance, so ANY transformation here would silently break the hash —
    hence raw-bytes decode, not read_text(). Raises FileNotFoundError /
    OSError on a missing or unreadable file, and a ValueError (naming the
    path) on non-UTF-8 content; the caller maps those to stderr + exit 1
    (matching the --task-file path).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"System prompt file not found: {path}")
    data = p.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Name the path (consistent with the missing-file error) rather than
        # leaking a bare "invalid start byte" the operator can't attribute.
        raise ValueError(f"System prompt file is not valid UTF-8: {path}") from None


def _exec_injection_footer(workspace: Path, enabled: bool) -> str:
    """The injection-defense footer exec appends to an artifact system prompt.

    This mirrors prompt.py's assemble_prompt footer resolution EXACTLY (the
    same seam an empty-workspace assembly uses): when `enabled` is false the
    operator disabled the footer, so nothing is appended; otherwise the
    workspace's SECURITY_FOOTER.md wins if present (operator-owned, editable,
    greppable), else the built-in INJECTION_DEFENSE constant is the fallback.
    The constants are imported from prompt.py — NOT copied here — so the
    footer text can never drift from what the live agent receives.
    """
    if not enabled:
        return ""
    from openalph.prompt import INJECTION_DEFENSE, SECURITY_FOOTER_FILENAME

    footer_path = workspace / SECURITY_FOOTER_FILENAME
    if footer_path.exists():
        return footer_path.read_text()
    return INJECTION_DEFENSE


def cmd_exec(args):
    """One-shot headless turn: fresh Agent, single handle_input, one JSON line.

    See the module section above for the load-bearing stdout/stderr and
    classification invariants. Exits 0 done / 1 failed / 2 infra / 3 wedged.
    """
    # stdout discipline: every log line goes to stderr, never stdout.
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    def _fail(msg: str, code: int = 1) -> None:
        print(f"exec: {msg}", file=sys.stderr)
        sys.exit(code)

    from dataclasses import replace
    from openalph.agent import Agent

    # 1. Config (fail loud, exit 1, stderr).
    try:
        if args.config is not None:
            # kdsn.320: explicit path (headless/station configs live in
            # CONFIG_DIR subdirs, outside the name resolver's blast
            # radius). Passed as-given — CWD resolution is the loader's
            # job, not the CLI's.
            config = load_config(Path(args.config))
        else:
            config = load_agent_config(args.agent)
    except ConfigError as e:
        _fail(f"Config error: {e}", 1)

    # 1b. --project validation (kdsn.322 T3, spec §3.5): BEFORE any
    # inference — a bad name or a missing project directory fails loud
    # (exit 1, stderr, empty stdout) and never burns an Agent build or a
    # model call.
    project_name = None
    if args.project is not None:
        from openalph.handoff import project_valid_name
        if not project_valid_name(args.project):
            _fail(f"invalid --project name {args.project!r} — use `foo` or "
                  "`foo/initiative` (bare names, one nesting level, "
                  "no dot-prefix, no control chars, no traversal)", 1)
        _proj_dir = (Path(config.workspace) / "memory" / "projects"
                     / args.project)
        if not _proj_dir.is_dir():
            _fail(f"project directory does not exist: {_proj_dir}", 1)
        project_name = args.project

    # 2. Tool resolution (bypass discover_tools; unknown -> exit 1).
    # None means the flag was omitted and preserves discovery. An explicitly
    # empty string (or a comma/whitespace-only list) selects NO tools.
    if args.tools is not None:
        names = [n.strip() for n in args.tools.split(",") if n.strip()]
        try:
            resolved_tools = _resolve_exec_tools(names)
        except ValueError as e:
            _fail(str(e), 1)
    else:
        resolved_tools = None

    # 3. Pre-construction config overrides (run_subagent replace pattern).
    if args.model is not None:
        config = replace(config, default_model=args.model)
    if args.max_turns is not None:
        config = replace(config, max_iterations=args.max_turns)
    if args.soft_deadline is not None:
        config = replace(config, soft_deadline_seconds=args.soft_deadline)
    # The Spotter is an autonomous monitor that fires its own complete()
    # calls (spotter_model) around turns. A worker dispatch is ONE
    # deterministic handle_input metered against the capability's
    # max_calls=driver_turns — the spotter would consume that budget and add
    # nondeterminism the driver does not account for. Disable it for exec
    # (spec §3: "fewer failure modes"). Matrix/chat agents are unaffected.
    config = replace(config, spotter_enabled=False)

    # 4. Effort -> thinking kwarg.
    thinking = _EXEC_EFFORT_MAP.get(args.effort) if args.effort else None

    # 5. Task text (missing file -> exit 1, stderr, empty stdout).
    try:
        task = _exec_read_task(args)
    except (FileNotFoundError, OSError) as e:
        _fail(str(e), 1)

    # 5b. Optional system-prompt artifact (missing/unreadable -> exit 1,
    # stderr, empty stdout — same fail-loud contract as --task-file).
    # Read BEFORE construction so a bad path never burns an Agent build; the
    # override itself happens right after Agent(config) (the prompt is
    # assembled in __init__, so it can only be replaced post-construction).
    system_prompt_override = None
    if args.system_prompt_file is not None:
        try:
            system_prompt_override = _exec_read_system_prompt(args.system_prompt_file)
        except (FileNotFoundError, OSError, ValueError) as e:
            _fail(str(e), 1)

    # 5c. Optional terminal-tool schema (Stigmergy Decision 18, bead
    # workspace-e2uh.152): a bad path/schema must fail loud BEFORE any
    # model call (same contract as --task-file / --system-prompt-file),
    # so it is read here, pre-construction.
    terminal_tool = None
    if args.submit_schema is not None:
        try:
            terminal_tool = _exec_load_submit_schema(args.submit_schema)
        except (FileNotFoundError, OSError, ValueError) as e:
            _fail(str(e), 1)

    # Room label (default _exec).
    try:
        room_id = _exec_sanitize_room(args.room)
    except ValueError as e:
        _fail(str(e), 1)

    agent = Agent(config)

    # --tools: install the resolved ToolDefs on the agent (fresh agent, so
    # this fully determines the tool set; discovery is bypassed by design).
    if resolved_tools is not None:
        agent.tools = resolved_tools

    # --submit-schema (Stigmergy Decision 18, bead workspace-e2uh.152;
    # overlay-merged in workspace-kdsn.350.4, design memo §6): expose the
    # terminal tool to the model for this run. PER-RUN state — registered
    # on the fresh agent here and never cached, so concurrent or repeated
    # exec runs cannot leak one run's schema into another. Exactly ONE
    # terminal tool on the wire, ALWAYS named declare_done, with the run
    # schema merged in as its input_schema. If the run's tool set already
    # carries the core zero-payload declare_done (workspace toml / --tools),
    # the merged overlay ToolDef REPLACES it in place; otherwise it is
    # appended (Camp-B exec preserved: a schema run always exposes
    # declare_done regardless of workspace). The old append-of-a-separate-
    # named-ToolDef path is retired — two coexisting terminal tools is the
    # fragmented-endings class the canonical grammar kills. The loop's
    # tool-dispatch site (agent.py) recognizes the terminal config: a
    # call to it is captured (no execution — there is no implementation),
    # provenanced via on_tool_call, and ends the turn cleanly.
    #
    # workspace-kdsn.350.20 (bead .11): the exact-one merge is the shared
    # helper _exec_ensure_single_declare_done — the SAME helper the
    # --require-declaration (no-schema) path below uses, so the two
    # strict modes cannot diverge on the single-wire-def invariant.
    if terminal_tool is not None:
        agent._terminal_tool = terminal_tool
        agent._terminal_submit = None
        _exec_ensure_single_declare_done(agent, terminal_tool[1])
    elif getattr(args, "require_declaration", False):
        # --require-declaration WITHOUT --submit-schema (workspace-
        # kdsn.350.20): strict zero-payload declaration contract. The
        # CORE builtin declare_done def is guaranteed exactly once on the
        # fresh agent even when workspace discovery or the explicit
        # --tools list omitted it — the declaration must reach the model
        # for the run to be able to declare at all. NO per-run schema
        # _terminal_tool is set: terminal semantics come from the loop's
        # tool-identity dispatch site (agent.py), the core seat stays
        # schema-free, and a declared zero-payload run produces NO
        # `result` key (result is populated only for terminal_tool runs).
        _exec_ensure_single_declare_done(
            agent, _resolve_exec_tools(["declare_done"])[0])

    # file_ticket per-run filing sink (Stigmergy Decision 18, bead
    # workspace-e2uh.162): a PER-RUN list — created on the fresh agent here
    # and never cached, so concurrent or repeated exec runs cannot leak one
    # run's filings into another. The file_ticket handler appends validated
    # filings to it; the additive result["filed_proposals"] below (present
    # only when non-empty) is how the stations harvest them. No env, no
    # path, no JSONL parsing — per-process by construction.
    filed_sink: list = []
    _file_ticket_enabled = any(
        getattr(t, "name", None) == "file_ticket" for t in (agent.tools or [])
    )

    # Cage-local SessionLog (kdsn.322 T3, spec §3.5 — the P1 fix): exec
    # turns are durable. Reminders, boundary markers, and the turn's
    # user/assistant/tool entries append to the cage JSONL as the turn
    # runs (the _process_cli_line pattern, minus the stdin loop).
    #
    # Append-only, NEVER rehydrated (spec §3.5.5): a pre-existing file is
    # durability substrate, not a resume source — exec is a fresh turn,
    # and the model must never see pre-exec traffic.
    from openalph.callbacks import HeadlessSinks, build_callbacks
    from openalph.handoff import ACTIVE_PROJECT_EVENT
    from openalph.session import SessionLog, persist_assistant_turn
    from openalph.tools import escape_system_reminder_tags

    uid = (getattr(config, "user_id", None)
           or (config.matrix.user_id if config.matrix else "cli"))
    session_log = SessionLog(
        config.workspace, uid,
        handoff_default=config.context.handoff_enabled)
    if not session_log.read(room_id):
        # NEW session: the session_start marker (the _setup_cli_session
        # new-session shape). An EXISTING file gets no marker — from here
        # on this is append-only.
        session_log.append(
            role="system", sender=uid, room=room_id,
            event="session_start", room_name=room_id,
            detail="exec session started",
        )

    # --project happy path: declare the active project BEFORE the turn —
    # the set_active_project JSONL shape, verbatim — so the boundary
    # machinery (which reads the room's entries at application time)
    # frames the durable package from the declared project.
    if project_name is not None:
        session_log.append(
            role="system", sender=uid, room=room_id,
            event=ACTIVE_PROJECT_EVENT, detail=project_name,
        )

    # Full callbacks (kdsn.322 T3, spec §3.5): the "no chat plumbing"
    # invariant (callbacks=None) is RETIRED — reminders, the
    # apply_handoff_boundary seam, and set_active_project all live on
    # exec now. HeadlessSinks keep every notice on stderr (the stdout
    # contract is untouched). The filing channel UNION holds: when
    # file_ticket is in this run's toolset the builder dict ALSO carries
    # the per-run filed_proposals_sink (no builder key is dropped).
    sinks = HeadlessSinks(session_log=session_log, agent_user_id=uid)
    _run_callbacks = build_callbacks(
        agent, room_id, sinks,
        turn_source=None, session_log=session_log, room_name=room_id,
    )
    if _file_ticket_enabled:
        _run_callbacks["filed_proposals_sink"] = filed_sink

    # --system-prompt-file: replace the agent's system prompt with the
    # artifact text, BYTE-FAITHFUL — exactly the file text, nothing
    # prepended. A prior lesson: any unhashed preamble silently breaks
    # prompt-artifact hash provenance, so the artifact must be a verbatim
    # prefix of what the model receives. The only thing appended is the SAME
    # injection-defense footer the empty-workspace assembly would add today
    # (prompt.py's footer resolution, gated on the agent's injection_defense
    # flag); it is never prepended, so the prefix property holds.
    if system_prompt_override is not None:
        footer = _exec_injection_footer(config.workspace,
                                        config.injection_defense)
        agent.system_prompt = system_prompt_override + footer

    # Tool trace capture (names + is_error only, bounded).
    tool_trace, _on_tool_trace = _exec_collect_tool_trace()

    # Turn persistence (kdsn.322 T3): the user task hits the JSONL
    # BEFORE handle_input (crash-atomic turn start — the
    # _process_cli_line append-then-call order, minus the stdin loop),
    # and the same (escaped) message is hydrated into the fresh room's
    # in-memory history so handle_input runs with append_user=False —
    # exactly the gated-room contract: the caller wrote the message to
    # JSONL AND hydrated history, so handle_input must not double-append
    # (a post-boundary re-append would resurrect the pre-boundary task
    # the full strip just dropped).
    session_log.append(
        role="user", sender="operator", room=room_id, content=task,
    )
    agent.history(room_id).append(
        {"role": "user", "content": escape_system_reminder_tags(task)})

    async def _on_tool_call(call_id, name, input_data, result, is_error):
        # 1. The Stigmergy driver contract (unchanged): the bounded trace.
        await _on_tool_trace(call_id, name, input_data, result, is_error)
        # 2. Durability: the tool result persists to the cage SessionLog
        # (the JSONL half of _process_cli_line's _tool_notice — exec
        # keeps no stderr tool notice; the driver owns that channel).
        session_log.append(
            role="tool", sender=uid, room=room_id,
            call_id=call_id, name=name, output=result, is_error=is_error,
        )

    async def _on_tool_intent(tool_calls, content_text):
        persist_assistant_turn(agent, session_log, room_id,
                               content=content_text, tool_calls=tool_calls)

    content = None
    status = "done"
    deny_reason = None
    ceiling_trip = None
    detail = ""

    async def _run():
        content = await agent.handle_input(
            task, room_id,
            on_tool_call=_on_tool_call,
            on_tool_intent=_on_tool_intent,
            thinking=thinking,
            callbacks=_run_callbacks,
            append_user=False,
        )
        # Terminal assistant turn (the _process_cli_line pattern).
        persist_assistant_turn(agent, session_log, room_id, content=content)
        return content

    try:
        content = asyncio.run(_run())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        _fail("interrupted", 130)
    except Exception as exc:
        status, deny_reason, detail = _exec_classify_exception(exc)
        logger.warning("exec handle_input failed: %s", exc)

    # Post-turn introspection.
    usage = _exec_partial_usage(agent, room_id)
    stop_reason = None
    try:
        stop_reason = agent.last_stop_reason(room_id)
    except Exception:
        stop_reason = None

    # Structured cap_exhausted marker -> ceiling trip (failed, not infra:
    # this is Stigmergy's own per-dispatch driver-turn budget speaking, the
    # exact analog of claude-code's error_max_turns). Never scan untrusted
    # history text for the model-facing cap instruction.
    if _exec_iteration_cap_reached(agent, room_id):
        ceiling_trip = "driver_turns"
        status = "failed"

    # Declaration contract gate (workspace-kdsn.350.4 overlay gate,
    # generalized in workspace-kdsn.350.20, design memo §6): whenever
    # strict declaration enforcement is active for this run —
    # --require-declaration OR a --submit-schema overlay (the schema
    # IMPLIES the flag) — a clean "done" ending must be EVIDENCED by an
    # actual terminal declaration, independently of response content or
    # payload truthiness (a valid bare zero-payload declaration with
    # content == "" IS valid declaration evidence).
    #
    # Evidence rules (any failure => status "failed", exit 1, NO `result`,
    # NO `conclusion` — the omission-on-failure contract stands):
    # - Declaration marker: agent.last_turn_declaration(room_id) must be
    #   the literal "declared". A missing method, a raising call, None, or
    #   any other/unknown marker value all mean NOT declared (read
    #   defensively; no vocabulary conversion is applied here — the
    #   conclusion block below keeps its own vocabulary handling).
    # - Schema runs ADDITIONALLY require the captured `_terminal_submit`
    #   dict (the agent loop's coerced, validated payload); a declared
    #   marker without a captured dict still fails the overlay contract.
    # - Failure detail: schema runs keep the EXISTING exact "overlay
    #   payload contract unsatisfied..." text (pre-.350.20 contract);
    #   flag-only runs get an equivalent clear message naming
    #   declare_done.
    #
    # Ordering: this gate fires ONLY while the run still reads "done" —
    # the iteration-cap classification above and the exception-path
    # failed/infra/wedged classifications happen FIRST, so cap, infra,
    # wedged, and other non-done classes are NEVER relabeled into
    # declaration failures. Without the flag and without a schema the
    # gate does not run: legacy behavior (corrective/undeclared landings
    # still exit 0) is untouched.
    _declaration_required = (getattr(args, "require_declaration", False)
                             or terminal_tool is not None)
    if _declaration_required and status == "done":
        _marker_fn = getattr(agent, "last_turn_declaration", None)
        _declared = False
        if callable(_marker_fn):
            try:
                _declared = _marker_fn(room_id) == "declared"
            except Exception:
                _declared = False
        _payload_ok = True
        if terminal_tool is not None:
            try:
                _overlay_submit = agent._terminal_submit
            except AttributeError:
                _overlay_submit = None
            _payload_ok = isinstance(_overlay_submit, dict)
        if not _declared or not _payload_ok:
            status = "failed"
            if terminal_tool is not None:
                detail = ("overlay payload contract unsatisfied: the turn "
                          "ended without a successful declare_done "
                          "declaration")
            else:
                detail = ("declaration contract unsatisfied: the turn "
                          "ended without a successful declare_done "
                          "declaration (--require-declaration)")

    result = {
        "status": status,
        "content": content,
        "usage": usage,
        "stop_reason": stop_reason,
        "ceiling_trip": ceiling_trip,
        "deny_reason": deny_reason,
        "tool_trace": tool_trace,
        "detail": detail,
    }
    # Additive top-level `result` (Stigmergy Decision 18, bead
    # workspace-e2uh.152; overlay-merged in workspace-kdsn.350.4): present
    # ONLY on a successful run with a terminal tool registered AND a
    # terminal declaration captured — then it is the captured (coerced)
    # payload dict (the episode's return value, taken from
    # agent._terminal_submit which the agent loop sets at the tool-dispatch
    # site after the overlay validation passed). No terminal tool, or the
    # run ended without a successful declaration (text-only stop,
    # iteration cap, relay deny — a deny is NOT a terminal call; an invalid
    # payload never lands here), the field is ABSENT. In a --submit-schema
    # run the absence is a FAILURE (the mapping above: failed / exit 1);
    # without the flag it is pre-Decision-18 behavior. Failed/infra/wedged
    # runs never carry result, even if malformed state contains a payload.
    # Existing fields and exit codes otherwise untouched.
    if terminal_tool is not None and status == "done":
        try:
            _submit = agent._terminal_submit
        except AttributeError:
            _submit = None
        if isinstance(_submit, dict):
            result["result"] = _submit
    # Additive top-level `filed_proposals` (Stigmergy Decision 18, bead
    # workspace-e2uh.162): present ONLY when at least one validated filing
    # landed in this run's per-run sink (file_ticket appends there). The
    # harvest side reads it defensively (never-raises). Existing fields
    # and exit codes are untouched.
    if filed_sink:
        result["filed_proposals"] = filed_sink
    # Additive top-level `conclusion` (declare-done ledger seam,
    # workspace-kdsn.179) — OMISSION CONTRACT (adversarial-audit R4):
    # - ABSENT unless the run landed cleanly (status == "done") — a
    #   crashed/failed/error run must NOT be classified as a grammar-class
    #   ending; its marker (if any) is not a turn landing.
    # - ABSENT when the agent has no usable marker (method missing or
    #   non-callable: pre-declare-done agents, unprimed stubs) — omission,
    #   not null, keeps every pre-declare-done result byte-identical.
    # - ABSENT when the marker call raises or returns a non-str
    #   (defensive: the marker is the agent's own report; anything
    #   unparseable is omitted, never fabricated).
    # - On the done path: "declared" | "completed" | "undeclared" |
    #   "cap_exhausted" pass through (closed MARKER_VOCABULARY shared
    #   with the ledger seam). A None marker (legacy/missing landing)
    #   surfaces as defensive "undeclared"; natural tool-less Camp-B
    #   endings carry explicit "completed" from the loop instead.
    #   Non-str and out-of-taxonomy strings are omitted, not relabeled.
    # Existing fields, the `result` key semantics, and exit codes are
    # untouched.
    if status == "done":
        from openalph import turnbook  # closed-vocabulary constant (R9b)
        _marker_fn = getattr(agent, "last_turn_declaration", None)
        if callable(_marker_fn):
            try:
                _conclusion = _marker_fn(room_id)
            except Exception:
                _conclusion = None
            else:
                if _conclusion is None:
                    result["conclusion"] = "undeclared"
                elif isinstance(_conclusion, str) \
                        and _conclusion in turnbook.MARKER_VOCABULARY:
                    result["conclusion"] = _conclusion
                else:
                    # F1 (remediation re-audit HIGH): the contract is
                    # OMISSION — non-str or out-of-vocabulary markers never
                    # fabricate a taxonomy class. 'undeclared' is reserved
                    # for a real anomaly or legacy/missing marker (None);
                    # junk stays silent, never written.
                    logger.warning(
                        "exec: out-of-taxonomy conclusion marker %r from "
                        "%r — omitting the conclusion field",
                        _conclusion, agent,
                    )
    print(json.dumps(result), flush=True)

    if status == "done":
        sys.exit(0)
    if status == "infra":
        sys.exit(2)
    if status == "wedged":
        sys.exit(3)
    sys.exit(1)


# ---------------------------------------------------------------------------
# CLI helpers — kdsn.237 Phase 1 (headless session support)
# ---------------------------------------------------------------------------

def _generate_session_name() -> str:
    """Generate a random 3-word bip39 mnemonic as a session name."""
    import secrets
    from pathlib import Path
    wordlist_path = Path(__file__).parent / "data" / "bip39-english.txt"
    words = [w.strip() for w in wordlist_path.read_text().splitlines() if w.strip()]
    return " ".join(secrets.choice(words) for _ in range(3))


def _sanitize_room_label(label: str) -> str:
    """Sanitize a --room label for use as a session key. Rejects path traversal."""
    if not label:
        raise ValueError("Room label cannot be empty")
    if any(c in label for c in ("/", "\\", "..")):
        raise ValueError(f"Room label contains forbidden characters: {label!r}")
    import re as _re
    if not _re.fullmatch(r'[a-zA-Z0-9_\-.]+', label):
        raise ValueError(f"Room label contains invalid characters: {label!r}")
    return label


def _setup_cli_session(config, agent, room_id, *, explicit_room=False):
    """Create or resume a CLI session. Returns (session_log, room_name, is_new)."""
    from openalph.session import SessionLog
    # Resolve user_id: Phase 1 agents have config.user_id; legacy agents use matrix.user_id
    uid = getattr(config, "user_id", None) or (config.matrix.user_id if config.matrix else "cli")
    # audit-fix (kdsn.322.9): resume renders through build_context, so the
    # handoff full-strip default MUST follow the agent's config — the
    # exec-path constructor already passes it (spec §3.5); the CLI resume
    # path omitted it and rendered FULL pre-boundary history.
    sl = SessionLog(config.workspace, uid,
                    handoff_default=config.context.handoff_enabled)
    entries = sl.read(room_id)

    if entries:
        # Resume: find stored room_name from session_start
        room_name = None
        for e in entries:
            if e.get("role") == "system" and e.get("event") == "session_start":
                room_name = e.get("room_name")
                break
        # Rehydrate history + usage + reminders
        history = agent.history(room_id)
        history.clear()
        # Full strip (kdsn.322 T1): build_context no longer takes
        # thinking-tail kwargs; the handoff render is driven by the room's
        # boundary markers.
        history.extend(sl.build_context(room_id))
        agent.restore_usage(room_id, sl.usage_totals(room_id))
        try:
            agent.rehydrate_reminders(room_id, entries)
        except AttributeError:
            pass
        # Log resume
        sl.append(
            role="system", sender=uid, room=room_id,
            event="session_resume", detail="CLI session resumed",
        )
        return (sl, room_name, False)

    # New session
    room_name = room_id if explicit_room else _generate_session_name()
    sl.append(
        role="system", sender=uid, room=room_id,
        event="session_start", room_name=room_name, detail="CLI session started",
    )
    return (sl, room_name, True)


def _check_workspace_writable(config) -> bool:
    """Check if the workspace is writable by the current user."""
    ws = Path(config.workspace)
    if not ws.exists():
        print(
            f"⚠️ Workspace {ws} is not writable by current user ({getpass.getuser()}).\n"
            f"   Run as the agent user: sudo -u oa-{config.name} openalph chat {config.name}",
            file=sys.stderr,
        )
        return False
    # os.access() is bypassed by root; also check stat bits for any write permission
    st = ws.stat()
    if not os.access(str(ws), os.W_OK) or not (st.st_mode & 0o222):
        print(
            f"⚠️ Workspace {ws} is not writable by current user ({getpass.getuser()}).\n"
            f"   Run as the agent user: sudo -u oa-{config.name} openalph chat {config.name}",
            file=sys.stderr,
        )
        return False
    return True


def _get_truncate_limit(*, args=None) -> int | None:
    """Get the tool-result preview truncation limit.

    Precedence: --truncate arg > OPENALPH_TRUNCATE env > default 200.
    Returns None for 0 (no truncation).
    """
    # CLI arg takes precedence
    if args is not None and getattr(args, 'truncate', None) is not None:
        val = args.truncate
        if val == 0:
            return None
        return val
    # Env var
    env_val = os.environ.get("OPENALPH_TRUNCATE")
    if env_val:
        try:
            val = int(env_val)
            if val == 0:
                return None
            return val
        except ValueError:
            pass  # fall through to default
    # Default
    return 200


async def _process_cli_line(agent, session_log, callbacks, room_id, config, line, *, truncate_limit=200):
    """Process one line: slash command or regular message. Returns (response, should_exit)."""
    from openalph.session import persist_assistant_turn
    stripped = line.strip()
    if not stripped:
        return (None, False)

    if stripped in ("/quit", "/exit"):
        return (None, True)

    if stripped == "/help":
        print("/status    - agent status", file=sys.stderr)
        print("/quit      - exit", file=sys.stderr)
        print("/showprompt - display system prompt", file=sys.stderr)
        print("/model <name> - switch model", file=sys.stderr)
        print("--room <name>  - use at launch for separate sessions", file=sys.stderr)
        print("", file=sys.stderr)
        print("Sessions are persisted to local JSONL.", file=sys.stderr)
        return (None, False)

    if stripped == "/status":
        s = agent.status(room_id)
        parts = [f"{s.get('name', config.name)} ({s.get('model', config.default_model)})"]
        if "turns" in s:
            parts.append(f"{s['turns']} turns")
        if "context_pct" in s:
            parts.append(f"context {s['context_pct']}%")
        if "context_tokens" in s:
            parts.append(f"~{s['context_tokens']:,} tokens")
        if "context_remaining" in s:
            parts.append(f"{s['context_remaining']:,} remaining")
        if "total_tool_calls" in s:
            parts.append(f"{s['total_tool_calls']} tool calls")
        print(" - ".join(parts), file=sys.stderr)
        return (None, False)

    if stripped == "/showprompt":
        print(agent.system_prompt, file=sys.stderr)
        return (None, False)

    if stripped.startswith("/model"):
        parts = stripped.split(None, 1)
        if len(parts) == 1:
            print(f"Current model: {config.default_model}", file=sys.stderr)
        else:
            result = agent.switch_model(parts[1], room_id)
            print(f"Model set: {result}", file=sys.stderr)
            session_log.append(
                role="system", sender=session_log.agent_user_id, room=room_id,
                event="model_override", detail=parts[1],
            )
        return (None, False)

    if stripped.startswith("/effort"):
        print("Effort override not supported in CLI mode.", file=sys.stderr)
        return (None, False)

    # Regular message
    session_log.append(
        role="user", sender="operator", room=room_id, content=line,
    )

    async def _tool_notice(call_id, name, input_data, result, is_error):
        status = "error" if is_error else "ok"
        if truncate_limit is not None:
            preview = str(result)[:truncate_limit].replace('\n', ' ')
        else:
            preview = str(result).replace('\n', ' ')
        print(f"🔧 {name}: ({status}) {preview}", file=sys.stderr, flush=True)
        session_log.append(
            role="tool", sender=session_log.agent_user_id, room=room_id,
            call_id=call_id, name=name, output=result, is_error=is_error,
        )

    async def _tool_intent(tool_calls, content_text):
        from openalph.session import persist_assistant_turn
        persist_assistant_turn(agent, session_log, room_id, content=content_text, tool_calls=tool_calls)

    try:
        response = await agent.handle_input(
            line, room_id,
            on_tool_call=_tool_notice,
            on_tool_intent=_tool_intent,
            callbacks=callbacks,
        )
    except Exception as exc:
        from openalph.agent import ContextOverflowError
        if isinstance(exc, ContextOverflowError):
            print(f"\n! Context overflow - ~{exc.current_tokens:,} / {exc.max_tokens:,} tokens. "
                  f"Restart with --room for a fresh session.", file=sys.stderr)
        elif isinstance(exc, asyncio.CancelledError):
            print("\nCancelled.", file=sys.stderr)
            raise
        else:
            print(f"\nError: {exc}", file=sys.stderr)
        return (None, False)

    persist_assistant_turn(agent, session_log, room_id, content=response)
    return (response, False)


def cmd_chat(args):
    """Interactive CLI session with an agent (Phase 1: persisted sessions)."""
    from openalph.agent import Agent
    from openalph.callbacks import HeadlessSinks, build_callbacks

    # Suppress library noise (httpx, anthropic, etc.) - tool notices handle
    # user-facing feedback. Only show errors unless -v was passed.
    if not args.verbose:
        logging.getLogger().setLevel(logging.ERROR)

    try:
        config = load_agent_config(args.agent)
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        sys.exit(1)

    if not _check_workspace_writable(config):
        sys.exit(1)

    agent = Agent(config)

    explicit_room = bool(args.room)
    room_id = _sanitize_room_label(args.room) if args.room else "_cli"

    session_log, room_name, is_new = _setup_cli_session(
        config, agent, room_id, explicit_room=explicit_room,
    )

    uid = getattr(config, "user_id", None) or (config.matrix.user_id if config.matrix else "cli")
    sinks = HeadlessSinks(session_log=session_log, agent_user_id=uid)
    callbacks = build_callbacks(
        agent, room_id, sinks,
        turn_source=None, session_log=session_log, room_name=room_name,
    )

    # Ready banner
    status = "new" if is_new else "resumed"
    print(f"{config.name} ready (model: {config.default_model})  [{room_name}] ({status}). "
          f"Type /help for commands, Ctrl+D to exit.", file=sys.stderr)

    async def chat_loop():
        import readline  # noqa: F401  -- enables arrow keys, history

        truncate_limit = _get_truncate_limit(args=args)

        while True:
            try:
                prompt = f"\n{config.name}> "
                line = input(prompt)
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.", file=sys.stderr)
                break

            response, should_exit = await _process_cli_line(
                agent, session_log, callbacks, room_id, config, line,
                truncate_limit=truncate_limit,
            )
            if should_exit:
                print("Goodbye.", file=sys.stderr)
                break
            if response is not None:
                print(f"\n{response}")

    asyncio.run(chat_loop())


def main(argv=None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    dispatch = {
        "start": cmd_start,
        "stop": cmd_stop,
        "restart": cmd_restart,
        "status": cmd_status,
        "list": cmd_list,
        "logs": cmd_logs,
        "new-agent": cmd_new_agent,
        "run": cmd_run,
        "monitor": cmd_monitor,
        "chat": cmd_chat,
        "showprompt": cmd_showprompt,
        "exec": cmd_exec,
    }

    handler = dispatch[args.command]
    try:
        handler(args)
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0

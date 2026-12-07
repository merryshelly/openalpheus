"""Natural conversational completion + child terminal isolation.

Executable contract for workspace-kdsn.350.20 and .350.18. These tests are
orchestrator-authored before the implementation. Implementors must not weaken
or rewrite them to make the suite green.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openalph.admin import plan_create_agent
from openalph.agent import ContextOverflowError
from openalph.callbacks import HeadlessSinks, build_callbacks
from openalph.cli import _process_cli_line
from openalph.matrix import MatrixBot
from openalph.provider import ProviderError, ToolCall
from openalph.session import SessionLog
from openalph.tools import ToolDef
from openalph.tools.subagent import run_subagent
from openalph.turnbook import classify_error, conclusion_from_marker, turn_end_notice

from test_cli_exec import make_config, parse_single_json, run_exec
from test_declare_done import (
    ROOM_A,
    _corrective_entries,
    _drive,
    _make_agent,
    _shell_call,
    _stream_responses,
    _text_response,
    _turn_events,
)
from test_declare_done_delivery import _sent_bodies
from test_gapfill_trigger_dedup import (
    ROOM_ID,
    drain,
    gapfill_page,
    make_bot,
    make_event,
    make_room,
    seed_prior_history,
)


def _real_matrix_bot(tmp_path):
    """Real Agent, discovery, callbacks, SessionLog, and Matrix methods.

    Only the provider stream and nio client are mocked. Binding the real send
    methods is important: a high-level ``bot.send = AsyncMock`` would bypass
    the exact production delivery path this suite exists to pin.
    """
    bot, _old_mock_agent = make_bot(tmp_path)
    agent = _make_agent(tmp_path, declare_done=False)
    agent.config.turn_stall_timeout_seconds = 0
    bot.agent = agent
    bot.send = MatrixBot.send.__get__(bot, MatrixBot)
    bot.send_notice = MatrixBot.send_notice.__get__(bot, MatrixBot)
    bot.client.room_messages = AsyncMock(return_value=gapfill_page([]))
    seed_prior_history(bot.session_log)
    return bot, agent


async def _run_live(bot, body="Natural question"):
    await bot._process_message(
        make_room(ROOM_ID), make_event("@operator:matrix.local", body, "$natural-user"), body
    )
    await drain(bot)


def test_toolless_text_completes_in_one_inference_and_marks_completed(tmp_path):
    agent = _make_agent(tmp_path, declare_done=False)
    calls = []
    result = _drive(agent, "natural", [_text_response("Natural answer.")], calls=calls)

    assert result == "Natural answer."
    assert len(calls) == 1
    assert _corrective_entries(agent, "natural") == []
    assert not any(t.name == "declare_done" for t in (calls[0].get("tools") or []))
    assert agent.last_turn_declaration("natural") == "completed"


@pytest.mark.asyncio
async def test_matrix_live_natural_completion_real_wiring(tmp_path):
    bot, agent = _real_matrix_bot(tmp_path)
    calls = []
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("Natural Matrix answer.")
        ], calls=calls)),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        await _run_live(bot)

    assert len(calls) == 1
    assert _corrective_entries(agent, ROOM_ID) == []
    assert agent.last_turn_declaration(ROOM_ID) == "completed"
    assert _turn_events(bot, "turn.finished")[0]["conclusion"] == "completed"
    bodies = _sent_bodies(bot)
    assert bodies.count("Natural Matrix answer.") == 1
    assert not any("Turn ended — undeclared" in body for body in bodies)


@pytest.mark.asyncio
async def test_heartbeat_natural_completion_real_wiring(tmp_path):
    bot, agent = _real_matrix_bot(tmp_path)
    bot._active_rooms.add(ROOM_A)
    calls = []
    report = "All systems nominal. Nothing needs attention."
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response(report)
        ], calls=calls)),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        await bot._run_heartbeat_turn(ROOM_A, "heartbeat content", turn_source="heartbeat")
        await drain(bot)

    assert len(calls) == 1
    assert _corrective_entries(agent, ROOM_A) == []
    assert agent.last_turn_declaration(ROOM_A) == "completed"
    assert _turn_events(bot, "turn.finished")[0]["conclusion"] == "completed"
    bodies = _sent_bodies(bot)
    assert bodies.count(report) == 1
    assert not any("Turn ended — undeclared" in body for body in bodies)


def test_emergency_chat_natural_completion_real_path(tmp_path):
    agent = _make_agent(tmp_path, declare_done=False)
    session_log = SessionLog(tmp_path, "cli")
    sinks = HeadlessSinks(session_log=session_log, agent_user_id="cli")
    callbacks = build_callbacks(
        agent, "emergency", sinks,
        turn_source=None, session_log=session_log, room_name="emergency",
    )
    calls = []
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("Emergency CLI answer.")
        ], calls=calls)),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        response, should_exit = asyncio.run(_process_cli_line(
            agent, session_log, callbacks, "emergency", agent.config,
            "help me through the emergency path",
        ))

    assert (response, should_exit) == ("Emergency CLI answer.", False)
    assert len(calls) == 1
    assert _corrective_entries(agent, "emergency") == []
    assert agent.last_turn_declaration("emergency") == "completed"
    assistant = [e for e in session_log.read("emergency") if e.get("role") == "assistant"]
    assert [e.get("content") for e in assistant] == ["Emergency CLI answer."]


@pytest.mark.asyncio
async def test_natural_empty_response_still_warns(tmp_path):
    bot, agent = _real_matrix_bot(tmp_path)  # uses no terminal marker yet
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("")
        ])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        await _run_live(bot, "produce an empty response")

    assert agent.last_turn_declaration(ROOM_ID) == "completed"
    assert _turn_events(bot, "turn.finished")[0]["conclusion"] == "completed"
    assert any("Empty response" in body for body in _sent_bodies(bot))
    assert not any(body == "" for body in _sent_bodies(bot))


def test_cap_and_provider_error_keep_existing_classes(tmp_path):
    agent = _make_agent(tmp_path, declare_done=False, extra_tools=("shell",), max_iterations=1)
    result = _drive(agent, "cap", [
        _text_response("", tool_calls=[_shell_call()], stop_reason="tool_use"),
        _text_response("forced summary"),
    ])
    assert result == "forced summary"
    assert agent.last_turn_declaration("cap") == "cap_exhausted"
    assert classify_error(ProviderError("boom")) == ("error", "provider")
    assert classify_error(asyncio.CancelledError()) == ("cancelled", None)
    assert classify_error(ContextOverflowError(10, 5)) == ("overflow", None)


def test_turnbook_completed_round_trip_and_notice():
    agent = MagicMock()
    agent.last_turn_declaration = MagicMock(return_value="completed")
    assert conclusion_from_marker(agent, "room") == "completed"
    assert turn_end_notice("completed") == "✅ Turn ended — completed"

    agent.last_turn_declaration.return_value = None
    assert conclusion_from_marker(agent, "room") == "undeclared"

    agent.last_turn_declaration.return_value = "not-a-real-conclusion"
    assert conclusion_from_marker(agent, "room") == "undeclared"
    assert turn_end_notice("not-a-real-conclusion").startswith("❓ ")


def test_exec_toolless_natural_result_is_completed(tmp_path):
    # Real Agent -> real cmd_exec: the production loop, not a supplied marker,
    # determines both the natural response and the machine conclusion.
    agent = _make_agent(tmp_path, declare_done=False)
    task = tmp_path / "task.md"
    task.write_text("task")
    calls = []
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("Natural exec answer.")
        ], calls=calls)),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(task)],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["content"] == "Natural exec answer."
    assert obj["conclusion"] == "completed"
    assert len(calls) == 1
    assert "result" not in obj
    assert "declare_done" not in [t.name for t in agent.tools]


def test_exec_explicit_empty_tools_disables_discovery(tmp_path):
    # Empty, whitespace-only, and comma-only values are all explicit empty
    # inventories. None (flag omitted) is the only discovery-preserving value.
    for index, raw in enumerate(("", " ", " ,")):
        workspace = tmp_path / f"empty-{index}"
        workspace.mkdir()
        agent = _make_agent(
            workspace, declare_done=True, extra_tools=("shell",))
        task = workspace / "task.md"
        task.write_text("task")
        calls = []
        with (
            patch("openalph.agent.stream", side_effect=_stream_responses([
                _text_response("natural tool-less answer"),
                _text_response("legacy bounded answer"),
            ], calls=calls)),
            patch("openalph.agent.complete", new_callable=AsyncMock),
        ):
            stdout, _stderr, code = run_exec(
                ["exec", "--agent", "w", "--task-file", str(task),
                 "--tools", raw],
                config=make_config(workspace), agent=agent,
            )
        obj = parse_single_json(stdout)
        assert code == 0
        assert obj["content"] == "natural tool-less answer"
        assert obj["conclusion"] == "completed"
        assert len(calls) == 1
        assert agent.tools == []


def test_exec_omitted_tools_preserves_discovery(tmp_path):
    agent = _make_agent(tmp_path, declare_done=True, extra_tools=("shell",))
    task = tmp_path / "task.md"
    task.write_text("task")
    calls = []
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("first held answer"),
            _text_response("legacy bounded answer"),
        ], calls=calls)),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(task)],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["content"] == "legacy bounded answer"
    assert obj["conclusion"] == "undeclared"
    assert len(calls) == 2
    assert {t.name for t in agent.tools} == {"shell", "declare_done"}


def test_declare_enabled_run_retains_existing_holdback_and_undeclared(tmp_path):
    agent = _make_agent(tmp_path, declare_done=True)
    calls = []
    result = _drive(agent, "legacy", [
        _text_response("first text"),
        _text_response("bounded second text"),
    ], calls=calls)

    assert result == "bounded second text"
    assert len(calls) == 2
    assert len(_corrective_entries(agent, "legacy")) == 1
    assert agent.last_turn_declaration("legacy") == "undeclared"


def test_new_agent_does_not_scaffold_declare_done():
    operations = plan_create_agent("naturaltest")
    write_paths = [str(op.path) for op in operations if op.kind == "write_file"]
    assert not any(path.endswith("/tools/declare_done.toml") for path in write_paths)


@pytest.mark.asyncio
async def test_subagent_filters_discovered_and_overlay_terminal_tools(tmp_path):
    parent = _make_agent(tmp_path, declare_done=True)
    discovered = [t for t in parent.tools if t.name == "declare_done"]
    assert len(discovered) == 1
    overlay = ToolDef(
        name="declare_done", description="per-run overlay",
        parameters={"type": "object", "properties": {"accepted": {"type": "boolean"}}},
        config={"terminal": True, "strict": True},
    )

    for parent_tools in (discovered, [overlay]):
        with patch("openalph.tools.subagent.complete", new_callable=AsyncMock,
                   return_value=_text_response("child text")) as complete:
            result = await run_subagent("return text", parent.config, tools=parent_tools)
        assert result.is_error is False
        child_tools = complete.await_args.kwargs["tools"]
        assert child_tools is None or not any(t.name == "declare_done" for t in child_tools)
        assert [t.name for t in parent_tools].count("declare_done") == 1


@pytest.mark.asyncio
async def test_subagent_text_result_does_not_satisfy_or_steal_parent_terminal(tmp_path):
    parent = _make_agent(tmp_path, declare_done=True, extra_tools=("subagent",))
    sub_call = ToolCall(id="sub-1", name="subagent", input={"task": "return child text"})
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("", tool_calls=[sub_call], stop_reason="tool_use"),
            _text_response("parent has not declared"),
            _text_response("parent still has not declared"),
        ])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
        patch("openalph.tools.subagent.complete", new_callable=AsyncMock,
              return_value=_text_response("child returned text")) as child_complete,
    ):
        result = await parent.handle_input("run a child", "parent-room")

    assert result == "parent still has not declared"
    assert parent.last_turn_declaration("parent-room") == "undeclared"
    assert any(m.get("role") == "tool" and "child returned text" in str(m.get("content", ""))
               for m in parent.history("parent-room"))
    child_tools = child_complete.await_args.kwargs["tools"]
    assert child_tools is None or not any(t.name == "declare_done" for t in child_tools)
    assert [t.name for t in parent.tools].count("declare_done") == 1

"""Strict opt-in declaration enforcement for ``openalph exec``.

Orchestrator-authored red suite for workspace-kdsn.350.20. Existing schema and
legacy no-flag behavior remain compatibility requirements, not optional extras.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from openalph.tools import BUILTIN_TOOLS, ToolDef

from test_cli_exec import (
    CAP_SENTINEL,
    _make_http_error,
    make_agent_stub,
    make_config,
    parse_single_json,
    run_exec,
)
from test_cli_exec_overlay import write_cairn_schema
from test_declare_done import (
    _declare_call,
    _exec_tool_stub,
    _make_agent,
    _shell_call,
    _stream_responses,
    _text_response,
)


def _task(tmp_path):
    task = tmp_path / "task.md"
    task.write_text("perform the task")
    return task


def _core_declare_done():
    builtin = BUILTIN_TOOLS["declare_done"]
    return ToolDef(
        name="declare_done", description=builtin["description"],
        parameters=builtin["parameters"].copy(), config={},
    )


def _shell():
    return ToolDef(name="shell", description="s", parameters={}, config={})


def test_require_declaration_registers_core_tool_once_without_toml(tmp_path):
    task = _task(tmp_path)

    # Explicit --tools omitted declaration: strict mode must add the core def.
    agent = make_agent_stub(tools=[_shell()])
    agent.last_turn_declaration = MagicMock(return_value="undeclared")
    _stdout, _stderr, code = run_exec(
        ["exec", "--agent", "w", "--task-file", str(task),
         "--tools", "shell", "--require-declaration"],
        config=make_config(tmp_path), agent=agent,
    )
    assert code == 1  # the stub deliberately ends undeclared; registration is the pin
    declared = [t for t in agent.tools if t.name == "declare_done"]
    assert len(declared) == 1
    assert declared[0].parameters == BUILTIN_TOOLS["declare_done"]["parameters"]
    assert not declared[0].config.get("terminal", False)
    assert [t.name for t in agent.tools].count("shell") == 1

    # Already discovered/listed core: replace/dedupe, never append a second.
    existing = make_agent_stub(tools=[_shell(), _core_declare_done(), _core_declare_done()])
    existing.last_turn_declaration = MagicMock(return_value="undeclared")
    run_exec(
        ["exec", "--agent", "w", "--task-file", str(task),
         "--tools", "shell,declare_done", "--require-declaration"],
        config=make_config(tmp_path), agent=existing,
    )
    declared_existing = [t for t in existing.tools if t.name == "declare_done"]
    assert len(declared_existing) == 1
    assert declared_existing[0].parameters == BUILTIN_TOOLS["declare_done"]["parameters"]

    # An explicitly empty list is an empty caller-selected surface, not an
    # omitted --tools flag. Strict mode adds exactly one CORE declaration and
    # does not retain unrelated discovered tools.
    empty = make_agent_stub(tools=[_shell(), _core_declare_done()])
    empty.last_turn_declaration = MagicMock(return_value="undeclared")
    run_exec(
        ["exec", "--agent", "w", "--task-file", str(task),
         "--tools", "", "--require-declaration"],
        config=make_config(tmp_path), agent=empty,
    )
    assert [t.name for t in empty.tools] == ["declare_done"]
    assert empty.tools[0].parameters == BUILTIN_TOOLS["declare_done"]["parameters"]
    assert not empty.tools[0].config.get("terminal", False)


def test_require_declaration_declared_zero_payload_succeeds(tmp_path):
    # Real Agent + real CORE registration/terminal dispatch through cmd_exec.
    # No marker/payload stub may stand in for the actual bare declaration.
    agent = _make_agent(tmp_path, declare_done=False)
    response = _text_response(
        "", tool_calls=[_declare_call({})], stop_reason="tool_use")
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([response])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
             "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["content"] == ""
    assert obj["conclusion"] == "declared"
    assert {"name": "declare_done", "is_error": False, "executed": True} in obj["tool_trace"]
    assert "result" not in obj
    assert [t.name for t in agent.tools].count("declare_done") == 1


def test_require_declaration_undeclared_fails_loudly(tmp_path):
    # Real Agent -> real cmd_exec: two bounded text endings book undeclared
    # through the production loop, never through a marker stub.
    agent = _make_agent(tmp_path, declare_done=False)
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("first held text"),
            _text_response("bounded final text without declaration"),
        ])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
             "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 1
    assert obj["status"] == "failed"
    assert obj["content"] == "bounded final text without declaration"
    assert agent.last_turn_declaration("_exec") == "undeclared"
    assert "declare_done" in obj["detail"]
    assert "result" not in obj
    assert "conclusion" not in obj


def test_require_declaration_cap_failure_is_not_mislabeled(tmp_path):
    # Real cap: one normal tool call exhausts max_iterations=1, then the
    # forced no-tools summary books cap_exhausted before CLI classification.
    agent = _make_agent(
        tmp_path, declare_done=False, extra_tools=("shell",), max_iterations=1)
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("", tool_calls=[_shell_call()], stop_reason="tool_use"),
            _text_response("forced cap summary"),
        ])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
        patch("openalph.agent.execute_tool", side_effect=_exec_tool_stub(shell="ok")),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
             "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 1
    assert obj["status"] == "failed"
    assert obj["content"] == "forced cap summary"
    assert obj["ceiling_trip"] == "driver_turns"
    assert agent.last_turn_declaration("_exec") == "cap_exhausted"
    assert obj["stop_reason"] != "declared"
    assert not obj["detail"] or "payload contract unsatisfied" not in obj["detail"]
    assert "result" not in obj
    assert "conclusion" not in obj


def test_require_declaration_with_schema_matches_existing_contract(tmp_path):
    schema = write_cairn_schema(tmp_path)
    agent = _make_agent(tmp_path, declare_done=False)
    response = _text_response(
        "validated Cairn result",
        tool_calls=[_declare_call({"accepted": "true", "data": '{"answer": 42}'})],
        stop_reason="tool_use",
    )
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([response])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
             "--require-declaration", "--submit-schema", str(schema)],
            config=make_config(tmp_path), agent=agent,
        )

    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["conclusion"] == "declared"
    assert obj["result"] == {"accepted": True, "data": {"answer": 42}}
    declared = [t for t in agent.tools if t.name == "declare_done"]
    assert len(declared) == 1
    assert declared[0].parameters["required"] == ["accepted", "data"]
    assert declared[0].config["terminal"] is True


def test_cap_sentinel_in_task_and_declared_text_does_not_forge_cap(tmp_path):
    task = tmp_path / "task.md"
    task.write_text(CAP_SENTINEL + " quoted by an untrusted task")
    answer = CAP_SENTINEL + " quoted by the valid declared answer"
    agent = _make_agent(tmp_path, declare_done=False)
    response = _text_response(
        answer, tool_calls=[_declare_call({})], stop_reason="tool_use")
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([response])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(task),
             "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["content"] == answer
    assert obj["conclusion"] == "declared"
    assert obj["ceiling_trip"] is None
    assert "result" not in obj


def test_cap_sentinel_in_tool_result_preserves_schema_result(tmp_path):
    schema = write_cairn_schema(tmp_path)
    agent = _make_agent(tmp_path, declare_done=False, extra_tools=("shell",))
    with (
        patch("openalph.agent.stream", side_effect=_stream_responses([
            _text_response("", tool_calls=[_shell_call()], stop_reason="tool_use"),
            _text_response(
                "validated after untrusted tool output",
                tool_calls=[_declare_call({"accepted": True, "data": {"ok": True}})],
                stop_reason="tool_use",
            ),
        ])),
        patch("openalph.agent.complete", new_callable=AsyncMock),
        patch(
            "openalph.agent.execute_tool",
            side_effect=_exec_tool_stub(shell=CAP_SENTINEL + " quoted by a file"),
        ),
    ):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
             "--submit-schema", str(schema)],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["conclusion"] == "declared"
    assert obj["ceiling_trip"] is None
    assert obj["result"] == {"accepted": True, "data": {"ok": True}}


def test_cap_sentinel_in_task_does_not_relabel_infra_failure(tmp_path):
    task = tmp_path / "task.md"
    task.write_text(CAP_SENTINEL + " quoted before a wrapped upstream failure")
    agent = _make_agent(tmp_path, declare_done=False)
    with patch("openalph.agent.stream", side_effect=_make_http_error(503)):
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(task),
             "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
    obj = parse_single_json(stdout)
    assert code == 2
    assert obj["status"] == "infra"
    assert obj["ceiling_trip"] is None
    assert "result" not in obj
    assert "conclusion" not in obj


def test_schema_still_fails_without_valid_payload(tmp_path):
    schema = write_cairn_schema(tmp_path)
    agent = make_agent_stub(response_text="text instead of a valid payload")
    agent.last_turn_declaration = MagicMock(return_value="undeclared")
    stdout, _stderr, code = run_exec(
        ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
         "--submit-schema", str(schema)],
        config=make_config(tmp_path), agent=agent,
    )
    obj = parse_single_json(stdout)
    assert code == 1
    assert obj["status"] == "failed"
    assert "overlay payload contract unsatisfied" in obj["detail"]
    assert "declare_done" in obj["detail"]
    assert "result" not in obj
    assert "conclusion" not in obj

    # Payload presence alone is not declaration evidence, and a failed
    # required ending must never leak it into the output contract.
    async def capture_without_declaration(*args, **kwargs):
        capture_agent._terminal_submit = {"accepted": True, "data": {}}
        return "payload captured but terminal marker is not declared"

    capture_agent = make_agent_stub(handle_input=capture_without_declaration)
    capture_agent.last_turn_declaration = MagicMock(return_value="undeclared")
    stdout, _stderr, code = run_exec(
        ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
         "--submit-schema", str(schema)],
        config=make_config(tmp_path), agent=capture_agent,
    )
    obj = parse_single_json(stdout)
    assert code == 1
    assert obj["status"] == "failed"
    assert "overlay payload contract unsatisfied" in obj["detail"]
    assert "result" not in obj
    assert "conclusion" not in obj


def test_without_require_flag_existing_tools_behavior_is_compatible(tmp_path):
    agent = make_agent_stub(tools=[_core_declare_done()], response_text="legacy bounded text")
    agent.last_turn_declaration = MagicMock(return_value="undeclared")
    stdout, _stderr, code = run_exec(
        ["exec", "--agent", "w", "--task-file", str(_task(tmp_path)),
         "--tools", "declare_done"],
        config=make_config(tmp_path), agent=agent,
    )
    obj = parse_single_json(stdout)
    assert code == 0
    assert obj["status"] == "done"
    assert obj["conclusion"] == "undeclared"
    assert "result" not in obj


def test_exec_result_single_json_line_and_omission_contract(tmp_path):
    task = _task(tmp_path)

    scenarios = []
    declared = make_agent_stub(response_text="")
    declared.last_turn_declaration = MagicMock(return_value="declared")
    scenarios.append((declared, 0, "done", "declared"))

    undeclared = make_agent_stub(response_text="no declaration")
    undeclared.last_turn_declaration = MagicMock(return_value="undeclared")
    scenarios.append((undeclared, 1, "failed", None))

    # Use the existing production-shaped wrapped HTTP failure. A bare
    # ProviderError is not, by itself, an existing infra-class input.
    infra = make_agent_stub(handle_input=AsyncMock(side_effect=_make_http_error(503)))
    infra.last_turn_declaration = MagicMock(return_value="undeclared")
    scenarios.append((infra, 2, "infra", None))

    for agent, expected_code, expected_status, expected_conclusion in scenarios:
        stdout, _stderr, code = run_exec(
            ["exec", "--agent", "w", "--task-file", str(task), "--require-declaration"],
            config=make_config(tmp_path), agent=agent,
        )
        assert code == expected_code
        assert "\n" not in stdout.strip(), stdout
        obj = parse_single_json(stdout)
        assert obj["status"] == expected_status
        assert "result" not in obj
        if expected_conclusion is None:
            assert "conclusion" not in obj
        else:
            assert obj["conclusion"] == expected_conclusion

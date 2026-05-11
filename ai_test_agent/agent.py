import json
import os
from typing import Any, Callable

import anthropic

from .models import TestCase, TestResult, TestStatus, TestSuite

_SYSTEM_PROMPT = """\
You are a test execution and evaluation agent.

You will receive a test suite with several test cases. For each test case:
1. Call `execute_test` with the test case name to run it and see actual vs expected output.
2. Compare actual and expected output carefully.
3. Call `record_result` with your verdict (passed / failed / error) and a brief reason.

Work through ALL test cases, then stop."""

_TOOLS: list[dict] = [
    {
        "name": "execute_test",
        "description": "Execute a test case by name and return its actual and expected output.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact test case name"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "record_result",
        "description": "Record the evaluation verdict for a test case.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact test case name"},
                "status": {
                    "type": "string",
                    "enum": ["passed", "failed", "error"],
                    "description": "Evaluation outcome",
                },
                "reasoning": {
                    "type": "string",
                    "description": "One sentence explaining the verdict",
                },
            },
            "required": ["name", "status", "reasoning"],
        },
    },
]


class TestAgent:
    def __init__(self, model: str = "claude-opus-4-7", api_key: str | None = None):
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def run_suite(self, suite: TestSuite, runner: Callable[[TestCase], Any]) -> TestSuite:
        """Run all test cases in a suite using an agentic tool-use loop.

        Args:
            suite: The test suite to run.
            runner: Callable(test_case) -> actual_output — executes a single test case.
        """
        # Index test cases for O(1) lookup inside tool handlers
        tc_map = {tc.name: tc for tc in suite.test_cases}
        results_map: dict[str, TestResult] = {}

        def _handle_execute_test(name: str) -> str:
            tc = tc_map.get(name)
            if tc is None:
                return json.dumps({"error": f"Unknown test case: {name!r}"})
            try:
                actual = runner(tc)
                return json.dumps(
                    {
                        "actual_output": actual,
                        "expected_output": tc.expected_output,
                        "description": tc.description,
                    },
                    default=str,
                )
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        def _handle_record_result(name: str, status: str, reasoning: str) -> str:
            tc = tc_map.get(name)
            if tc is None:
                return f"error: unknown test case {name!r}"
            try:
                results_map[name] = TestResult(
                    test_case=tc,
                    status=TestStatus(status),
                    reasoning=reasoning,
                )
                return "ok"
            except ValueError as exc:
                return f"error: {exc}"

        # System prompt with prompt caching — stable across many suite runs
        system = [
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        case_lines = "\n".join(
            f"- {tc.name}: {tc.description}"
            for tc in suite.test_cases
        )
        messages: list[dict] = [
            {
                "role": "user",
                "content": (
                    f"Suite: {suite.name!r}  ({len(suite.test_cases)} test cases)\n\n"
                    f"{case_lines}"
                ),
            }
        ]

        # Agentic loop
        while True:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=system,
                tools=_TOOLS,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                break

            tool_blocks = [b for b in response.content if b.type == "tool_use"]
            if not tool_blocks:
                break

            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in tool_blocks:
                inp = block.input
                if block.name == "execute_test":
                    content = _handle_execute_test(inp["name"])
                elif block.name == "record_result":
                    content = _handle_record_result(
                        inp["name"], inp["status"], inp["reasoning"]
                    )
                else:
                    content = f"error: unknown tool {block.name!r}"

                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": content}
                )

            messages.append({"role": "user", "content": tool_results})

        # Assemble ordered results; fall back for any case the agent skipped
        suite.results.clear()
        for tc in suite.test_cases:
            suite.results.append(
                results_map.get(
                    tc.name,
                    TestResult(
                        test_case=tc,
                        status=TestStatus.ERROR,
                        error="Agent did not evaluate this test case",
                    ),
                )
            )

        return suite

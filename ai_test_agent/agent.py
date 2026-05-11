import json
import os
from typing import Any

import anthropic

from .models import TestCase, TestResult, TestStatus, TestSuite

_SYSTEM_PROMPT = """You are a test evaluation agent. Given a test case with a description,
input, and expected output, you evaluate whether the actual output is correct.

Respond ONLY with a JSON object in this exact format:
{
  "status": "passed" | "failed" | "error",
  "reasoning": "<brief explanation>"
}"""


class TestAgent:
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def evaluate(self, test_case: TestCase, actual_output: Any) -> TestResult:
        """Evaluate a single test case using Claude."""
        user_message = (
            f"Test: {test_case.name}\n"
            f"Description: {test_case.description}\n"
            f"Input: {json.dumps(test_case.input, default=str)}\n"
            f"Expected: {json.dumps(test_case.expected_output, default=str)}\n"
            f"Actual: {json.dumps(actual_output, default=str)}"
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=256,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            raw = response.content[0].text.strip()
            data = json.loads(raw)
            return TestResult(
                test_case=test_case,
                status=TestStatus(data["status"]),
                actual_output=actual_output,
                reasoning=data.get("reasoning", ""),
            )
        except Exception as exc:
            return TestResult(
                test_case=test_case,
                status=TestStatus.ERROR,
                actual_output=actual_output,
                error=str(exc),
            )

    def run_suite(self, suite: TestSuite, runner: Any) -> TestSuite:
        """Run all test cases in a suite.

        Args:
            suite: The test suite to run.
            runner: Callable(test_case) -> actual_output.
        """
        suite.results.clear()
        for tc in suite.test_cases:
            try:
                actual = runner(tc)
            except Exception as exc:
                suite.results.append(
                    TestResult(test_case=tc, status=TestStatus.ERROR, error=str(exc))
                )
                continue
            suite.results.append(self.evaluate(tc, actual))
        return suite

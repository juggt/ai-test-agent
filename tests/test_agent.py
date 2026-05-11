"""Example tests — run with: pytest tests/"""
import pytest

from ai_test_agent import TestAgent, TestCase, TestSuite


@pytest.fixture
def agent():
    return TestAgent()


def add(a: int, b: int) -> int:
    return a + b


def test_run_suite_all_pass(agent: TestAgent):
    suite = TestSuite(
        name="Math",
        test_cases=[
            TestCase("add_2_3", "2 + 3 should equal 5", input={"a": 2, "b": 3}, expected_output=5),
            TestCase("add_0_0", "0 + 0 should equal 0", input={"a": 0, "b": 0}, expected_output=0),
        ],
    )

    def runner(tc: TestCase) -> int:
        return add(tc.input["a"], tc.input["b"])

    agent.run_suite(suite, runner)
    assert len(suite.results) == 2
    assert all(r.passed for r in suite.results)


def test_run_suite_with_failure(agent: TestAgent):
    suite = TestSuite(
        name="BrokenMath",
        test_cases=[
            TestCase("wrong_add", "1 + 1 should equal 2", input={"a": 1, "b": 1}, expected_output=2),
        ],
    )

    def broken_runner(tc: TestCase) -> int:
        return 99  # always wrong

    agent.run_suite(suite, broken_runner)
    assert len(suite.results) == 1
    assert not suite.results[0].passed


def test_run_suite_runner_exception(agent: TestAgent):
    suite = TestSuite(
        name="Crash",
        test_cases=[
            TestCase("div_zero", "Division by zero should error", input={}, expected_output=None),
        ],
    )

    def crashing_runner(tc: TestCase) -> int:
        raise ZeroDivisionError("boom")

    agent.run_suite(suite, crashing_runner)
    assert len(suite.results) == 1
    # Agent sees an error payload and should mark it as error or failed
    from ai_test_agent.models import TestStatus
    assert suite.results[0].status in (TestStatus.ERROR, TestStatus.FAILED)

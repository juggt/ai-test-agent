"""Example tests — run with: pytest tests/"""
import pytest

from ai_test_agent import TestAgent, TestCase, TestSuite


@pytest.fixture
def agent():
    return TestAgent()


def add(a: int, b: int) -> int:
    return a + b


def test_evaluate_pass(agent: TestAgent):
    tc = TestCase(
        name="addition_correct",
        description="Check that 2 + 3 equals 5",
        input={"a": 2, "b": 3},
        expected_output=5,
    )
    result = agent.evaluate(tc, actual_output=5)
    assert result.passed


def test_evaluate_fail(agent: TestAgent):
    tc = TestCase(
        name="addition_wrong",
        description="Check that 2 + 3 equals 5",
        input={"a": 2, "b": 3},
        expected_output=5,
    )
    result = agent.evaluate(tc, actual_output=99)
    assert not result.passed


def test_run_suite(agent: TestAgent):
    suite = TestSuite(
        name="Math",
        test_cases=[
            TestCase("add_2_3", "2 + 3 = 5", input={"a": 2, "b": 3}, expected_output=5),
            TestCase("add_0_0", "0 + 0 = 0", input={"a": 0, "b": 0}, expected_output=0),
        ],
    )

    def runner(tc: TestCase) -> int:
        return add(tc.input["a"], tc.input["b"])

    agent.run_suite(suite, runner)
    assert len(suite.results) == 2
    assert all(r.passed for r in suite.results)

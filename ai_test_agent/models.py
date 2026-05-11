from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TestStatus(str, Enum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"


@dataclass
class TestCase:
    name: str
    description: str
    input: Any = None
    expected_output: Any = None
    tags: list[str] = field(default_factory=list)


@dataclass
class TestResult:
    test_case: TestCase
    status: TestStatus
    actual_output: Any = None
    reasoning: str = ""
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.status == TestStatus.PASSED


@dataclass
class TestSuite:
    name: str
    test_cases: list[TestCase] = field(default_factory=list)
    results: list[TestResult] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {s.value: 0 for s in TestStatus}
        for r in self.results:
            counts[r.status.value] += 1
        return counts

from rich.console import Console
from rich.table import Table

from .models import TestStatus, TestSuite

_STATUS_STYLE = {
    TestStatus.PASSED: "green",
    TestStatus.FAILED: "red",
    TestStatus.ERROR: "yellow",
    TestStatus.PENDING: "dim",
}


def print_report(suite: TestSuite) -> None:
    console = Console()
    table = Table(title=f"Test Suite: {suite.name}", show_lines=True)
    table.add_column("Test", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Reasoning")

    for result in suite.results:
        style = _STATUS_STYLE[result.status]
        table.add_row(
            result.test_case.name,
            f"[{style}]{result.status.value.upper()}[/{style}]",
            result.reasoning or result.error,
        )

    console.print(table)

    summary = suite.summary
    total = sum(summary.values())
    passed = summary.get("passed", 0)
    console.print(f"\n[bold]{passed}/{total} tests passed[/bold]")

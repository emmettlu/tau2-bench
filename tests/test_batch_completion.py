from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tau2.cli import _fail_on_infrastructure_errors
from tau2.data_model.simulation import TerminationReason
from tau2.runner.batch import _display_completion, count_infrastructure_errors


def _results(*termination_reasons: TerminationReason) -> SimpleNamespace:
    return SimpleNamespace(
        simulations=[
            SimpleNamespace(termination_reason=termination_reason)
            for termination_reason in termination_reasons
        ]
    )


def test_successful_completion_has_no_infrastructure_errors() -> None:
    results = _results(TerminationReason.USER_STOP, TerminationReason.AGENT_STOP)

    assert count_infrastructure_errors(results) == 0
    with patch("tau2.runner.batch.ConsoleDisplay.console.print") as display:
        _display_completion(results)

    assert "Successfully completed" in display.call_args.args[0]


def test_infrastructure_errors_are_reported_as_failures() -> None:
    results = _results(
        TerminationReason.USER_STOP,
        TerminationReason.INFRASTRUCTURE_ERROR,
    )

    assert count_infrastructure_errors(results) == 1
    with patch("tau2.runner.batch.ConsoleDisplay.console.print") as display:
        _display_completion(results)

    message = display.call_args.args[0]
    assert "1 infrastructure error" in message
    assert "Successfully completed" not in message

    with pytest.raises(SystemExit) as exc_info:
        _fail_on_infrastructure_errors(results)
    assert exc_info.value.code == 1

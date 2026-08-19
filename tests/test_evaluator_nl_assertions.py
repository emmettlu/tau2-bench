"""Unit tests for configurable natural-language assertion evaluation."""

from unittest.mock import patch

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.evaluator.evaluator_nl_assertions import (
    FullDuplexNLAssertionsEvaluator,
    NLAssertionsEvaluator,
)


@patch("tau2.evaluator.evaluator_nl_assertions.generate")
def test_nl_assertions_use_selected_model_and_parse_fenced_json(generate) -> None:
    generate.return_value = AssistantMessage.text(
        """```json
{"results":[{"expectedOutcome":"Agent confirms","reasoning":"Confirmed","metExpectation":true}]}
```"""
    )

    checks = NLAssertionsEvaluator.evaluate_nl_assertions(
        [UserMessage.text("Please confirm")],
        ["Agent confirms"],
        llm="agentos",
    )

    assert generate.call_args.kwargs["model"] == "agentos"
    assert len(checks) == 1
    assert checks[0].met is True


@patch.object(NLAssertionsEvaluator, "evaluate_nl_assertions")
def test_full_duplex_evaluator_forwards_selected_model(evaluate) -> None:
    evaluate.return_value = []
    trajectory = [UserMessage.text("Hello")]

    FullDuplexNLAssertionsEvaluator.evaluate_nl_assertions(
        trajectory,
        ["Agent greets the user"],
        llm="agentos",
    )

    evaluate.assert_called_once_with(
        trajectory,
        ["Agent greets the user"],
        llm="agentos",
    )

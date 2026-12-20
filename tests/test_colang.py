import pytest

from mini_guardrails.colang import (
    Assign,
    BotIntent,
    ColangSyntaxError,
    Do,
    Execute,
    If,
    Stop,
    UserIntent,
    parse,
)
from mini_guardrails.expressions import ExpressionError, evaluate, evaluate_call_args, interpolate


def test_parses_messages_and_flows():
    doc = parse(
        """
# comment
define user express greeting
  "hello"
  'hi'

define bot express greeting
  "Hello $name!"

define flow greeting
  user express greeting
  bot express greeting
"""
    )
    assert doc.user_messages == {"express greeting": ["hello", "hi"]}
    assert doc.bot_messages == {"express greeting": ["Hello $name!"]}
    flow = doc.flows["greeting"]
    assert flow.body == (UserIntent("express greeting"), BotIntent("express greeting"))
    assert flow.trigger_intent == "express greeting"


def test_parses_statements_and_nested_if():
    doc = parse(
        """
define subflow check
  $allowed = execute self_check_input
  execute log(level="info", n=2)
  $x = $score * 2
  if not $allowed
    bot refuse
    stop
  else if $x > 1
    do other
  else
    bot ok
"""
    )
    flow = doc.flows["check"]
    assert flow.is_subflow and flow.trigger_intent is None
    assert flow.body[0] == Execute("self_check_input", "", "allowed")
    assert flow.body[1] == Execute("log", 'level="info", n=2', None)
    assert flow.body[2] == Assign("x", "$score * 2")
    assert flow.body[3] == If(
        (
            ("not $allowed", (BotIntent("refuse"), Stop())),
            ("$x > 1", (Do("other"),)),
            (None, (BotIntent("ok"),)),
        )
    )


@pytest.mark.parametrize(
    "source, message",
    [
        ("define flow f\n  bot a\n    bot b\n", "unexpected indentation"),
        ("define flow f\n  else\n    bot a\n", "without a matching 'if'"),
        ("define flow f\n  if $x\n  bot a\n", "needs an indented block"),
        ("define user greet\n  hello\n", "quoted string"),
        ("define flow f\n  jump somewhere\n", "unknown statement"),
        ("something else\n", "expected 'define"),
        ("define flow f\n  bot a\ndefine flow f\n  bot b\n", "defined twice"),
        ("define flow f\n\tbot a\n", "tabs"),
    ],
)
def test_syntax_errors(source, message):
    with pytest.raises(ColangSyntaxError, match=message):
        parse(source)


def test_syntax_error_reports_line():
    with pytest.raises(ColangSyntaxError) as exc:
        parse("define flow f\n  bot a\n  oops\n", "rails.co")
    assert exc.value.line_no == 3
    assert "rails.co:3" in str(exc.value)


def test_evaluate_expressions():
    env = {"allowed": False, "score": 0.7, "name": "Ann", "items": [1, 2]}
    assert evaluate("not $allowed", env) is True
    assert evaluate("$score > 0.5 and $name == 'Ann'", env) is True
    assert evaluate("$missing", env) is None
    assert evaluate("len($items) == 2", env) is True
    assert evaluate("true or false", env) is True
    assert evaluate("'$name'", env) == "$name"  # sigils inside strings stay


@pytest.mark.parametrize("expr", ["__import__('os')", "$x.__class__", "open('f')", "lambda: 1", "[i for i in $x]"])
def test_evaluate_rejects_unsafe_expressions(expr):
    with pytest.raises(ExpressionError):
        evaluate(expr, {"x": 1})


def test_call_args_and_interpolation():
    args, kwargs = evaluate_call_args("$a, text=$b, n=3", {"a": 1, "b": "hi"})
    assert args == [1] and kwargs == {"text": "hi", "n": 3}
    assert interpolate("Hi $name, $unknown", {"name": "Bo"}) == "Hi Bo, $unknown"


def test_inline_comments_are_stripped_outside_quotes():
    doc = parse(
        """
define bot report  # trailing comment
  "Order #1 is $status"  # the '#' inside quotes stays

define flow f  # comment
  user ask   # comment
  bot report # comment
"""
    )
    assert doc.bot_messages == {"report": ["Order #1 is $status"]}
    assert doc.flows["f"].body == (UserIntent("ask"), BotIntent("report"))


@pytest.mark.parametrize("expr", ["$n > 3", "1/0", "[1][5]", "len(1)", "$x in 3"])
def test_runtime_errors_become_expression_errors(expr):
    with pytest.raises(ExpressionError):
        evaluate(expr, {"n": None, "x": 1})


@pytest.mark.parametrize("expr", ["'a' * 1000000", "$s * $n", "[0] * 200000", "$s + $s"])
def test_oversized_results_are_rejected(expr):
    with pytest.raises(ExpressionError, match="too large"):
        evaluate(expr, {"s": "x" * 60000, "n": 10})


def test_call_arg_errors_become_expression_errors():
    with pytest.raises(ExpressionError):
        evaluate_call_args("x=1/0", {})

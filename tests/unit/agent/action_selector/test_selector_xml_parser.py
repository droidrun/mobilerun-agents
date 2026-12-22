import pytest

from mobilerun_agents.agent.action_selector.llm.parsing import parse_tool_calls_detailed
from mobilerun_agents.models.selection.tool_calls import ToolCallParseStatus

CLICK = '<invoke name="click"><parameter name="index">12</parameter></invoke>'
COMPLETE = '<invoke name="complete"><parameter name="success">true</parameter></invoke>'
DSML = '<｜DSML｜tool_calls><｜DSML｜invoke name="click"/></｜DSML｜tool_calls>'


def block(*calls):
    return "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"


def test_plain_text_is_not_a_parse_error():
    result = parse_tool_calls_detailed("I need to inspect the screen.")
    assert result.status == ToolCallParseStatus.NO_MARKUP
    assert (result.thought, result.calls) == ("I need to inspect the screen.", [])


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(block(), id="empty"),
        pytest.param(block('{"name":"click"}'), id="json"),
        pytest.param(block("\ud800"), id="invalid-unicode"),
        pytest.param(f"<function_calls >{CLICK}</function_calls>", id="noncanonical"),
        pytest.param(f"<function_calls>{CLICK}", id="unclosed"),
        pytest.param(block('<invoke name="click">'), id="unclosed-invoke"),
        pytest.param("<function_calls>...", id="prose-open-tag"),
        pytest.param("</function_calls>", id="stray-close-tag"),
        pytest.param("＜／function_calls＞", id="wide-close-tag"),
        pytest.param(
            '＜function_calls＞＜invoke name="click"/＞＜/function_calls＞', id="wide-wrapper"
        ),
        pytest.param(CLICK, id="standalone-invoke"),
        pytest.param('<tool_calls>{"name":"click"}</tool_calls>', id="tool-calls-wrapper"),
        pytest.param('<tool_call>{"name":"click"}</tool_call>', id="tool-call-wrapper"),
        pytest.param('<function_call name="click">1</function_call>', id="function-call-wrapper"),
        pytest.param(DSML, id="dsml-only"),
        pytest.param(
            block('<invoke name="click"><｜DSML｜ name="index">189</｜DSML｜></invoke>'),
            id="dsml-parameter",
        ),
        pytest.param(
            block(
                '<invoke name="system_button"><｜｜DSML｜｜rameter name="button">back</｜｜DSML｜｜rameter></｜｜DSML｜｜invoke>'
            ),
            id="dsml-hybrid-close",
        ),
        pytest.param(
            block(
                '<invoke name="complete"><parameter name="success">true</｜｜DSML｜｜><parameter name = "message">Done</parameter></invoke>'
            ),
            id="dsml-crosses-parameter",
        ),
    ],
)
def test_malformed_first_block_is_not_replaced_by_later_completion(first):
    result = parse_tool_calls_detailed(f"Read the screen.\n{first}\n{block(COMPLETE)}")
    assert result.status == ToolCallParseStatus.MALFORMED
    assert result.calls == []
    assert result.thought == "Read the screen."


@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param('＜invoke name="click"＞＜/invoke＞', id="wide-invoke"),
        pytest.param('<invoke_tool name="click"/>', id="unknown-tag"),
        pytest.param(
            '<invoke><parameter name="index">1</parameter></invoke>', id="nameless-invoke"
        ),
        pytest.param(
            '<invoke name="click"><argument name="index">1</argument></invoke>', id="unknown-child"
        ),
        pytest.param(
            '<invoke name="click"><parameter>1</parameter></invoke>', id="nameless-argument"
        ),
        pytest.param(
            '<invoke name="click"><parameter name="index">1</parameter>x</invoke>', id="stray-text"
        ),
        pytest.param("<!-- click(index=1) -->", id="comment"),
        pytest.param("<?call click(index=1)?>", id="processing-instruction"),
        pytest.param("<![CDATA[click(index=1)]]>", id="cdata"),
        pytest.param(
            '<invoke name="type"><parameter name="text" kind="x"><argument>bad</argument></parameter></invoke>',
            id="unrecognized-attribute",
        ),
        pytest.param(
            '<invoke name="type"><parameter name="text">literal <｜DSML｜payload></parameter></invoke>'
            '<｜DSML｜ name="click"><parameter name="index">12</parameter></｜DSML｜>',
            id="literal-dsml-does-not-hide-structural-dsml",
        ),
    ],
)
def test_one_broken_invocation_invalidates_the_entire_batch(invalid):
    result = parse_tool_calls_detailed(block(invalid, COMPLETE))
    assert result.status == ToolCallParseStatus.MALFORMED
    assert result.calls == []


@pytest.mark.parametrize(
    "quote, value",
    [
        ('"', '<span title="DSML">literal payload</span>'),
        ('"', "before <｜DSML｜tool_calls>literal</｜DSML｜tool_calls> after"),
        ('"', 'literal <invoke name="example"> token'),
        ('"', "use ＜invoke＞ or <tool_call> here"),
        ('"', "a <!-- b --> <?x?>"),
        ("'", "a <b>x</b>"),
    ],
)
def test_markup_inside_parameter_values_is_literal(quote, value):
    result = parse_tool_calls_detailed(
        block(
            f'<invoke name="type_text"><parameter name={quote}text{quote}>{value}</parameter></invoke>'
        )
    )
    assert result.status == ToolCallParseStatus.VALID
    assert [(call.action.name, call.action.arguments) for call in result.calls] == [
        ("type_text", {"text": value})
    ]


def test_only_first_block_is_used_without_dropping_intentional_duplicates():
    text = '<invoke name="type_text"><parameter name="text">Android version</parameter></invoke>'
    raw = f"Fill the field.\n{block(CLICK, CLICK, text)}\n{block(COMPLETE)}\n{DSML}"
    result = parse_tool_calls_detailed(raw)
    assert (result.status, result.thought) == (ToolCallParseStatus.VALID, "Fill the field.")
    assert [(call.action.name, call.action.arguments) for call in result.calls] == [
        ("click", {"index": "12"}),
        ("click", {"index": "12"}),
        ("type_text", {"text": "Android version"}),
    ]


def test_argument_validation_is_not_a_markup_error():
    result = parse_tool_calls_detailed(block(CLICK.replace("12", "not-a-number")))
    assert result.status == ToolCallParseStatus.VALID
    assert result.calls[0].action.arguments == {"index": "not-a-number"}

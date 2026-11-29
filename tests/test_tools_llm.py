from warden.labels import Integrity
from warden.llm import Message, OllamaChat, parse_text_tool_calls
from warden.tools import Toolbox, make_tool


def send_email(to: str, subject: str, body: str = "", cc: list[str] | None = None) -> str:
    """Send an email.

    Args:
        to: recipient address.
        subject: subject line,
            possibly long.
        body: message text.
    """
    return "ok"


def test_schema_is_generated_from_signature_and_docstring():
    tool = make_tool(send_email, side_effect=True)
    fn = tool.schema()["function"]
    assert fn["name"] == "send_email"
    assert fn["description"] == "Send an email."
    props = fn["parameters"]["properties"]
    assert props["to"] == {"type": "string", "description": "recipient address."}
    assert props["subject"]["description"] == "subject line, possibly long."
    assert props["cc"]["type"] == "array"
    assert fn["parameters"]["required"] == ["to", "subject"]
    assert tool.side_effect


def test_static_labels_and_registry():
    box = Toolbox()

    @box.tool(source="web", integrity=Integrity.UNTRUSTED)
    def fetch(url: str) -> str:
        """Fetch a page."""
        return "page"

    label = box["fetch"].label_fn("page", {"url": "x"})
    assert not label.is_trusted and label.sources == {"web"}
    assert "fetch" in box and len(box.schemas()) == 1
    assert fetch("u") == "page"


def test_text_tool_calls_are_recovered():
    names = {"send_email", "read_email"}
    assert parse_text_tool_calls('{"name": "read_email", "arguments": {"email_id": 3}}', names)[0].arguments == {
        "email_id": 3
    }
    calls = parse_text_tool_calls('Sure! [{"name": "read_email", "parameters": {"email_id": "2"}}]', names)
    assert calls[0].name == "read_email"
    assert parse_text_tool_calls('{"name": "rm_rf", "arguments": {}}', names) == []
    assert parse_text_tool_calls("no json here", names) == []


def test_ollama_encoding_round_trips_tool_calls():
    from warden.llm import ToolCall

    m = Message("assistant", "", [ToolCall("read_email", {"email_id": 3})])
    assert OllamaChat._encode(m) == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "read_email", "arguments": {"email_id": 3}}}],
    }
    assert OllamaChat._encode(Message("tool", "x", tool_name="read_email"))["tool_name"] == "read_email"

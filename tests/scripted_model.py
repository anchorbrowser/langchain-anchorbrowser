"""A chat model that replies with the messages it is given, in order, and accepts any tools."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedToolCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies):
    """A model that answers with ``replies``: a string is a final answer, a list is a turn of tool calls."""
    messages = [
        AIMessage(content=reply) if isinstance(reply, str) else AIMessage(content="", tool_calls=reply)
        for reply in replies
    ]
    return ScriptedToolCallingModel(messages=iter(messages))


def call(name, call_id="call-1", **args):
    return {"name": name, "args": args, "id": call_id}

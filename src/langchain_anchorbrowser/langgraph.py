"""LangGraph support: one Anchor browser session shared by every step of a graph run.

A node opens the session and stores its id in the graph state, the tools act in
that session, and a node closes it when the run finishes. The id is checkpointed
with the rest of the state, so a run that pauses for a person resumes in the same
browser.

Needs LangGraph 1.2 or later: ``pip install "langchain-anchorbrowser[langgraph]"``.
"""

import dataclasses
import inspect
import json
import re
import sys
from collections.abc import Mapping
from typing import Annotated, Any

from anchorbrowser import Anchorbrowser, APIConnectionError, APIError, APIStatusError, NotFoundError
from anchorbrowser.resources.tools import ToolsResource
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, BaseToolkit, InjectedToolCallId, ToolException
from pydantic import BaseModel, Field, model_validator
from typing_extensions import NotRequired

from ._compat import require
from .AnchorBaseTool import AnchorBaseTool, AnchorClient
from .sessions import describe_protection, end_session, start_session
from .sessions import session_options as resolve_session_options

_NEEDS_LANGGRAPH = (
    "langchain_anchorbrowser.langgraph needs LangGraph 1.2 or later. "
    'Install it with: pip install "langchain-anchorbrowser[langgraph]"'
)
# Before 1.2 the tool node cannot skip a state key that is not set yet.
require("langgraph", (1, 2), _NEEDS_LANGGRAPH)
try:
    from langgraph.graph import MessagesState
    from langgraph.prebuilt import InjectedState
    from langgraph.types import interrupt
except ImportError as e:
    raise ImportError(_NEEDS_LANGGRAPH) from e

SESSION_ID_KEY = "anchor_session_id"
LIVE_VIEW_URL_KEY = "anchor_live_view_url"
TAKEOVER_INTERRUPT = "anchor_browser_takeover"

_NO_SESSION = (
    "There is no browser session in the graph state. Run AnchorBrowserToolKit.open_session as a node before the "
    f"agent, and give the graph's state class the keys {SESSION_ID_KEY} and {LIVE_VIEW_URL_KEY} "
    "(AnchorBrowserState has both). Or use AnchorBrowserMiddleware with create_agent."
)
_TASK_DESCRIPTION = (
    "Give the browser a task in plain language and get the result back. An AI browser agent carries it out in "
    "an Anchor cloud browser: it opens pages, clicks, types, fills forms and reads what is on screen. Every call "
    "continues in the same browser, so the tabs, cookies and logins from earlier calls are still there. The "
    "browser works on one task at a time, so send one task per turn."
)
_UNREADABLE = "Anchor Browser answered in a form that could not be read, so the result is unknown."
# The arguments of the SDK call that a developer may set for every task. The tool sets the prompt, the
# URL and the session itself, and `async` would return before the task has a result.
_TASK_OPTIONS = sorted(
    set(inspect.signature(ToolsResource.perform_web_task).parameters)
    - {"self", "prompt", "url", "session_id", "async_", "extra_query"}
)
_RESERVED_BODY_FIELDS = ("prompt", "url", "async")


class AnchorBrowserState(MessagesState):
    """Graph state with the chat messages and the browser session of the run.

    Use it as the state of a ``StateGraph``, or add the two session keys to your own state.
    The tools read both keys from the state, so neither one is part of a tool's arguments.
    """

    anchor_session_id: NotRequired[str | None]
    anchor_live_view_url: NotRequired[str | None]


def _check_task_options(options: Mapping[str, Any] | None, max_steps: int | None) -> None:
    options = options or {}
    unknown = [name for name in options if name not in _TASK_OPTIONS]
    # extra_body is for fields the SDK does not know yet. One that has an argument, or that the tool
    # sets itself, would override it without a trace.
    taken = (*_RESERVED_BODY_FIELDS, *_TASK_OPTIONS)
    unknown += [f"extra_body[{name!r}]" for name in options.get("extra_body") or {} if name in taken]
    if unknown:
        raise ValueError(f"task_options cannot set {unknown}. Use any of: {', '.join(_TASK_OPTIONS)}.")
    if max_steps is not None and "max_steps" in options:
        raise ValueError("Set max_steps either as an argument or in task_options, not both.")


def _utf8(text: str) -> str:
    """The text with what is not valid UTF-8 replaced, such as half of an emoji."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _text(value: Any, session_id: str, live_view_url: str | None = None) -> str:
    """Serialize a tool result for the model: valid UTF-8, without the session id or the live view link."""
    text = _utf8(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
    if live_view_url:
        text = text.replace(live_view_url, "<live view>")
    return text.replace(session_id, "<session>")


def _data(response: Any) -> Mapping[str, Any]:
    """The ``data`` object of an SDK response."""
    body = response
    if isinstance(response, BaseModel):
        body = response.model_dump(by_alias=True, exclude_unset=True, warnings=False)
    data = body.get("data") if isinstance(body, Mapping) else None
    if not isinstance(data, Mapping):
        raise ToolException(_UNREADABLE)
    return data


def _api_error(error: Exception, session_id: str, live_view_url: str | None = None) -> ToolException:
    """Turn a failed API call into a tool error for the model, without the session id the API puts in its text."""
    if isinstance(error, APIConnectionError):
        return ToolException(
            "The connection to Anchor Browser was lost before an answer arrived, so the result is unknown. The "
            "browser may have finished the work. Check the page before you repeat a step."
        )
    if not isinstance(error, APIStatusError):
        return ToolException(_UNREADABLE)
    body = error.body
    detail = body.get("error", body) if isinstance(body, Mapping) else body
    if isinstance(detail, Mapping):
        detail = detail.get("message", detail)
    text = _text(str(detail or error.message), session_id, live_view_url)
    if error.status_code in (404, 410) or re.search(r"\bSession\b.* is not running", text):
        return ToolException(
            "The browser session has ended, so this did not run. A session ends when it is idle for too long or "
            "reaches its time limit, and a new one cannot start in this run. Tell the user what you finished."
        )
    if error.status_code == 409:
        return ToolException(
            "The browser is still working on another task, so this one did not start. Wait for that task, then "
            "give the browser one task at a time."
        )
    return ToolException(f"Anchor Browser returned an error (HTTP {error.status_code}): {text[:500]}")


class AnchorBrowserTaskTool(AnchorBaseTool, BaseTool):
    """Run a task in the browser session held in the graph state."""

    name: str = "anchor_browser_task"
    description: str = _TASK_DESCRIPTION
    handle_tool_error: bool = True
    max_steps: int | None = None
    task_options: dict[str, Any] | None = None

    class InputSchema(BaseModel):
        task: str = Field(description="What to do and what to return, in plain language. One goal per call.")
        url: str | None = Field(
            default=None,
            description="A URL to open before the task starts. Leave it out to continue on the current page.",
        )
        state: Annotated[Any, InjectedState()] = None
        tool_call_id: Annotated[str | None, InjectedToolCallId] = None

    args_schema: type[BaseModel] = InputSchema

    @model_validator(mode="after")
    def _task_options_are_known(self) -> "AnchorBrowserTaskTool":
        _check_task_options(self.task_options, self.max_steps)
        return self

    def _run(self, task: str, url: str | None = None, state: Any = None, tool_call_id: str | None = None) -> str:
        session_id, live_view_url = _read(state, SESSION_ID_KEY), _read(state, LIVE_VIEW_URL_KEY)
        if not session_id:
            raise RuntimeError(_NO_SESSION)

        # A session runs one task at a time, and the tool calls of one turn run in parallel, in no fixed
        # order. So the first task of a turn runs, and the model is asked to send the others afterwards.
        turn, later = _turn_of(state, tool_call_id)
        if turn is not None:
            # A call that has its answer already did not run, for example one that a person rejected.
            answered = {getattr(message, "tool_call_id", None) for message in later}
            tasks = [c["id"] for c in turn.tool_calls if c["name"] == self.name and c["id"] not in answered]
            if tasks.count(tool_call_id) > 1:
                raise ToolException(
                    "This task did not run: two tasks of this turn have the same tool call id, so the browser "
                    "cannot tell which one is first. Send one task per turn."
                )
            if tasks and tasks[0] != tool_call_id:
                raise ToolException(
                    "This task did not run: the browser takes one task per turn, and this turn has an earlier "
                    "one. Send this task again in your next turn."
                )

        request = dict(self.task_options or {})
        if self.max_steps is not None:
            request["max_steps"] = self.max_steps
        if url:
            request["url"] = _utf8(url)

        try:
            # A task can run for minutes, and a second request would run it a second time.
            response = self.client.with_options(max_retries=0).tools.perform_web_task(
                prompt=_utf8(task), session_id=session_id, **request
            )
        except (APIError, ValueError) as e:
            raise _api_error(e, session_id, live_view_url) from e

        data = _data(response)
        result = data.get("result")
        if "output_schema" in request and isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                pass
        outcome = {"status": data["status"]} if data.get("status") else {}
        # A failed task can name its session in the reason it gives.
        return _text({**outcome, "result": result}, session_id, live_view_url)


class AnchorBrowserPagesTool(AnchorBaseTool, BaseTool):
    """List the tabs of the browser session held in the graph state."""

    name: str = "anchor_browser_pages"
    description: str = (
        "List the tabs that are open in the browser, with the title and URL of each. Use it to check where the "
        "browser is, for example after a person took over."
    )
    handle_tool_error: bool = True

    class InputSchema(BaseModel):
        session_id: Annotated[str | None, InjectedState(SESSION_ID_KEY)] = None
        live_view_url: Annotated[str | None, InjectedState(LIVE_VIEW_URL_KEY)] = None

    args_schema: type[BaseModel] = InputSchema

    def _run(self, session_id: str | None = None, live_view_url: str | None = None) -> str:
        if not session_id:
            raise RuntimeError(_NO_SESSION)
        try:
            response = self.client.sessions.get_session_pages(session_id)
        except (APIError, ValueError) as e:
            raise _api_error(e, session_id, live_view_url) from e

        # Each page also has an inspector URL that opens the browser. The model gets the title and URL only.
        pages = [
            {"title": page.get("title"), "url": page.get("url")}
            for page in _data(response).get("items") or []
            if isinstance(page, Mapping)
        ]
        return _text(pages, session_id, live_view_url)


class AnchorHumanTakeoverTool(BaseTool):
    """Pause the graph and hand the browser to a person.

    The tool calls LangGraph's ``interrupt`` with ``{"type": "anchor_browser_takeover", "request": ...,
    "live_view_url": ...}``. Show the live view to the person, then resume the graph with
    ``Command(resume="their answer")``. The graph needs a checkpointer and a ``thread_id``:
    without them a paused run cannot continue, so the tool raises an error and does not pause.
    """

    name: str = "anchor_request_human_help"
    description: str = (
        "Pause and hand the browser to a person when you cannot go on alone: a sign-in that needs their password "
        "or a one-time code, a step that needs their approval such as a payment, or a bot check that did not "
        "clear. The person sees the live browser and can act in it. Call this tool on its own, not together with "
        "other tools. It returns what the person answered when they hand the browser back."
    )
    handle_tool_error: bool = True

    class InputSchema(BaseModel):
        request: str = Field(description="What the person should do or decide, in one or two sentences.")
        state: Annotated[Any, InjectedState()] = None
        tool_call_id: Annotated[str | None, InjectedToolCallId] = None

    args_schema: type[BaseModel] = InputSchema

    def _run(
        self, request: str, state: Any = None, tool_call_id: str | None = None, *, config: RunnableConfig
    ) -> str:
        session_id, live_view_url = _read(state, SESSION_ID_KEY), _read(state, LIVE_VIEW_URL_KEY)
        if not session_id:
            raise RuntimeError(_NO_SESSION)
        if not live_view_url:
            raise RuntimeError("The browser session has no live view link, so a person cannot take it over.")

        configurable = config.get("configurable") or {}
        # LangGraph keeps the run's checkpointer under this key, and None when there is none.
        if not configurable.get("thread_id") or configurable.get("__pregel_checkpointer", True) is None:
            raise RuntimeError(
                f"{self.name} pauses the graph, and only a graph with a checkpointer can continue after a pause. "
                "Compile the graph with a checkpointer and run it with a thread_id."
            )

        # When the graph resumes, the tool node can run every tool call of the paused turn again. A browser
        # task in that turn would then run twice, so the pause only happens in a turn of its own.
        turn, _ = _turn_of(state, tool_call_id)
        if turn is None:
            raise RuntimeError(
                f"{self.name} could not find its own tool call in the graph state, so it cannot tell whether it "
                "is safe to pause. Run it in a tool node that gets the state with the messages."
            )
        if len(turn.tool_calls) > 1:
            raise ToolException(
                "Nothing was asked: a request for a person has to be the only tool call of a turn, and this turn "
                f"has others. Call {self.name} again on its own."
            )

        answer = _interrupt(
            {"type": TAKEOVER_INTERRUPT, "request": request, "live_view_url": live_view_url}, config
        )
        return f"The person handed the browser back and answered: {_text(answer, session_id, live_view_url)}"


class AnchorBrowserToolKit(BaseToolkit):
    """One Anchor browser session for each run of a graph.

    ``open_session`` and ``close_session`` are graph nodes. ``get_tools`` returns the tools
    that act in the session the nodes keep in the graph state::

        browser = AnchorBrowserToolKit()
        builder.add_node("open_browser", browser.open_session)
        builder.add_node("tools", ToolNode(browser.get_tools()))
        builder.add_node("close_browser", browser.close_session)

    The session starts from ``session_preset`` and ``session_options``, see
    :func:`langchain_anchorbrowser.session_options`. ``human_takeover`` adds the tool that
    pauses the graph for a person. ``max_steps`` and ``task_options`` go to every task:
    ``task_options`` takes the arguments of the SDK's ``tools.perform_web_task``, such as
    ``model`` or ``output_schema``.

    A run that stops on an error does not reach ``close_session``. Call it yourself with
    the state of the run, or the session stays open until it times out.
    """

    session_preset: str | None = None
    session_options: dict[str, Any] | None = None
    human_takeover: bool = False
    max_steps: int | None = None
    task_options: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _options_are_known(self) -> "AnchorBrowserToolKit":
        resolve_session_options(self.session_preset, self.session_options)
        _check_task_options(self.task_options, self.max_steps)
        return self

    def get_tools(self) -> list[BaseTool]:
        description = _TASK_DESCRIPTION + describe_protection(
            resolve_session_options(self.session_preset, self.session_options)
        )
        tools: list[BaseTool] = [
            AnchorBrowserTaskTool(description=description, max_steps=self.max_steps, task_options=self.task_options),
            AnchorBrowserPagesTool(),
        ]
        if self.human_takeover:
            tools.append(AnchorHumanTakeoverTool())
        return tools

    def open_session(self, state: Any = None) -> dict[str, Any]:
        """Graph node: start the browser session of this run and store it in the state.

        A session that is already in the state and still running is kept. That happens when a
        thread runs again after an earlier run stopped before ``close_session``.
        """
        client = _client()
        current = _read(state, SESSION_ID_KEY)
        if current and _is_running(client, current):
            return {}
        data = start_session(client, self.session_preset, self.session_options)
        return {SESSION_ID_KEY: data.id, LIVE_VIEW_URL_KEY: getattr(data, "live_view_url", None)}

    def close_session(self, state: Any) -> dict[str, Any]:
        """Graph node: end the browser session of this run and clear it from the state."""
        session_id = _read(state, SESSION_ID_KEY)
        if session_id:
            end_session(_client(), session_id)
        return {SESSION_ID_KEY: None, LIVE_VIEW_URL_KEY: None}


def _client() -> Anchorbrowser:
    return AnchorClient().initialize()[1]


def _read(state: Any, key: str) -> Any:
    """Read a key of the graph state, which is a dict, or a Pydantic model or dataclass."""
    return state.get(key) if isinstance(state, Mapping) else getattr(state, key, None)


def _turn_of(state: Any, tool_call_id: str | None) -> tuple[Any, list[Any]]:
    """The AI message in the state that made the tool call, and the messages after it.

    The messages can be under any key. A model can use an id again in a later turn, so the
    latest message with the id is the one.
    """
    if isinstance(state, Mapping):
        values = list(state.values())
    elif isinstance(state, BaseModel):
        values = [getattr(state, name) for name in type(state).model_fields]
    elif dataclasses.is_dataclass(state):
        values = [getattr(state, field.name) for field in dataclasses.fields(state)]
    else:
        values = []
    for value in values:
        if isinstance(value, list):
            for index in reversed(range(len(value))):
                calls = getattr(value[index], "tool_calls", None) or []
                if any(call.get("id") == tool_call_id for call in calls):
                    return value[index], value[index + 1 :]
    return None, []


def _interrupt(payload: dict[str, Any], config: RunnableConfig) -> Any:
    """LangGraph's ``interrupt``: it raises on the first pass and returns the person's answer on resume."""
    if sys.version_info >= (3, 11):
        return interrupt(payload)
    # interrupt() finds the run through a context variable. In an async run on Python 3.10 the
    # variable does not reach the thread the tool runs in, so set it from the tool's own config.
    from langchain_core.runnables.config import var_child_runnable_config

    token = var_child_runnable_config.set(config)
    try:
        return interrupt(payload)
    finally:
        var_child_runnable_config.reset(token)


def _is_running(client: Anchorbrowser, session_id: str) -> bool:
    """Whether a session still runs. A 404 or a status other than ``running`` says no. Other errors are raised."""
    try:
        data = client.sessions.get_session(session_id).data
    except NotFoundError:
        return False
    return getattr(data, "status", None) == "running"


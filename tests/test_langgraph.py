"""One browser session per graph run: nodes open and close it, the tools act in it, a person can take it over."""

import asyncio
import dataclasses
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from anchorbrowser import InternalServerError
from langchain_core.messages import AnyMessage, ToolMessage
from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict

from langchain_anchorbrowser._compat import require

try:
    require("langgraph", (1, 2), "needs LangGraph 1.2 or later")
except ImportError as e:
    raise unittest.SkipTest(str(e)) from e

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from langchain_anchorbrowser.langgraph import (
    AnchorBrowserPagesTool,
    AnchorBrowserState,
    AnchorBrowserTaskTool,
    AnchorBrowserToolKit,
    AnchorHumanTakeoverTool,
)
from tests.fake_anchor_api import CDP_URL, LIVE_VIEW_URL, RECOMMENDED_SESSION, SESSION_ID, AnchorAPITestCase
from tests.scripted_model import call, scripted

TASK = "/v1/tools/perform-web-task"
SESSION = f"/v1/sessions/{SESSION_ID}"
QUESTION = {"messages": [{"role": "user", "content": "What is the cheapest book?"}]}
NEW_SESSION = {"data": {
    "id": "sess-2", "cdp_url": CDP_URL, "live_view_url": "https://live.anchorbrowser.io?sessionId=sess-2"}}
ENDED = "The browser session has ended, so this did not run."


def task_response(result, status="success"):
    """The body of a perform-web-task response, as the tools read it."""
    return {"data": {
        "result": result, "sessionId": SESSION_ID, "status": status, "steps": 2, "executionTimeMs": 4793}}


def build_graph(toolkit, model, checkpointer=None, open_browser=True, state=AnchorBrowserState, messages="messages"):
    def agent(values):
        return {messages: [model.invoke(values[messages])]}

    builder = StateGraph(state)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(toolkit.get_tools(), messages_key=messages))
    builder.add_node("close_browser", toolkit.close_session)
    if open_browser:
        builder.add_node("open_browser", toolkit.open_session)
        builder.add_edge(START, "open_browser")
        builder.add_edge("open_browser", "agent")
    else:
        builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", lambda values: tools_condition(values, messages_key=messages),
                                  {"tools": "tools", END: "close_browser"})
    builder.add_edge("tools", "agent")
    builder.add_edge("close_browser", END)
    return builder.compile(checkpointer=checkpointer)


def tool_messages(result, key="messages"):
    return [m for m in result[key] if isinstance(m, ToolMessage)]


def seen_by_the_model(result):
    """Everything in the conversation: message text, tool call arguments and tool results."""
    return json.dumps([[m.content, getattr(m, "tool_calls", [])] for m in result["messages"]], default=str)


class TestGraphRun(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.api.route_json_sequence("POST", TASK, [task_response("Opened the Travel category"),
                                                   task_response("It's Only the Himalayas, £45.17")])
        self.api.route_json("GET", f"{SESSION}/pages", {"data": {"count": 1, "items": [{
            "id": "A9F42DCD", "title": "Travel | Books to Scrape", "url": "https://books.toscrape.com/travel",
            "frontend_url": f"https://anchorforge.io/devtools-frontend/inspector.html?sessionId={SESSION_ID}&rt=secret",
        }]}})

    def run_two_tasks(self, toolkit=None, **kwargs):
        model = scripted(
            [call("anchor_browser_task", task="Open the Travel category", url="https://books.toscrape.com")],
            [call("anchor_browser_task", "call-2", task="Return the cheapest book and its price")],
            "It's Only the Himalayas, £45.17.",
        )
        return build_graph(toolkit or AnchorBrowserToolKit(), model, **kwargs).invoke(QUESTION)

    def test_every_task_of_a_run_acts_in_one_session(self):
        result = self.run_two_tasks()

        tasks = self.api.calls("POST", TASK)
        self.assertEqual([t.query for t in tasks], [{"sessionId": SESSION_ID}, {"sessionId": SESSION_ID}])
        self.assertEqual(tasks[0].json(), {"prompt": "Open the Travel category", "url": "https://books.toscrape.com"})
        self.assertEqual(tasks[1].json(), {"prompt": "Return the cheapest book and its price"})
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "It's Only the Himalayas, £45.17.")

    def test_session_opens_with_the_recommended_configuration(self):
        self.run_two_tasks()

        self.assertEqual(self.session_request(), RECOMMENDED_SESSION)

    def test_toolkit_takes_a_preset_and_options(self):
        self.run_two_tasks(AnchorBrowserToolKit(
            session_preset="basic", session_options={"identities": [{"id": "identity-1"}]}))

        self.assertEqual(self.session_request(), {"identities": [{"id": "identity-1"}]})

    def test_task_returns_status_and_result(self):
        result = self.run_two_tasks()

        self.assertEqual([m.content for m in tool_messages(result)], [
            '{"status": "success", "result": "Opened the Travel category"}',
            '{"status": "success", "result": "It\'s Only the Himalayas, £45.17"}',
        ])

    def test_session_is_cleared_from_the_state_when_the_run_ends(self):
        result = self.run_two_tasks()

        self.assertIsNone(result["anchor_session_id"])
        self.assertIsNone(result["anchor_live_view_url"])

    def test_session_stays_out_of_the_conversation(self):
        result = self.run_two_tasks()

        conversation = seen_by_the_model(result)
        for secret in (SESSION_ID, LIVE_VIEW_URL, CDP_URL):
            self.assertNotIn(secret, conversation)

    def test_tool_arguments_shown_to_the_model_have_no_session(self):
        schemas = {tool.name: set(tool.tool_call_schema.model_json_schema().get("properties", {}))
                   for tool in AnchorBrowserToolKit(human_takeover=True).get_tools()}

        self.assertEqual(schemas, {
            "anchor_browser_task": {"task", "url"},
            "anchor_browser_pages": set(),
            "anchor_request_human_help": {"request"},
        })

    def test_session_named_by_the_model_is_ignored(self):
        model = scripted([call("anchor_browser_task", task="Read the page", session_id="another-session")], "Done.")

        build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})

    def test_tool_calls_of_one_turn_share_the_session(self):
        model = scripted([call("anchor_browser_task", task="Read the first tab"),
                          call("anchor_browser_pages", "call-2")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})
        self.assertEqual(len(self.api.calls("GET", f"{SESSION}/pages")), 1)
        self.assertEqual(len(tool_messages(result)), 2)
        self.assertSessionOpenedAndClosed()

    def test_only_the_first_task_of_a_turn_runs(self):
        self.api.route_json("POST", TASK, task_response("Done"), delay=0.1)
        model = scripted(
            [call("anchor_browser_pages", "call-0"),
             call("anchor_browser_task", task="Open the cart"),
             call("anchor_browser_task", "call-2", task="Press checkout"),
             call("anchor_browser_task", "call-3", task="Confirm the order")],
            [call("anchor_browser_task", "call-4", task="Press checkout")],
            "Done.",
        )

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        _, opened, second, third, checkout = tool_messages(result)
        self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)], ["Open the cart", "Press checkout"])
        self.assertEqual(self.api.most_in_flight[("POST", TASK)], 1)
        self.assertEqual(json.loads(opened.content)["status"], "success")
        for refused in (second, third):
            self.assertEqual(refused.status, "error")
            self.assertIn("the browser takes one task per turn", refused.content)
        self.assertEqual(json.loads(checkout.content)["status"], "success")

    def test_only_the_first_task_of_a_turn_runs_in_an_async_run(self):
        self.api.route_json("POST", TASK, task_response("Done"), delay=0.1)
        model = scripted([call("anchor_browser_task", task="Open the cart"),
                          call("anchor_browser_task", "call-2", task="Press checkout")], "Done.")

        result = asyncio.run(build_graph(AnchorBrowserToolKit(), model).ainvoke(QUESTION))

        opened, refused = tool_messages(result)
        self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)], ["Open the cart"])
        self.assertEqual(json.loads(opened.content)["status"], "success")
        self.assertIn("the browser takes one task per turn", refused.content)

    def test_tasks_that_share_a_call_id_do_not_run(self):
        model = scripted([call("anchor_browser_task", task="Open the cart"),
                          call("anchor_browser_task", task="Press checkout")],
                         [call("anchor_browser_task", "call-2", task="Open the cart")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        first, second, sent_alone = tool_messages(result)
        for refused in (first, second):
            self.assertEqual(refused.status, "error")
            self.assertIn("have the same tool call id", refused.content)
        self.assertEqual(json.loads(sent_alone.content)["status"], "success")
        self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)], ["Open the cart"])

    def test_call_id_that_a_later_turn_uses_again_is_read_from_that_turn(self):
        self.api.route_json("POST", TASK, task_response("Done"), delay=0.1)
        model = scripted([call("anchor_browser_task", task="Open the cart")],
                         [call("anchor_browser_task", "call-2", task="Press checkout"),
                          call("anchor_browser_task", task="Confirm the order")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)],
                         ["Open the cart", "Press checkout"])
        self.assertEqual([m.status for m in tool_messages(result)], ["success", "success", "error"])

    def test_half_an_emoji_in_a_task_is_sent_as_valid_text(self):
        model = scripted([call("anchor_browser_task", task="Search for \ud83d", url="https://example.com/\ud83d")],
                         "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(self.api.calls("POST", TASK)[0].json(),
                         {"prompt": "Search for ?", "url": "https://example.com/?"})
        self.assertEqual(json.loads(tool_messages(result)[0].content)["status"], "success")

    def test_async_run_acts_in_one_session(self):
        model = scripted([call("anchor_browser_task", task="Open the Travel category")], "Done.")

        result = asyncio.run(build_graph(AnchorBrowserToolKit(), model).ainvoke(QUESTION))

        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "Done.")

    def test_task_sends_max_steps_and_task_options(self):
        schema = {"type": "object", "properties": {"title": {"type": "string"}}}
        self.api.route_json("POST", TASK, task_response('{"title": "It\'s Only the Himalayas"}'))
        toolkit = AnchorBrowserToolKit(max_steps=15, task_options={"model": "gpt-5.6-luna", "output_schema": schema})
        model = scripted([call("anchor_browser_task", task="Return the cheapest book")], "Done.")

        result = build_graph(toolkit, model).invoke(QUESTION)

        self.assertEqual(self.api.calls("POST", TASK)[0].json(), {
            "prompt": "Return the cheapest book", "max_steps": 15, "model": "gpt-5.6-luna", "output_schema": schema,
        })
        self.assertEqual(json.loads(tool_messages(result)[0].content),
                         {"status": "success", "result": {"title": "It's Only the Himalayas"}})

    def test_result_that_looks_like_json_stays_text_without_an_output_schema(self):
        self.api.route_json("POST", TASK, task_response('{"title": "It\'s Only the Himalayas"}'))
        model = scripted([call("anchor_browser_task", task="Return the cheapest book")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(json.loads(tool_messages(result)[0].content)["result"],
                         '{"title": "It\'s Only the Himalayas"}')

    def test_empty_url_from_the_model_is_not_sent(self):
        model = scripted([call("anchor_browser_task", task="Read the page", url="")],
                         [call("anchor_browser_task", "call-2", task="Read it again", url=None)], "Done.")

        build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual([t.json() for t in self.api.calls("POST", TASK)],
                         [{"prompt": "Read the page"}, {"prompt": "Read it again"}])

    def test_task_result_never_names_the_session(self):
        self.api.route_json("POST", TASK, task_response(f"Session {SESSION_ID} lost its page", status="error"))
        model = scripted([call("anchor_browser_task", task="Open the page")], "It failed.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(json.loads(tool_messages(result)[0].content),
                         {"status": "error", "result": "Session <session> lost its page"})

    def test_task_result_is_always_valid_text(self):
        # Half of an emoji, as a result cut in the middle of one has it.
        self.api.route("POST", TASK, body=b'{"data": {"status": "success", "result": "Done \\ud83d"}}')
        model = scripted([call("anchor_browser_task", task="Open the page")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(tool_messages(result)[0].content.encode("utf-8").decode("utf-8"),
                         '{"status": "success", "result": "Done ?"}')

    def test_state_can_be_a_pydantic_model(self):
        class State(BaseModel):
            messages: Annotated[list[AnyMessage], add_messages] = []
            anchor_session_id: str | None = None
            anchor_live_view_url: str | None = None

        toolkit = AnchorBrowserToolKit()
        model = scripted([call("anchor_browser_task", task="Open the Travel category")], "Done.")
        builder = StateGraph(State)
        builder.add_node("open_browser", toolkit.open_session)
        builder.add_node("agent", lambda state: {"messages": [model.invoke(state.messages)]})
        builder.add_node("tools", ToolNode(toolkit.get_tools()))
        builder.add_node("close_browser", toolkit.close_session)
        builder.add_edge(START, "open_browser")
        builder.add_edge("open_browser", "agent")
        builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "close_browser"})
        builder.add_edge("tools", "agent")
        builder.add_edge("close_browser", END)

        result = builder.compile().invoke(QUESTION)

        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})
        self.assertSessionOpenedAndClosed()
        self.assertIsNone(result["anchor_session_id"])

    def test_failed_task_reports_its_status(self):
        self.api.route_json("POST", TASK, task_response("The page did not load", status="error"))
        model = scripted([call("anchor_browser_task", task="Open the page")], "It did not load.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(json.loads(tool_messages(result)[0].content),
                         {"status": "error", "result": "The page did not load"})

    def test_pages_lists_titles_and_urls_only(self):
        model = scripted([call("anchor_browser_pages")], "The browser is on the Travel page.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(tool_messages(result)[0].content,
                         '[{"title": "Travel | Books to Scrape", "url": "https://books.toscrape.com/travel"}]')

    def test_pages_never_name_the_session(self):
        self.api.route_json("GET", f"{SESSION}/pages", {"data": {"items": [
            {"title": "Orders café", "url": f"https://live.anchorbrowser.io/inspector.html?sessionId={SESSION_ID}"}]}})
        model = scripted([call("anchor_browser_pages")], "Done.")

        result = build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION)

        self.assertEqual(
            tool_messages(result)[0].content,
            '[{"title": "Orders café", "url": "https://live.anchorbrowser.io/inspector.html?sessionId=<session>"}]')

    def test_session_keys_can_be_kept_out_of_the_graph_input_and_output(self):
        toolkit = AnchorBrowserToolKit()
        model = scripted([call("anchor_browser_task", task="Open the Travel category")], "Done.")
        builder = StateGraph(AnchorBrowserState, input_schema=MessagesState, output_schema=MessagesState)
        builder.add_node("open_browser", toolkit.open_session)
        builder.add_node("agent", lambda state: {"messages": [model.invoke(state["messages"])]})
        builder.add_node("tools", ToolNode(toolkit.get_tools()))
        builder.add_node("close_browser", toolkit.close_session)
        builder.add_edge(START, "open_browser")
        builder.add_edge("open_browser", "agent")
        builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "close_browser"})
        builder.add_edge("tools", "agent")
        builder.add_edge("close_browser", END)

        result = builder.compile().invoke({**QUESTION, "anchor_session_id": "someone-elses-session"})

        self.assertEqual(self.api.calls("GET", "/v1/sessions/someone-elses-session"), [])
        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})
        self.assertEqual(set(result), {"messages"})
        self.assertSessionOpenedAndClosed()


class TestLiveViewLinkWithItsOwnToken(AnchorAPITestCase):
    """The live view link is kept from the model as a whole, also when the session id is not in it."""

    LINK = "https://live.anchorbrowser.io/view/one-time-token"

    def setUp(self):
        super().setUp()
        self.api.route_json("POST", "/v1/sessions",
                            {"data": {"id": SESSION_ID, "cdp_url": CDP_URL, "live_view_url": self.LINK}})

    def answer_to(self, tool_call):
        result = build_graph(AnchorBrowserToolKit(), scripted([tool_call], "Done.")).invoke(QUESTION)
        self.assertNotIn(self.LINK, seen_by_the_model(result))
        return tool_messages(result)[0].content

    def test_task_result(self):
        self.api.route_json("POST", TASK, task_response(f"Watch the browser at {self.LINK}"))

        self.assertEqual(self.answer_to(call("anchor_browser_task", task="Open the page")),
                         '{"status": "success", "result": "Watch the browser at <live view>"}')

    def test_open_tabs(self):
        self.api.route_json("GET", f"{SESSION}/pages", {"data": {"items": [{"title": "Live", "url": self.LINK}]}})

        self.assertEqual(self.answer_to(call("anchor_browser_pages")), '[{"title": "Live", "url": "<live view>"}]')

    def test_api_errors(self):
        self.api.route_json("POST", TASK, {"error": f"Cannot open {self.LINK}"}, status=400)
        self.api.route_json("GET", f"{SESSION}/pages", {"error": f"Cannot open {self.LINK}"}, status=400)

        for tool_call in (call("anchor_browser_task", task="Open the page"), call("anchor_browser_pages")):
            with self.subTest(tool=tool_call["name"]):
                self.assertEqual(self.answer_to(tool_call),
                                 "Anchor Browser returned an error (HTTP 400): Cannot open <live view>")


class TestManyThreads(AnchorAPITestCase):
    def test_runs_at_the_same_time_each_keep_their_own_session(self):
        ids = [f"sess-{n}" for n in range(6)]
        self.api.route_json_sequence("POST", "/v1/sessions", [
            {"data": {"id": i, "live_view_url": f"https://live.anchorbrowser.io?sessionId={i}"}} for i in ids])
        self.api.route_json("POST", TASK, task_response("Read it"), delay=0.05)
        for i in ids:
            self.api.route_json("DELETE", f"/v1/sessions/{i}", {"data": {"status": "deleted"}})

        class Model:
            """Asks for one task, named after the thread's question, and answers once the task is back."""

            def invoke(self, messages):
                first = not any(isinstance(m, ToolMessage) for m in messages)
                task = call("anchor_browser_task", task=f"Read the page for {messages[0].content}")
                return scripted([task] if first else "Done.").invoke(messages)

        graph = build_graph(AnchorBrowserToolKit(), Model(), checkpointer=InMemorySaver())

        def run(thread):
            question = {"messages": [{"role": "user", "content": f"thread {thread}"}]}
            seen = []
            for update in graph.stream(question, {"configurable": {"thread_id": thread}}, stream_mode="updates"):
                seen += [u["anchor_session_id"] for node, u in update.items() if node == "open_browser"]
            return seen[0]

        with ThreadPoolExecutor(len(ids)) as pool:
            opened = list(pool.map(run, range(len(ids))))

        self.assertEqual(sorted(opened), ids)
        # Each thread's task ran in the session that thread opened.
        self.assertEqual({t.json()["prompt"]: t.query["sessionId"] for t in self.api.calls("POST", TASK)},
                         {f"Read the page for thread {n}": opened[n] for n in range(len(ids))})
        for i in ids:
            self.assertEqual(len(self.api.calls("DELETE", f"/v1/sessions/{i}")), 1)

    def test_thread_that_runs_again_gets_a_new_session(self):
        self.api.route_json_sequence("POST", "/v1/sessions", [
            {"data": {"id": SESSION_ID, "live_view_url": LIVE_VIEW_URL}}, NEW_SESSION])
        self.api.route_json("DELETE", "/v1/sessions/sess-2", {"data": {"status": "deleted"}})
        self.api.route_json("POST", TASK, task_response("Read it"))
        config = {"configurable": {"thread_id": "thread-1"}}
        checkpointer = InMemorySaver()

        for _ in range(2):
            model = scripted([call("anchor_browser_task", task="Read the page")], "Done.")
            build_graph(AnchorBrowserToolKit(), model, checkpointer=checkpointer).invoke(QUESTION, config)

        self.assertEqual([t.query["sessionId"] for t in self.api.calls("POST", TASK)], [SESSION_ID, "sess-2"])
        self.assertEqual(len(self.api.calls("DELETE", SESSION)), 1)
        self.assertEqual(len(self.api.calls("DELETE", "/v1/sessions/sess-2")), 1)


class TestErrors(AnchorAPITestCase):
    def run_one_task(self, toolkit=None):
        model = scripted([call("anchor_browser_task", task="Read the page")], "I could not read it.")
        return build_graph(toolkit or AnchorBrowserToolKit(), model).invoke(QUESTION)

    def assert_reported(self, result, text):
        message = tool_messages(result)[0]
        self.assertEqual(message.status, "error")
        self.assertIn(text, message.content)
        self.assertNotIn(SESSION_ID, seen_by_the_model(result))
        self.assertEqual(result["messages"][-1].content, "I could not read it.")
        self.assertSessionOpenedAndClosed()

    def test_ended_session_is_reported_to_the_model(self):
        for status, body in ((410, {"error": "Gone", "code": 410}),
                             (404, {"error": {"code": 404, "message": "Session not found"}}),
                             (400, {"error": {"code": 400, "message": f"Session {SESSION_ID} is not running"}})):
            with self.subTest(status=status):
                self.api.reset()
                self.api.route_json("POST", TASK, body, status=status)

                self.assert_reported(self.run_one_task(), ENDED)

    def test_ended_session_is_reported_by_the_pages_tool(self):
        self.api.route_json("GET", f"{SESSION}/pages", {"error": {
            "code": 400, "message": f"Session {SESSION_ID} is not running (status: completed)"}}, status=400)
        model = scripted([call("anchor_browser_pages")], "I could not read it.")

        self.assert_reported(build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION), ENDED)

    def test_api_error_is_reported_without_the_session_id(self):
        self.api.route_json("POST", TASK, {"error": {
            "code": 400, "message": f"Model 'x' is not available for session {SESSION_ID}."}}, status=400)

        result = self.run_one_task()

        self.assertEqual(
            tool_messages(result)[0].content,
            "Anchor Browser returned an error (HTTP 400): Model 'x' is not available for session <session>.")
        self.assert_reported(result, "HTTP 400")

    def test_other_errors_that_say_not_running_are_not_an_ended_session(self):
        self.api.route_json("POST", TASK, {"error": "The proxy is not running"}, status=400)

        result = self.run_one_task()

        self.assertEqual(tool_messages(result)[0].content,
                         "Anchor Browser returned an error (HTTP 400): The proxy is not running")

    def test_long_api_error_is_cut(self):
        self.api.route_json("POST", TASK, {"error": "x" * 5000}, status=400)

        result = self.run_one_task()

        self.assertEqual(tool_messages(result)[0].content,
                         "Anchor Browser returned an error (HTTP 400): " + "x" * 500)

    def test_busy_session_is_reported_to_the_model(self):
        self.api.route_json("POST", TASK, {
            "error": "An agent is already running on this session; wait for it to finish, or cancel it",
            "code": "session_busy", "runId": "run-1"}, status=409)

        self.assert_reported(self.run_one_task(), "The browser is still working on another task")

    def test_failed_task_is_not_sent_again(self):
        self.api.route_json("POST", TASK, {"error": "No browser was available"}, status=500)

        self.assert_reported(self.run_one_task(), "HTTP 500")
        self.assertEqual(len(self.api.calls("POST", TASK)), 1)

    def test_lost_connection_is_reported_and_the_task_is_not_sent_again(self):
        self.api.route_dropped("POST", TASK)

        self.assert_reported(self.run_one_task(), "The connection to Anchor Browser was lost")
        self.assertEqual(len(self.api.calls("POST", TASK)), 1)

    def test_lost_connection_is_reported_by_the_pages_tool(self):
        self.api.route_dropped("GET", f"{SESSION}/pages")
        model = scripted([call("anchor_browser_pages")], "I could not read it.")

        self.assert_reported(build_graph(AnchorBrowserToolKit(), model).invoke(QUESTION),
                             "The connection to Anchor Browser was lost")

    def test_answer_that_cannot_be_read_is_reported(self):
        for body, content_type in ((b"<html>Bad gateway</html>", "text/html"),
                                   (b'{"data": ["not", "an", "object"]}', "application/json"),
                                   (b"{broken", "application/json"),
                                   (b"", "application/json")):
            with self.subTest(body=body):
                self.api.reset()
                self.api.route("POST", TASK, body=body, content_type=content_type)

                self.assert_reported(self.run_one_task(), "answered in a form that could not be read")

    def test_tools_need_a_session_in_the_state(self):
        for tool_call in (call("anchor_browser_task", task="Read the page"),
                          call("anchor_browser_pages"),
                          call("anchor_request_human_help", request="Sign in")):
            graph = build_graph(AnchorBrowserToolKit(human_takeover=True), scripted([tool_call], "Done."),
                                checkpointer=InMemorySaver(), open_browser=False)

            with self.subTest(tool=tool_call["name"]), \
                    self.assertRaisesRegex(RuntimeError, "no browser session in the graph state"):
                graph.invoke(QUESTION, {"configurable": {"thread_id": tool_call["name"]}})

        self.assertEqual(self.api.requests, [])

    def test_state_class_without_the_session_keys_is_named_in_the_error(self):
        model = scripted([call("anchor_browser_task", task="Read the page")], "Done.")
        graph = build_graph(AnchorBrowserToolKit(), model, state=MessagesState)

        with self.assertRaisesRegex(RuntimeError, "state class the keys anchor_session_id and anchor_live_view_url"):
            graph.invoke(QUESTION)

    def test_failure_to_close_the_session_does_not_fail_the_run(self):
        self.api.route_json("POST", TASK, task_response("Read it"))
        self.api.route_json("DELETE", SESSION, {"error": {"code": 500}}, status=500)

        with self.assertLogs("langchain_anchorbrowser", level="WARNING") as logs:
            result = self.run_one_task()

        self.assertIn(SESSION_ID, "\n".join(logs.output))
        self.assertEqual(result["messages"][-1].content, "I could not read it.")
        self.assertIsNone(result["anchor_session_id"])

    def test_nothing_logged_holds_a_connection_url(self):
        self.api.route_json("POST", TASK, task_response("Read it"))

        with self.assertLogs("langchain_anchorbrowser", level="DEBUG") as logs:
            self.run_one_task()

        output = "\n".join(logs.output)
        self.assertIn(f"Created Anchor session {SESSION_ID}", output)
        self.assertIn(f"Closed Anchor session {SESSION_ID}", output)
        self.assertNotIn(CDP_URL, output)
        self.assertNotIn(LIVE_VIEW_URL, output)


class TestTaskOptions(AnchorAPITestCase):
    def test_options_the_tool_sets_itself_are_refused(self):
        for options in ({"prompt": "Do something else"}, {"session_id": "another"}, {"url": "https://example.com"},
                        {"async_": True}, {"extra_query": {"sessionId": "another"}}, {"modle": "gpt-5.6-luna"},
                        {"extra_body": {"prompt": "Do something else"}}, {"extra_body": {"async": True}},
                        {"extra_body": {"url": "https://example.com"}}, {"extra_body": {"max_steps": 500}}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "task_options cannot set"):
                AnchorBrowserToolKit(task_options=options)
            with self.subTest(tool=options), self.assertRaisesRegex(ValueError, "task_options cannot set"):
                AnchorBrowserTaskTool(task_options=options)

        self.assertEqual(self.api.requests, [])

    def test_max_steps_is_set_in_one_place(self):
        with self.assertRaisesRegex(ValueError, "max_steps either as an argument or in task_options"):
            AnchorBrowserToolKit(max_steps=10, task_options={"max_steps": 20})

        options = {"max_steps": 20, "model": "gpt-5.6-luna", "extra_body": {"extended_system_message": "Be brief"}}
        self.assertEqual(AnchorBrowserToolKit(task_options=options).get_tools()[0].task_options, options)

    def test_session_settings_are_checked_when_the_toolkit_is_built(self):
        with self.assertRaisesRegex(ValueError, "Unknown Anchor session preset"):
            AnchorBrowserToolKit(session_preset="fast")
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            AnchorBrowserToolKit(session_options={"proxy": {"active": True}})


class TestOpenSession(AnchorAPITestCase):
    def test_stores_the_session_and_its_live_view(self):
        update = AnchorBrowserToolKit().open_session({})

        self.assertEqual(update, {"anchor_session_id": SESSION_ID, "anchor_live_view_url": LIVE_VIEW_URL})

    def test_keeps_a_session_that_is_still_running(self):
        self.api.route_json("GET", SESSION, {"data": {"session_id": SESSION_ID, "status": "running"}})

        update = AnchorBrowserToolKit().open_session({"anchor_session_id": SESSION_ID})

        self.assertEqual(update, {})
        self.assertEqual(self.api.calls("POST", "/v1/sessions"), [])

    def test_replaces_a_session_that_is_not_running(self):
        for answer in ({"data": {"session_id": SESSION_ID, "status": "completed"}},
                       {"data": {"session_id": SESSION_ID, "status": "failed"}},
                       {"data": {"session_id": SESSION_ID}},
                       {"data": None}):
            with self.subTest(answer=answer):
                self.api.reset()
                self.api.route_json("GET", SESSION, answer)
                self.api.route_json("POST", "/v1/sessions", NEW_SESSION)

                update = AnchorBrowserToolKit().open_session({"anchor_session_id": SESSION_ID})

                self.assertEqual(update, {"anchor_session_id": "sess-2",
                                          "anchor_live_view_url": "https://live.anchorbrowser.io?sessionId=sess-2"})

    def test_replaces_a_session_the_api_does_not_know(self):
        self.api.route_json("GET", SESSION, {"error": {"code": 404, "message": "Session not found"}}, status=404)
        self.api.route_json("POST", "/v1/sessions", NEW_SESSION)

        update = AnchorBrowserToolKit().open_session({"anchor_session_id": SESSION_ID})

        self.assertEqual(update["anchor_session_id"], "sess-2")

    def test_keeps_the_session_when_its_status_cannot_be_read(self):
        self.api.route_json("GET", SESSION, {"error": "No browser was available"}, status=500)

        with self.assertRaises(InternalServerError):
            AnchorBrowserToolKit().open_session({"anchor_session_id": SESSION_ID})

        self.assertEqual(self.api.calls("POST", "/v1/sessions"), [])

    def test_close_session_without_a_session_calls_nothing(self):
        for state in ({"messages": []}, {}, None):
            with self.subTest(state=state):
                update = AnchorBrowserToolKit().close_session(state)

                self.assertEqual(update, {"anchor_session_id": None, "anchor_live_view_url": None})
        self.assertEqual(self.api.requests, [])


class TestHumanTakeover(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.api.route_json_sequence("POST", TASK, [task_response("The site asks for a one-time code"),
                                                   task_response("Signed in. 3 open orders")])
        self.config = {"configurable": {"thread_id": "thread-1"}}

    def build(self):
        model = scripted(
            [call("anchor_browser_task", task="Sign in", url="https://shop.example")],
            [call("anchor_request_human_help", "call-2", request="Enter the one-time code sent to your phone")],
            [call("anchor_browser_task", "call-3", task="Count the open orders")],
            "You have 3 open orders.",
        )
        return build_graph(AnchorBrowserToolKit(human_takeover=True), model, checkpointer=InMemorySaver())

    def test_pauses_with_the_request_and_the_live_view(self):
        paused = self.build().invoke(QUESTION, self.config)

        self.assertEqual([i.value for i in paused["__interrupt__"]], [{
            "type": "anchor_browser_takeover",
            "request": "Enter the one-time code sent to your phone",
            "live_view_url": LIVE_VIEW_URL,
        }])

    def test_session_stays_open_while_the_graph_waits(self):
        graph = self.build()

        graph.invoke(QUESTION, self.config)

        self.assertEqual(self.api.calls("DELETE", SESSION), [])
        self.assertEqual(graph.get_state(self.config).values["anchor_session_id"], SESSION_ID)

    def test_resumes_in_the_same_session_with_the_answer(self):
        graph = self.build()
        graph.invoke(QUESTION, self.config)

        result = graph.invoke(Command(resume="Done, I entered the code"), self.config)

        self.assertEqual(tool_messages(result)[1].content,
                         "The person handed the browser back and answered: Done, I entered the code")
        self.assertEqual([t.query for t in self.api.calls("POST", TASK)], [{"sessionId": SESSION_ID}] * 2)
        self.assertEqual(self.api.calls("POST", TASK)[1].json(), {"prompt": "Count the open orders"})
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "You have 3 open orders.")
        self.assertNotIn(LIVE_VIEW_URL, seen_by_the_model(result))

    def test_resume_into_a_session_that_ended_is_reported_to_the_model(self):
        graph = self.build()
        graph.invoke(QUESTION, self.config)
        self.api.route_json("POST", TASK, {"error": f"Session {SESSION_ID} is not running", "code": 410}, status=410)

        result = graph.invoke(Command(resume="Done"), self.config)

        self.assertIn(ENDED, tool_messages(result)[2].content)
        self.assertEqual(len(self.api.calls("POST", "/v1/sessions")), 1)

    def test_request_that_shares_a_turn_is_refused_so_no_task_runs_twice(self):
        for messages, state in (("messages", AnchorBrowserState), ("chat", ChatState)):
            with self.subTest(messages_key=messages):
                self.api.reset()
                self.api.route_json("POST", TASK, task_response("In the cart"))
                model = scripted(
                    [call("anchor_browser_task", task="Put the jacket in the cart"),
                     call("anchor_request_human_help", "call-2", request="Approve the order")],
                    [call("anchor_request_human_help", "call-3", request="Approve the order")],
                    "Ordered.",
                )
                graph = build_graph(AnchorBrowserToolKit(human_takeover=True), model, checkpointer=InMemorySaver(),
                                    state=state, messages=messages)
                question = {messages: QUESTION["messages"]}

                paused = graph.invoke(question, self.config)
                result = graph.invoke(Command(resume="Approved"), self.config)

                _, refused, answered = tool_messages(result, messages)
                self.assertEqual(refused.status, "error")
                self.assertIn("Call anchor_request_human_help again on its own", refused.content)
                self.assertEqual(paused["__interrupt__"][0].value["request"], "Approve the order")
                self.assertIn("answered: Approved", answered.content)
                self.assertEqual(len(self.api.calls("POST", TASK)), 1)
                self.assertSessionOpenedAndClosed()

    def test_state_can_be_an_object_instead_of_a_dict(self):
        @dataclasses.dataclass(slots=True)
        class SlotsState:
            messages: Annotated[list[AnyMessage], add_messages] = dataclasses.field(default_factory=list)
            anchor_session_id: str | None = None
            anchor_live_view_url: str | None = None

        class ModelState(BaseModel):
            messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
            anchor_session_id: str | None = None
            anchor_live_view_url: str | None = None

        for state in (SlotsState, ModelState):
            with self.subTest(state=state.__name__):
                self.api.reset()
                self.api.route_json("POST", TASK, task_response("In the cart"))
                toolkit = AnchorBrowserToolKit(human_takeover=True)
                model = scripted([call("anchor_browser_task", task="Put the jacket in the cart"),
                                  call("anchor_request_human_help", "call-2", request="Approve the order")],
                                 [call("anchor_request_human_help", "call-3", request="Approve the order")], "Ordered.")
                builder = StateGraph(state)
                builder.add_node("open_browser", toolkit.open_session)
                builder.add_node("agent", lambda values, model=model: {"messages": [model.invoke(values.messages)]})
                builder.add_node("tools", ToolNode(toolkit.get_tools()))
                builder.add_node("close_browser", toolkit.close_session)
                builder.add_edge(START, "open_browser")
                builder.add_edge("open_browser", "agent")
                builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "close_browser"})
                builder.add_edge("tools", "agent")
                builder.add_edge("close_browser", END)
                graph = builder.compile(checkpointer=InMemorySaver())

                paused = graph.invoke(QUESTION, self.config)
                result = graph.invoke(Command(resume="Approved"), self.config)

                self.assertEqual(paused["__interrupt__"][0].value["request"], "Approve the order")
                self.assertEqual(result["messages"][-1].content, "Ordered.")
                self.assertEqual(len(self.api.calls("POST", TASK)), 1)
                self.assertSessionOpenedAndClosed()

    def test_two_requests_in_one_turn_are_both_refused(self):
        model = scripted([call("anchor_request_human_help", request="Sign in"),
                          call("anchor_request_human_help", "call-2", request="Approve")], "Done.")
        graph = build_graph(AnchorBrowserToolKit(human_takeover=True), model, checkpointer=InMemorySaver())

        result = graph.invoke(QUESTION, self.config)

        self.assertNotIn("__interrupt__", result)
        self.assertEqual([m.status for m in tool_messages(result)], ["error", "error"])

    def test_answer_that_is_not_text_is_passed_as_json(self):
        graph = self.build()
        graph.invoke(QUESTION, self.config)

        result = graph.invoke(Command(resume={"approved": True, "note": "café"}), self.config)

        self.assertEqual(tool_messages(result)[1].content,
                         'The person handed the browser back and answered: {"approved": true, "note": "café"}')

    def test_answer_that_repeats_the_live_view_link_is_cleaned(self):
        graph = self.build()
        graph.invoke(QUESTION, self.config)

        result = graph.invoke(Command(resume=f"Done, I used {LIVE_VIEW_URL}"), self.config)

        self.assertEqual(tool_messages(result)[1].content,
                         "The person handed the browser back and answered: Done, I used <live view>")

    def test_pauses_and_resumes_in_an_async_run(self):
        async def run():
            graph = self.build()
            paused = await graph.ainvoke(QUESTION, self.config)
            return paused, await graph.ainvoke(Command(resume="Done"), self.config)

        paused, result = asyncio.run(run())

        self.assertEqual(paused["__interrupt__"][0].value["live_view_url"], LIVE_VIEW_URL)
        self.assertEqual(result["messages"][-1].content, "You have 3 open orders.")
        self.assertSessionOpenedAndClosed()

    def test_takeover_needs_a_graph_that_can_resume(self):
        for config in (None, self.config):
            model = scripted([call("anchor_request_human_help", request="Sign in")], "Done.")
            graph = build_graph(AnchorBrowserToolKit(human_takeover=True), model)

            with self.subTest(config=config), \
                    self.assertRaisesRegex(RuntimeError, "Compile the graph with a checkpointer"):
                graph.invoke(QUESTION, config)

    def test_takeover_needs_a_live_view_link(self):
        self.api.route_json("POST", "/v1/sessions", {"data": {"id": SESSION_ID}})
        model = scripted([call("anchor_request_human_help", request="Sign in")], "Done.")
        graph = build_graph(AnchorBrowserToolKit(human_takeover=True), model, checkpointer=InMemorySaver())

        with self.assertRaisesRegex(RuntimeError, "has no live view link"):
            graph.invoke(QUESTION, self.config)

    def test_takeover_does_not_pause_when_it_cannot_find_its_turn(self):
        tool_call = {"name": "anchor_request_human_help", "id": "call-1", "type": "tool_call", "args": {
            "request": "Sign in",
            "state": {"messages": [], "anchor_session_id": SESSION_ID, "anchor_live_view_url": LIVE_VIEW_URL}}}

        with self.assertRaisesRegex(RuntimeError, "could not find its own tool call"):
            AnchorHumanTakeoverTool().invoke(tool_call, {"configurable": {"thread_id": "thread-1"}})

    def test_takeover_tool_is_opt_in(self):
        self.assertEqual([type(t) for t in AnchorBrowserToolKit().get_tools()],
                         [AnchorBrowserTaskTool, AnchorBrowserPagesTool])
        self.assertEqual([type(t) for t in AnchorBrowserToolKit(human_takeover=True).get_tools()],
                         [AnchorBrowserTaskTool, AnchorBrowserPagesTool, AnchorHumanTakeoverTool])


class ChatState(TypedDict):
    """A state that keeps its messages under another key."""

    chat: Annotated[list[AnyMessage], add_messages]
    anchor_session_id: NotRequired[str | None]
    anchor_live_view_url: NotRequired[str | None]


class TestTaskDescription(AnchorAPITestCase):
    PROXY = "goes through Anchor's proxy"
    CAPTCHA = "solves CAPTCHAs"
    STEALTH = "runs a browser build made to avoid bot detection"

    def description(self, **settings):
        return AnchorBrowserToolKit(**settings).get_tools()[0].description

    def test_names_the_protections_the_session_has(self):
        plain = {"session_preset": "basic"}
        for settings, named in (
                ({}, [self.PROXY, self.CAPTCHA, self.STEALTH]),
                ({"session_preset": "stealth-starter"}, [self.PROXY, self.CAPTCHA]),
                ({"session_preset": "mac"}, [self.PROXY, self.CAPTCHA, self.STEALTH]),
                ({**plain, "session_options": {"session": {"proxy": {"active": True}}}}, [self.PROXY]),
                ({**plain, "session_options": {"browser": {"captcha_solver": {"active": True}}}}, [self.CAPTCHA]),
                ({**plain, "session_options": {"browser": {"extra_stealth": {"active": True}}}}, [self.STEALTH]),
                ({**plain, "session_options": {"session": {"hardware": "mac"}}}, [self.STEALTH]),
                ({**plain, "session_options": {"session": {"hardware": {"type": "mac", "fallback": True}}}},
                 [self.STEALTH]),
                ({"session_options": {"session": {"proxy": {"active": False}}}}, [self.CAPTCHA, self.STEALTH])):
            with self.subTest(settings=settings):
                description = self.description(**settings)

                self.assertEqual([p for p in (self.PROXY, self.CAPTCHA, self.STEALTH) if p in description], named)
                self.assertIn("so use it for sites that block plain HTTP requests or show a bot check.", description)

    def test_default_description_reads_as_one_sentence(self):
        self.assertTrue(self.description().endswith(
            " The browser goes through Anchor's proxy, solves CAPTCHAs and runs a browser build made to avoid bot "
            "detection, so use it for sites that block plain HTTP requests or show a bot check."))

    def test_leaves_bot_checks_out_for_a_plain_session(self):
        description = self.description(session_preset="basic")

        self.assertNotIn("bot check", description)
        self.assertTrue(description.endswith("The browser works on one task at a time, so send one task per turn."))

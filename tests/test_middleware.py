"""A create_agent agent with AnchorBrowserMiddleware gets one browser session for each run."""

import asyncio
import json
import threading
import unittest
from unittest.mock import patch

from langchain_core.tools import tool

from langchain_anchorbrowser._compat import require

try:
    require("langgraph", (1, 2), "needs LangGraph 1.2 or later")
    require("langchain", (1, 3), "needs LangChain 1.3 or later")
except ImportError as e:
    raise unittest.SkipTest(str(e)) from e

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_anchorbrowser import AnchorContentTool
from langchain_anchorbrowser import langgraph as browser_module
from langchain_anchorbrowser.middleware import AnchorBrowserMiddleware
from tests.fake_anchor_api import LIVE_VIEW_URL, PROXY, RECOMMENDED_SESSION, SESSION_ID, AnchorAPITestCase
from tests.scripted_model import call, scripted
from tests.test_langgraph import QUESTION, SESSION, TASK, seen_by_the_model, task_response, tool_messages

HTML = "<html><body><h1>All products</h1></body></html>"


@tool
def broken_tool() -> str:
    """A tool that fails."""
    raise RuntimeError("the tool broke")


class TestAgentWithBrowser(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.api.route_json_sequence("POST", TASK, [task_response("Opened the Travel category"),
                                                   task_response("It's Only the Himalayas, £45.17")])
        self.config = {"configurable": {"thread_id": "thread-1"}}

    def two_tasks(self):
        return scripted(
            [call("anchor_browser_task", task="Open the Travel category", url="https://books.toscrape.com")],
            [call("anchor_browser_task", "call-2", task="Return the cheapest book and its price")],
            "It's Only the Himalayas, £45.17.",
        )

    def test_every_task_of_a_run_acts_in_one_session(self):
        agent = create_agent(self.two_tasks(), middleware=[AnchorBrowserMiddleware()])

        result = agent.invoke(QUESTION)

        self.assertEqual([t.query for t in self.api.calls("POST", TASK)], [{"sessionId": SESSION_ID}] * 2)
        self.assertEqual(self.session_request(), RECOMMENDED_SESSION)
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "It's Only the Himalayas, £45.17.")

    def test_session_is_not_in_the_output_or_the_conversation(self):
        agent = create_agent(self.two_tasks(), middleware=[AnchorBrowserMiddleware()])

        result = agent.invoke(QUESTION)

        self.assertEqual(set(result), {"messages"})
        self.assertNotIn(SESSION_ID, seen_by_the_model(result))
        self.assertNotIn(LIVE_VIEW_URL, seen_by_the_model(result))

    def test_session_cannot_be_set_from_the_agent_input(self):
        agent = create_agent(self.two_tasks(), middleware=[AnchorBrowserMiddleware()])

        agent.invoke({**QUESTION, "anchor_session_id": "someone-elses-session"})

        self.assertEqual(self.api.calls("GET", "/v1/sessions/someone-elses-session"), [])
        self.assertEqual([t.query for t in self.api.calls("POST", TASK)], [{"sessionId": SESSION_ID}] * 2)

    def test_settings_reach_the_session_and_the_tasks(self):
        timeout = {"idle_timeout": 15, "max_duration": 30}
        middleware = AnchorBrowserMiddleware(
            session_preset="stealth-starter", session_options={"session": {"timeout": timeout}},
            max_steps=10, task_options={"model": "gpt-5.6-luna"})

        create_agent(self.two_tasks(), middleware=[middleware]).invoke(QUESTION)

        request = self.session_request()
        self.assertEqual(request["session"], {"proxy": PROXY, "timeout": timeout})
        self.assertNotIn("extra_stealth", request["browser"])
        self.assertEqual(self.api.calls("POST", TASK)[1].json(), {
            "prompt": "Return the cheapest book and its price", "max_steps": 10, "model": "gpt-5.6-luna"})

    def test_works_next_to_the_other_tools(self):
        self.api.route("POST", "/v1/tools/fetch/webpage", body=HTML.encode(), content_type="text/html")
        model = scripted(
            [call("anchor_content_tool", url="https://books.toscrape.com"),
             call("anchor_browser_task", "call-2", task="Open the Travel category")],
            "Done.",
        )
        agent = create_agent(model, tools=[AnchorContentTool()], middleware=[AnchorBrowserMiddleware()])

        result = agent.invoke(QUESTION)

        self.assertEqual({m.tool_call_id: m.content for m in tool_messages(result)}, {
            "call-1": HTML,
            "call-2": json.dumps({"status": "success", "result": "Opened the Travel category"}),
        })
        self.assertSessionOpenedAndClosed()

    def test_only_the_first_task_of_a_turn_runs(self):
        for run in ("invoke", "ainvoke"):
            with self.subTest(run=run):
                self.api.reset()
                self.api.route_json("POST", TASK, task_response("Done"), delay=0.1)
                model = scripted(
                    [call("anchor_browser_task", task="Open the cart"),
                     call("anchor_browser_task", "call-2", task="Press checkout")],
                    [call("anchor_browser_task", "call-3", task="Press checkout")],
                    "Done.",
                )
                agent = create_agent(model, middleware=[AnchorBrowserMiddleware()])

                result = agent.invoke(QUESTION) if run == "invoke" else asyncio.run(agent.ainvoke(QUESTION))

                answers = {m.tool_call_id: m for m in tool_messages(result)}
                self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)],
                                 ["Open the cart", "Press checkout"])
                self.assertEqual(self.api.most_in_flight[("POST", TASK)], 1)
                self.assertIn("the browser takes one task per turn", answers["call-2"].content)
                self.assertEqual([answers[i].status for i in ("call-1", "call-2", "call-3")],
                                 ["success", "error", "success"])

    def test_task_a_person_approved_runs_when_they_rejected_the_one_before_it(self):
        model = scripted(
            [call("anchor_browser_task", task="Delete the account"),
             call("anchor_browser_task", "call-2", task="Open the cart")],
            "The cart is open.",
        )
        approval = HumanInTheLoopMiddleware(interrupt_on={"anchor_browser_task": True})
        agent = create_agent(model, middleware=[AnchorBrowserMiddleware(), approval], checkpointer=InMemorySaver())
        agent.invoke(QUESTION, self.config)

        result = agent.invoke(
            Command(resume={"decisions": [{"type": "reject", "message": "Do not delete it"}, {"type": "approve"}]}),
            self.config)

        answers = {m.tool_call_id: m for m in tool_messages(result)}
        self.assertEqual([t.json()["prompt"] for t in self.api.calls("POST", TASK)], ["Open the cart"])
        self.assertEqual(answers["call-1"].status, "error")
        self.assertEqual(json.loads(answers["call-2"].content)["status"], "success")
        self.assertSessionOpenedAndClosed()

    def test_async_run_acts_in_one_session(self):
        agent = create_agent(self.two_tasks(), middleware=[AnchorBrowserMiddleware()])

        result = asyncio.run(agent.ainvoke(QUESTION))

        self.assertEqual([t.query for t in self.api.calls("POST", TASK)], [{"sessionId": SESSION_ID}] * 2)
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "It's Only the Himalayas, £45.17.")

    def test_async_run_opens_and_closes_the_session_off_the_event_loop(self):
        threads = {}

        def record(name, function):
            def wrapper(*args, **kwargs):
                threads[name] = threading.current_thread()
                return function(*args, **kwargs)
            return wrapper

        async def run():
            agent = create_agent(self.two_tasks(), middleware=[AnchorBrowserMiddleware()])
            await agent.ainvoke(QUESTION)
            return threading.current_thread()

        with patch.object(browser_module, "start_session", record("open", browser_module.start_session)), \
                patch.object(browser_module, "end_session", record("close", browser_module.end_session)):
            loop_thread = asyncio.run(run())

        self.assertEqual(set(threads), {"open", "close"})
        self.assertIsNot(threads["open"], loop_thread)
        self.assertIsNot(threads["close"], loop_thread)

    def test_session_can_stay_open_for_the_next_run_of_the_thread(self):
        self.api.route_json("GET", SESSION, {"data": {"session_id": SESSION_ID, "status": "running"}})
        middleware = AnchorBrowserMiddleware(close_session=False)
        first = create_agent(scripted([call("anchor_browser_task", task="Sign in")], "Signed in."),
                             middleware=[middleware], checkpointer=InMemorySaver())
        first.invoke(QUESTION, self.config)
        second = create_agent(scripted([call("anchor_browser_task", task="Count the orders")], "3 orders."),
                              middleware=[middleware], checkpointer=first.checkpointer)

        second.invoke({"messages": [{"role": "user", "content": "How many orders?"}]}, self.config)

        self.assertEqual(len(self.api.calls("POST", "/v1/sessions")), 1)
        self.assertEqual([t.query for t in self.api.calls("POST", TASK)], [{"sessionId": SESSION_ID}] * 2)
        self.assertEqual(self.api.calls("DELETE", SESSION), [])

    def test_session_of_a_run_that_failed_can_be_closed_from_its_state(self):
        middleware = AnchorBrowserMiddleware()
        model = scripted([call("anchor_browser_task", task="Open the Travel category")], [call("broken_tool")], "Done.")
        agent = create_agent(model, tools=[broken_tool], middleware=[middleware], checkpointer=InMemorySaver())

        with self.assertRaisesRegex(RuntimeError, "the tool broke"):
            agent.invoke(QUESTION, self.config)
        self.assertEqual(self.api.calls("DELETE", SESSION), [])

        middleware.toolkit.close_session(agent.get_state(self.config).values)

        self.assertSessionOpenedAndClosed()


class TestHumanTakeover(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.api.route_json("POST", TASK, task_response("Signed in. 3 open orders"))
        self.config = {"configurable": {"thread_id": "thread-1"}}
        model = scripted(
            [call("anchor_request_human_help", request="Sign in to the shop")],
            [call("anchor_browser_task", "call-2", task="Count the open orders")],
            "You have 3 open orders.",
        )
        self.agent = create_agent(
            model, middleware=[AnchorBrowserMiddleware(human_takeover=True)], checkpointer=InMemorySaver())

    def test_pauses_with_the_live_view_and_keeps_the_session_open(self):
        paused = self.agent.invoke(QUESTION, self.config)

        self.assertEqual(paused["__interrupt__"][0].value, {
            "type": "anchor_browser_takeover", "request": "Sign in to the shop", "live_view_url": LIVE_VIEW_URL})
        self.assertEqual(set(paused), {"messages", "__interrupt__"})
        self.assertEqual(self.api.calls("DELETE", SESSION), [])

    def test_live_view_can_be_read_from_the_agent_state(self):
        self.agent.invoke(QUESTION, self.config)

        self.assertEqual(self.agent.get_state(self.config).values["anchor_live_view_url"], LIVE_VIEW_URL)

    def test_request_that_shares_a_turn_is_refused(self):
        model = scripted(
            [call("anchor_browser_task", task="Put the jacket in the cart"),
             call("anchor_request_human_help", "call-2", request="Approve the order")],
            "I put the jacket in the cart.",
        )
        agent = create_agent(model, middleware=[AnchorBrowserMiddleware(human_takeover=True)],
                             checkpointer=InMemorySaver())

        result = agent.invoke(QUESTION, self.config)

        refused = next(m for m in tool_messages(result) if m.tool_call_id == "call-2")
        self.assertNotIn("__interrupt__", result)
        self.assertEqual(refused.status, "error")
        self.assertEqual(len(self.api.calls("POST", TASK)), 1)
        self.assertSessionOpenedAndClosed()

    def test_takeover_needs_an_agent_that_can_resume(self):
        model = scripted([call("anchor_request_human_help", request="Sign in to the shop")], "Done.")
        agent = create_agent(model, middleware=[AnchorBrowserMiddleware(human_takeover=True)])

        with self.assertRaisesRegex(RuntimeError, "Compile the graph with a checkpointer"):
            agent.invoke(QUESTION, self.config)

    def test_resumes_in_the_same_session_and_closes_it(self):
        self.agent.invoke(QUESTION, self.config)

        result = self.agent.invoke(Command(resume="Signed in"), self.config)

        self.assertEqual(tool_messages(result)[0].content,
                         "The person handed the browser back and answered: Signed in")
        self.assertEqual(self.api.calls("POST", TASK)[0].query, {"sessionId": SESSION_ID})
        self.assertSessionOpenedAndClosed()
        self.assertEqual(result["messages"][-1].content, "You have 3 open orders.")

    def test_pauses_and_resumes_in_an_async_run(self):
        async def run():
            paused = await self.agent.ainvoke(QUESTION, self.config)
            return paused, await self.agent.ainvoke(Command(resume="Signed in"), self.config)

        paused, result = asyncio.run(run())

        self.assertEqual(paused["__interrupt__"][0].value["live_view_url"], LIVE_VIEW_URL)
        self.assertEqual(result["messages"][-1].content, "You have 3 open orders.")
        self.assertSessionOpenedAndClosed()

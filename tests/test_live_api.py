"""Live smoke tests against the real Anchor Browser API. Any error fails the test."""

import base64
import json
import os
import unittest
from unittest.mock import patch

from langchain_anchorbrowser import AnchorContentTool, AnchorScreenshotTool, AnchorTaskListTool, SimpleAnchorWebTaskTool
from langchain_anchorbrowser._compat import require
from langchain_anchorbrowser.AnchorBaseTool import AnchorClient

LIVE = unittest.skipUnless(os.environ.get("ANCHORBROWSER_API_KEY"), "ANCHORBROWSER_API_KEY not set")


@LIVE
class TestLiveAnchorAPI(unittest.TestCase):
    def setUp(self):
        AnchorClient._instance = None

    def invoke_and_check_session_closed(self, tool, tool_input):
        sessions = tool.client.sessions
        with patch.object(sessions, "delete_session", wraps=sessions.delete_session) as delete_session, \
                self.assertNoLogs("langchain_anchorbrowser", level="WARNING"):
            result = tool.invoke(tool_input)
        delete_session.assert_called_once()
        return result

    def test_content_returns_html(self):
        html = AnchorContentTool().invoke({"url": "https://example.com"})

        self.assertIsInstance(html, str)
        self.assertIn("Example Domain", html)

    def test_screenshot_returns_base64_image(self):
        encoded = self.invoke_and_check_session_closed(
            AnchorScreenshotTool(), {"url": "https://example.com", "width": 800, "height": 600})

        image = base64.b64decode(encoded, validate=True)
        self.assertGreater(len(image), 1000)
        self.assertTrue(image.startswith((b"\xff\xd8\xff", b"\x89PNG")), "expected JPEG or PNG bytes")

    def test_web_task_returns_result(self):
        result = self.invoke_and_check_session_closed(
            SimpleAnchorWebTaskTool(),
            {"prompt": "What is the main heading on this page? Reply with the heading text.", "url": "https://example.com"},
        )

        payload = json.loads(result)
        self.assertTrue(payload)
        self.assertIn("example domain", json.dumps(payload).lower())

    def test_list_tasks_returns_payload(self):
        payload = json.loads(AnchorTaskListTool().invoke({"page": "1", "limit": "5"}))

        self.assertIn("tasks", payload)
        self.assertIsInstance(payload["tasks"], list)
        self.assertIn("total", payload)


@LIVE
class TestLiveBrowserSession(unittest.TestCase):
    """A graph run and an agent run, each in one real browser session. The model's turns are scripted."""

    def setUp(self):
        try:
            require("langgraph", (1, 2), "needs LangGraph 1.2 or later")
            require("langchain", (1, 3), "needs LangChain 1.3 or later")
        except ImportError as e:
            self.skipTest(str(e))
        from langchain_anchorbrowser.langgraph import AnchorBrowserToolKit

        AnchorClient._instance = None
        self.toolkit = AnchorBrowserToolKit()
        self.client = AnchorClient().initialize()[1]
        self.opened = []
        # A test that fails halfway must not leave its browser running.
        self.addCleanup(lambda: [self.toolkit.close_session({"anchor_session_id": s}) for s in self.opened])

    def session_status(self, session_id):
        return self.client.sessions.get_session(session_id).data.status

    def test_graph_run_keeps_one_browser_across_tool_calls(self):
        from tests.scripted_model import call, scripted
        from tests.test_langgraph import build_graph, tool_messages

        model = scripted(
            [call("anchor_browser_task", task="Open the Travel category from the sidebar.",
                  url="https://books.toscrape.com")],
            [call("anchor_browser_pages", "call-2")],
            # Two tasks in one turn: the session takes one at a time, so the second is sent back to the model.
            [call("anchor_browser_task", "call-3",
                  task="How many books does this category list? Reply with the number only."),
             call("anchor_browser_task", "call-4",
                  task="What is the title of the first book in this category? Reply with the title only.")],
            [call("anchor_browser_task", "call-5",
                  task="What is the title of the first book in this category? Reply with the title only.")],
            "Done.",
        )
        graph = build_graph(self.toolkit, model)
        result = None

        with self.assertNoLogs("langchain_anchorbrowser", level="WARNING"):
            for mode, chunk in graph.stream({"messages": [{"role": "user", "content": "Count the travel books"}]},
                                            stream_mode=["updates", "values"]):
                if mode == "updates" and "open_browser" in chunk:
                    self.opened.append(chunk["open_browser"]["anchor_session_id"])
                    self.assertEqual(self.session_status(self.opened[0]), "running")
                elif mode == "values":
                    result = chunk

        opened, pages, counted, refused, first_book = tool_messages(result)
        self.assertEqual(json.loads(opened.content)["status"], "success")
        # The later calls see the page the first call opened: they run in the same browser.
        self.assertIn("travel", json.loads(pages.content)[0]["url"])
        self.assertEqual(json.loads(counted.content)["status"], "success")
        self.assertIn("11", str(json.loads(counted.content)["result"]))
        self.assertIn("the browser takes one task per turn", refused.content)
        self.assertEqual(json.loads(first_book.content)["status"], "success")
        self.assertIn("himalayas", str(json.loads(first_book.content)["result"]).lower())
        self.assertEqual(len(self.opened), 1)
        self.assertNotEqual(self.session_status(self.opened[0]), "running")
        self.assertNotIn(self.opened[0], json.dumps([m.content for m in result["messages"]]))

    def test_agent_run_pauses_for_a_person_and_resumes_in_the_same_browser(self):
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command

        from langchain_anchorbrowser.middleware import AnchorBrowserMiddleware
        from tests.scripted_model import call, scripted
        from tests.test_langgraph import tool_messages

        model = scripted(
            [call("anchor_browser_task", task="Open the Mystery category from the sidebar.",
                  url="https://books.toscrape.com")],
            [call("anchor_request_human_help", "call-2", request="Check the page and reply when I can go on.")],
            [call("anchor_browser_task", "call-3",
                  task="What is the heading of this page? Reply with the heading only.")],
            "Done.",
        )
        agent = create_agent(
            model, middleware=[AnchorBrowserMiddleware(human_takeover=True)], checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "live-takeover"}}

        paused = agent.invoke({"messages": [{"role": "user", "content": "Read the Mystery page"}]}, config)

        takeover = paused["__interrupt__"][0].value
        session_id = agent.get_state(config).values["anchor_session_id"]
        self.opened.append(session_id)
        self.assertEqual(takeover["type"], "anchor_browser_takeover")
        self.assertTrue(takeover["live_view_url"].startswith("https://"))
        self.assertEqual(self.session_status(session_id), "running")

        result = agent.invoke(Command(resume="Go on"), config)

        heading = json.loads(tool_messages(result)[-1].content)
        self.assertEqual(heading["status"], "success")
        self.assertIn("mystery", str(heading["result"]).lower())
        self.assertNotEqual(self.session_status(session_id), "running")


if __name__ == '__main__':
    unittest.main()

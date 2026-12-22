"""Session presets, and the options each session-opening tool sends when it creates its session."""

import logging
import os
import sys
import unittest
from unittest.mock import patch

from anchorbrowser import BadRequestError, InternalServerError, PermissionDeniedError

from langchain_anchorbrowser import (
    SESSION_PRESETS,
    AnchorScreenshotTool,
    AnchorWebTaskToolKit,
    SimpleAnchorWebTaskTool,
    session_options,
)
from langchain_anchorbrowser.AnchorBaseTool import AnchorClient
from langchain_anchorbrowser.sessions import end_session, start_session
from tests.fake_anchor_api import PROXY, SESSION_ID, AnchorAPITestCase
from tests.fake_anchor_api import RECOMMENDED_SESSION as RECOMMENDED

JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00"


class TestSessionOptions(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ANCHORBROWSER_SESSION_PRESET", None)
        os.environ.pop("ANCHORBROWSER_SESSION_OPTIONS", None)

    def test_default_is_the_recommended_configuration(self):
        self.assertEqual(session_options(), RECOMMENDED)

    def test_stealth_starter_is_the_recommended_configuration_without_extra_stealth(self):
        expected = {"session": RECOMMENDED["session"], "browser": dict(RECOMMENDED["browser"])}
        del expected["browser"]["extra_stealth"]

        self.assertEqual(session_options("stealth-starter"), expected)

    def test_mac_runs_on_mac_hardware_behind_the_proxy(self):
        self.assertEqual(session_options("mac"), {
            "session": {"hardware": "mac", "proxy": PROXY},
            "browser": {
                "extra_stealth": {"active": True},
                "captcha_solver": {"active": True},
                "viewport": {"width": 1920, "height": 1080},
            },
        })

    def test_basic_sends_no_options(self):
        self.assertEqual(session_options("basic"), {})

    def test_preset_comes_from_the_environment(self):
        os.environ["ANCHORBROWSER_SESSION_PRESET"] = " basic "

        self.assertEqual(session_options(), {})
        self.assertEqual(session_options("stealth"), RECOMMENDED, "an explicit preset wins over the environment")
        self.assertEqual(session_options(" stealth "), RECOMMENDED)

    def test_an_override_replaces_one_option_and_keeps_the_rest(self):
        proxy = {"active": True, "type": "anchor_proxy", "country_code": "de"}

        options = session_options(options={"session": {"proxy": proxy}, "browser": {"headless": {"active": True}}})

        self.assertEqual(options["session"], {"proxy": proxy})
        self.assertEqual(options["browser"], {**RECOMMENDED["browser"], "headless": {"active": True}})

    def test_options_come_from_the_environment_and_the_argument_wins(self):
        os.environ["ANCHORBROWSER_SESSION_OPTIONS"] = (
            '{"session": {"timeout": {"idle_timeout": 30}}, "browser": {"viewport": {"width": 800, "height": 600}}}'
        )

        options = session_options(options={"browser": {"viewport": {"width": 1280, "height": 720}}})

        self.assertEqual(options["session"], {"proxy": PROXY, "timeout": {"idle_timeout": 30}})
        self.assertEqual(options["browser"]["viewport"], {"width": 1280, "height": 720})
        self.assertEqual(options["browser"]["extra_stealth"], {"active": True})

    def test_identities_and_integrations_pass_through(self):
        options = session_options("basic", {"identities": [{"id": "identity-1"}], "integrations": [{"id": "1p"}]})

        self.assertEqual(options, {"identities": [{"id": "identity-1"}], "integrations": [{"id": "1p"}]})

    def test_the_result_is_a_copy(self):
        override = {"session": {"timeout": {"idle_timeout": 30}}}
        options = session_options(options=override)
        options["browser"]["extra_stealth"]["active"] = False
        options["session"]["proxy"]["country_code"] = "de"
        options["session"]["timeout"]["idle_timeout"] = 1

        self.assertEqual(session_options(), RECOMMENDED)
        self.assertEqual(override, {"session": {"timeout": {"idle_timeout": 30}}})

    def test_presets_do_not_share_their_options(self):
        proxies = [preset["session"]["proxy"] for name, preset in SESSION_PRESETS.items() if name != "basic"]

        self.assertEqual(proxies, [PROXY, PROXY, PROXY])
        self.assertEqual(len({id(proxy) for proxy in proxies}), 3)
        self.assertIsNot(SESSION_PRESETS["stealth"]["browser"], SESSION_PRESETS["stealth-starter"]["browser"])

    def test_unknown_preset_names_the_presets(self):
        with self.assertRaisesRegex(ValueError, "stealth, stealth-starter, mac, basic"):
            session_options("fast")

    def test_unknown_preset_in_the_environment_is_an_error(self):
        os.environ["ANCHORBROWSER_SESSION_PRESET"] = "fast"

        with self.assertRaisesRegex(ValueError, "'fast'"):
            session_options()

    def test_invalid_json_in_the_environment_is_an_error(self):
        os.environ["ANCHORBROWSER_SESSION_OPTIONS"] = "{not json"

        with self.assertRaisesRegex(ValueError, "ANCHORBROWSER_SESSION_OPTIONS is not valid JSON"):
            session_options()

    def test_options_must_be_session_and_browser_objects(self):
        for bad, problem in (({"proxy": PROXY}, "unknown keys"),
                             ({"session": "mac"}, "must be an object"),
                             (["session"], "must be an object"),
                             ([], "must be an object"),
                             ("", "must be an object")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, problem):
                session_options(options=bad)

    def test_options_in_the_environment_must_be_an_object(self):
        os.environ["ANCHORBROWSER_SESSION_OPTIONS"] = "[]"

        with self.assertRaisesRegex(ValueError, "ANCHORBROWSER_SESSION_OPTIONS must be an object"):
            session_options()


class TestToolsOpenSessionsFromAPreset(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.api.route("POST", "/v1/tools/screenshot", body=JPEG, content_type="image/jpeg")
        self.api.route_json("POST", "/v1/tools/perform-web-task", {"data": {"result": "done"}})

    def test_screenshot_opens_its_session_with_the_recommended_configuration(self):
        AnchorScreenshotTool().invoke({"url": "https://example.com"})

        self.assertEqual(self.session_request(), RECOMMENDED)

    def test_web_task_opens_its_session_with_the_recommended_configuration(self):
        SimpleAnchorWebTaskTool().invoke({"prompt": "Read the heading", "url": "https://example.com"})

        self.assertEqual(self.session_request(), RECOMMENDED)

    def test_a_tool_takes_a_preset_and_options(self):
        tool = SimpleAnchorWebTaskTool(
            session_preset="stealth-starter", session_options={"session": {"timeout": {"max_duration": 10}}})

        tool.invoke({"prompt": "Read the heading", "url": "https://example.com"})

        request = self.session_request()
        self.assertEqual(request["session"], {"proxy": PROXY, "timeout": {"max_duration": 10}})
        self.assertNotIn("extra_stealth", request["browser"])

    def test_basic_preset_sends_an_empty_request(self):
        AnchorScreenshotTool(session_preset="basic").invoke({"url": "https://example.com"})

        self.assertEqual(self.session_request(), {})

    def test_preset_from_the_environment_applies_to_tools(self):
        os.environ["ANCHORBROWSER_SESSION_PRESET"] = "mac"

        AnchorScreenshotTool().invoke({"url": "https://example.com"})

        self.assertEqual(self.session_request()["session"]["hardware"], "mac")

    def test_toolkit_passes_the_session_settings_to_its_tools(self):
        tools = AnchorWebTaskToolKit(
            session_preset="basic", session_options={"session": {"timeout": {"max_duration": 10}}}).get_tools()

        for tool in tools:
            tool.invoke({"prompt": "Read the heading", "url": "https://example.com"})

        self.assertEqual([self.session_request(i) for i in range(3)],
                         [{"session": {"timeout": {"max_duration": 10}}}] * 3)

    def test_session_refused_for_the_plan_raises_and_points_to_the_presets(self):
        self.api.route_json("POST", "/v1/sessions", {"error": "Extra stealth is not part of your plan"}, status=403)

        with self.assertLogs("langchain_anchorbrowser", level="WARNING") as logs, \
                self.assertRaises(PermissionDeniedError) as refused:
            AnchorScreenshotTool().invoke({"url": "https://example.com"})

        hint = ("set session_preset or ANCHORBROWSER_SESSION_PRESET to stealth-starter (Starter and Team plans) "
                "or basic (Free plan)")
        self.assertIn(hint, "\n".join(logs.output))
        if sys.version_info >= (3, 11):
            self.assertIn(hint, "\n".join(refused.exception.__notes__))
        self.assertEqual(self.api.calls("POST", "/v1/tools/screenshot"), [])
        self.assertEqual(self.api.calls("DELETE", f"/v1/sessions/{SESSION_ID}"), [])

    def test_other_refusals_raise_without_the_plan_hint(self):
        for status, error in ((400, BadRequestError), (500, InternalServerError)):
            self.api.route_json("POST", "/v1/sessions", {"error": {"code": status, "message": "no"}}, status=status)

            with self.subTest(status=status), self.assertNoLogs("langchain_anchorbrowser", level=logging.WARNING), \
                    self.assertRaises(error):
                AnchorScreenshotTool().invoke({"url": "https://example.com"})


class TestWebTaskToolsDescribeTheirSession(AnchorAPITestCase):
    ALL = "goes through Anchor's proxy, solves CAPTCHAs and runs a browser build made to avoid bot detection, so use"

    def test_default_description_names_the_protections_of_the_default_session(self):
        for tool in AnchorWebTaskToolKit().get_tools():
            with self.subTest(tool=tool.name):
                self.assertIn(self.ALL, tool.description)

    def test_description_follows_the_session_settings_of_the_tool(self):
        starter = SimpleAnchorWebTaskTool(session_preset="stealth-starter").description
        no_proxy = SimpleAnchorWebTaskTool(session_options={"session": {"proxy": {"active": False}}}).description

        self.assertIn("The browser goes through Anchor's proxy and solves CAPTCHAs, so use", starter)
        self.assertIn("The browser solves CAPTCHAs and runs a browser build made to avoid bot detection, so", no_proxy)
        for tool in AnchorWebTaskToolKit(session_preset="basic").get_tools():
            with self.subTest(tool=tool.name):
                self.assertNotIn("bot check", tool.description)

    def test_description_follows_the_preset_in_the_environment(self):
        os.environ["ANCHORBROWSER_SESSION_PRESET"] = "basic"

        self.assertNotIn("bot check", SimpleAnchorWebTaskTool().description)

    def test_a_description_of_your_own_is_kept(self):
        self.assertEqual(SimpleAnchorWebTaskTool(description="Browse the shop").description, "Browse the shop")

    def test_session_settings_are_checked_when_a_tool_is_built(self):
        for tool in (SimpleAnchorWebTaskTool, AnchorScreenshotTool):
            with self.subTest(tool=tool.__name__):
                with self.assertRaisesRegex(ValueError, "Unknown Anchor session preset"):
                    tool(session_preset="fast")
                with self.assertRaisesRegex(ValueError, "unknown keys"):
                    tool(session_options={"proxy": {"active": True}})


class TestSessionHelpers(AnchorAPITestCase):
    def setUp(self):
        super().setUp()
        self.client = AnchorClient().initialize()[1]

    def test_start_session_needs_a_session_id_in_the_answer(self):
        self.api.route_json("POST", "/v1/sessions", {"data": {"cdp_url": "wss://connect.anchorbrowser.io"}})

        with self.assertRaisesRegex(RuntimeError, "returned no session id"):
            start_session(self.client)

    def test_end_session_says_whether_the_session_was_closed(self):
        self.assertTrue(end_session(self.client, SESSION_ID))

        self.api.route_json("DELETE", f"/v1/sessions/{SESSION_ID}", {"error": {"code": 500}}, status=500)
        with self.assertLogs("langchain_anchorbrowser", level="WARNING"):
            self.assertFalse(end_session(self.client, SESSION_ID))

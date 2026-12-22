"""
Tutorial demo for Anchor Browser tools with LangChain 1.3 or later.

Requirements:
    pip install "langchain-anchorbrowser[langgraph]" langchain langchain-openai

Environment variables:
    ANCHORBROWSER_API_KEY         - your Anchor Browser API key
    OPENAI_API_KEY                - your OpenAI API key (prompted for if missing)
    ANCHORBROWSER_SESSION_PRESET  - optional: the default session needs Anchor's Growth plan. Set
                                    stealth-starter on the Starter or Team plan, basic on the Free plan
"""

import base64
import getpass
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from langchain.agents import create_agent

from langchain_anchorbrowser import AnchorContentTool, AnchorScreenshotTool, AnchorWebTaskToolKit
from langchain_anchorbrowser.middleware import AnchorBrowserMiddleware

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

content_tool = AnchorContentTool()
screenshot_tool = AnchorScreenshotTool()
simple_web_task_tool, standard_web_task_tool, advanced_web_task_tool = AnchorWebTaskToolKit().get_tools()

print("=== Anchor Browser Tools Demo ===\n")

print("Example 1: Direct tool usage")
print("-" * 40)

print("1. Taking a screenshot...")
encoded = screenshot_tool.invoke({"url": "https://www.example.com", "width": 1280, "height": 720})
image = base64.b64decode(encoded)
print(f"Screenshot: {len(image)} bytes of image data")

print("\n2. Getting webpage HTML...")
html = content_tool.invoke({"url": "https://www.example.com"})
print(f"Content result: {html[:100]}...")

print("\n3. Performing web task...")
web_task_result = simple_web_task_tool.invoke({
    "prompt": "What is the title of the first book on this page?",
    "url": "https://books.toscrape.com",
})
print(f"Web task result: {web_task_result[:500]}")

print("\n" + "=" * 50 + "\n")

print("Example 2: An agent with its own browser")
print("-" * 40)

# The middleware opens one browser session for each run of the agent and closes it at the end.
# Every anchor_browser_task call of a run continues in that browser.
agent = create_agent(
    "openai:gpt-6-luna",
    tools=[content_tool],
    middleware=[AnchorBrowserMiddleware()],
    system_prompt=(
        "You are a helpful assistant that can interact with web pages using Anchor Browser. Tools:\n"
        "1. anchor_browser_task - give the browser a task in plain language. It keeps its tabs between tasks\n"
        "2. anchor_browser_pages - list the tabs that are open in the browser\n"
        "3. anchor_content_tool - get the rendered HTML of one public page. It does not share the browser's "
        "cookies or logins\n"
        "Choose the appropriate tool based on the user's request."
    ),
)

test_prompts = [
    "Which book in the Travel category of https://books.toscrape.com is the cheapest?",
    "What is the main heading on https://example.com?",
]

for i, test_prompt in enumerate(test_prompts, 1):
    print(f"\nTest {i}: {test_prompt}")
    print("-" * 30)
    result = agent.invoke({"messages": [{"role": "user", "content": test_prompt}]})
    output = result["messages"][-1].text
    if len(output) > 500:
        output = output[:500] + "..."
    print(f"Result: {output}")

print("\n" + "=" * 50 + "\n")

print("Example 3: Tool chaining")
print("-" * 40)

print("Chaining: Get content -> Perform task")
html = content_tool.invoke({"url": "https://www.example.com"})
print(f"Fetched content:\n{html[:200]}...")

task_result = simple_web_task_tool.invoke({
    "prompt": f"Based on this HTML: {html[:500]}... summarize what this webpage is about"
})
print(f"Chained result: {task_result[:500]}")

print("\n=== Demo Complete ===")

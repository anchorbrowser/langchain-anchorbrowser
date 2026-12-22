"""
A LangChain agent with an Anchor browser.

AnchorBrowserMiddleware opens one cloud browser when the agent starts and closes it when
the agent finishes. The agent works through a catalog step by step in that browser and
answers with structured data. The script prints a live view link, so you can watch.

Requirements:
    pip install "langchain-anchorbrowser[langgraph]" langchain langchain-openai

Environment variables:
    ANCHORBROWSER_API_KEY         - your Anchor Browser API key
    OPENAI_API_KEY                - your OpenAI API key
    ANCHOR_EXAMPLE_MODEL          - optional: a LangChain model id to use in place of openai:gpt-6-luna
    ANCHORBROWSER_SESSION_PRESET  - optional: the default session needs Anchor's Growth plan. Set
                                    stealth-starter on the Starter or Team plan, basic on the Free plan
"""

import os
import sys

from langchain.agents import create_agent
from pydantic import BaseModel, Field

from langchain_anchorbrowser.middleware import AnchorBrowserMiddleware

MODEL = os.environ.get("ANCHOR_EXAMPLE_MODEL", "openai:gpt-6-luna")
QUESTION = "Which three books in the Travel category of https://books.toscrape.com are the cheapest?"


class Book(BaseModel):
    title: str
    price: str = Field(description="The price as the site shows it, with the currency sign")


class CheapestBooks(BaseModel):
    books: list[Book] = Field(description="The cheapest books, cheapest first")


def main() -> None:
    # The session starts with Anchor's recommended configuration for sites that block automation:
    # proxy, CAPTCHA solving and extra stealth. Pass session_preset or session_options to change it.
    # max_steps limits the steps, and the cost, of each browser task.
    browser = AnchorBrowserMiddleware(max_steps=25)
    agent = create_agent(
        MODEL,
        middleware=[browser],
        response_format=CheapestBooks,
        system_prompt=(
            "You answer questions by using a real browser. Give the browser one clear task at a time and build "
            "on what the last task found. The browser keeps its tabs between tasks."
        ),
    )

    answer, session = None, {}
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": QUESTION}]}, stream_mode="updates"):
            for change in update.values():
                if not change:
                    continue
                if "anchor_session_id" in change:
                    session = change
                if change.get("anchor_live_view_url"):
                    print(f"Watch the browser: {change['anchor_live_view_url']}\n")
                for message in change.get("messages", []):
                    for tool_call in getattr(message, "tool_calls", []):
                        print(f"-> {tool_call['name']} {tool_call['args']}")
                    if message.type == "tool":
                        print(f"<- {message.text[:300]}\n")
                answer = change.get("structured_response", answer)
    finally:
        # The middleware closes the session after the agent's last step. This covers a run that stops before it.
        browser.toolkit.close_session(session)

    if answer is None:
        sys.exit("The agent finished without an answer.")
    for book in answer.books:
        print(f"{book.price:>8}  {book.title}")


if __name__ == "__main__":
    needed = ["ANCHORBROWSER_API_KEY"] + (["OPENAI_API_KEY"] if MODEL.startswith("openai:") else [])
    missing = [name for name in needed if not os.environ.get(name)]
    if missing:
        sys.exit(f"Set {' and '.join(missing)} before running this example.")
    main()

"""
A LangGraph agent that shares one Anchor browser with a person.

The graph opens a browser session in its first node and keeps the session in its state. When the
site asks for a sign-in, the agent pauses the graph and hands the live browser to you. You sign in
yourself, the graph resumes in the same browser, and the agent reads what the site shows to
signed-in visitors.

The demo site is https://quotes.toscrape.com. Its sign-in accepts any username and password.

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

from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from langchain_anchorbrowser.langgraph import AnchorBrowserState, AnchorBrowserToolKit

MODEL = os.environ.get("ANCHOR_EXAMPLE_MODEL", "openai:gpt-6-luna")
QUESTION = (
    "Open https://quotes.toscrape.com/login and ask me to sign in there. Signed-in visitors see a Goodreads link "
    "next to each author. Then tell me the Goodreads link of the first quote's author."
)
SYSTEM = (
    "You work in a real browser that a person can also see and use. Give the browser one clear task at a time. "
    "Never type a password yourself: when a page needs a sign-in, call anchor_request_human_help and ask the person "
    "to sign in. After they answer, go on in the same browser."
)

browser = AnchorBrowserToolKit(
    human_takeover=True,
    max_steps=25,
    # A person needs time: keep the session through 15 idle minutes, not the default 5.
    session_options={"session": {"timeout": {"idle_timeout": 15, "max_duration": 30}}},
)


def build_graph():
    tools = browser.get_tools()
    model = init_chat_model(MODEL).bind_tools(tools)

    def agent(state: AnchorBrowserState):
        return {"messages": [model.invoke([{"role": "system", "content": SYSTEM}, *state["messages"]])]}

    # The session keys are the graph's own: callers send and get back messages only.
    builder = StateGraph(AnchorBrowserState, input_schema=MessagesState, output_schema=MessagesState)
    builder.add_node("open_browser", browser.open_session)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("close_browser", browser.close_session)
    builder.add_edge(START, "open_browser")
    builder.add_edge("open_browser", "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "close_browser"})
    builder.add_edge("tools", "agent")
    builder.add_edge("close_browser", END)
    # The checkpointer is what lets the graph stop for a person and continue later.
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": "quotes"}}
    step = {"messages": [{"role": "user", "content": QUESTION}]}

    try:
        while True:
            result = graph.invoke(step, config)
            waiting = result.get("__interrupt__")
            if not waiting:
                break
            takeover = waiting[0].value
            print(f"\nThe agent asks: {takeover['request']}")
            print(f"Open the live browser: {takeover['live_view_url']}")
            reply = input("Type your reply when you are done: ").strip()
            step = Command(resume=reply or "Done.")
        print(f"\n{result['messages'][-1].text}")
    finally:
        # The graph closes the session in its last node. This covers a run that stops before that node.
        browser.close_session(graph.get_state(config).values)


if __name__ == "__main__":
    needed = ["ANCHORBROWSER_API_KEY"] + (["OPENAI_API_KEY"] if MODEL.startswith("openai:") else [])
    missing = [name for name in needed if not os.environ.get(name)]
    if missing:
        sys.exit(f"Set {' and '.join(missing)} before running this example.")
    main()

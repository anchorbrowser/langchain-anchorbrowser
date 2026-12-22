# LangChain Anchor Browser Integration

LangChain tools, LangGraph nodes and agent middleware for [Anchor Browser](https://anchorbrowser.io), a cloud browser service for AI agents. By default a session starts with Anchor's proxy, CAPTCHA solving and extra stealth, for sites that block automated browsers.

Requires **Python ≥ 3.10**, **langchain-core ≥ 1.0** and **anchorbrowser ≥ 1.0**. The shared browser session for agents and graphs also needs **langgraph ≥ 1.2**, and **langchain ≥ 1.3** when you use it with `create_agent`.

## Features

- **One browser for the whole run** – middleware for `create_agent` and nodes for LangGraph open a session and keep it in the graph state. Each tool call continues where the last one stopped, and the session closes when the run finishes
- **Human takeover** – the agent can pause the graph and hand the live browser to a person for a sign-in or an approval, then go on in the same browser
- **Sessions for protected sites** – by default a session uses Anchor's recommended configuration for sites that block automation. Presets cover every plan
- **Content Extraction** – fetch the fully rendered HTML of any URL
- **Screenshot Capture** – take a screenshot of any URL, returned as a base64-encoded image
- **AI Web Tasks** – perform intelligent web tasks using the Anchor AI agent (simple, standard, and advanced modes)
- **Task Management** – create, deploy, run, and inspect reusable browser automation tasks

## Installation

```bash
pip install langchain-anchorbrowser
```

For agents and graphs, add the `langgraph` extra, `langchain` and a model provider package, e.g.:

```bash
pip install "langchain-anchorbrowser[langgraph]" langchain langchain-openai
```

To install the `main` branch of this repository instead of the release on PyPI:

```bash
pip install "langchain-anchorbrowser[langgraph] @ git+https://github.com/anchorbrowser/langchain-anchorbrowser.git" langchain langchain-openai
```

## Quick Start

### 1. Set your API key

```bash
export ANCHORBROWSER_API_KEY="your_api_key_here"
```

No key yet? [Sign up at anchorbrowser.io](https://anchorbrowser.io).

The default session needs Anchor's Growth plan. On the Starter or Team plan, also run `export ANCHORBROWSER_SESSION_PRESET=stealth-starter`. On the Free plan, run `export ANCHORBROWSER_SESSION_PRESET=basic`. [Session configuration](#session-configuration) has the details.

The agent and graph steps below also need a model key, for example `OPENAI_API_KEY`.

### 2. Give a LangChain agent a browser

```python
from langchain.agents import create_agent
from langchain_anchorbrowser.middleware import AnchorBrowserMiddleware

agent = create_agent(
    "openai:gpt-6-luna",
    middleware=[AnchorBrowserMiddleware()],
    system_prompt="You answer questions by using a real browser. Give the browser one clear task at a time.",
)

question = "Which book in the Travel category of https://books.toscrape.com is the cheapest?"
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
print(result["messages"][-1].text)
```

`AnchorBrowserMiddleware` opens a browser session before the agent's first step and closes it after the last one. It gives the agent two tools:

- `anchor_browser_task` gives the browser a task in plain language. Anchor's browser agent opens pages, clicks, types and reads, then returns the result.
- `anchor_browser_pages` lists the open tabs with their titles and URLs.

Every call acts in the same browser, so a task builds on the tabs, cookies and logins of the tasks before it.

See `examples/agent_example.py` for a complete script with streaming, a live view link and structured output.

### 3. Use the browser in a LangGraph graph

`AnchorBrowserToolKit` has the same tools, and two nodes that open and close the session:

```python
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_anchorbrowser.langgraph import AnchorBrowserState, AnchorBrowserToolKit


def build(browser: AnchorBrowserToolKit) -> StateGraph:
    tools = browser.get_tools()
    model = init_chat_model("openai:gpt-6-luna").bind_tools(tools)

    def agent(state: AnchorBrowserState):
        return {"messages": [model.invoke(state["messages"])]}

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
    return builder


graph = build(AnchorBrowserToolKit()).compile()

question = "Which book in the Travel category of https://books.toscrape.com is the cheapest?"
result = graph.invoke({"messages": [{"role": "user", "content": question}]})
print(result["messages"][-1].text)
```

`open_session` starts the session and writes `anchor_session_id` and `anchor_live_view_url` to the graph state. The tools read the session from the state, so it is not an argument of any tool and it does not appear in a tool result. `close_session` ends the session and clears both keys.

`AnchorBrowserState` is LangGraph's `MessagesState` with those two keys. `input_schema` and `output_schema` keep the keys inside the graph: a caller cannot set them, and `invoke` returns the messages only.

To use your own state class, add the two keys to it. Without them LangGraph drops what `open_session` writes, and the tools find no session:

```python
from langgraph.graph import MessagesState
from typing_extensions import NotRequired


class State(MessagesState):
    anchor_session_id: NotRequired[str | None]
    anchor_live_view_url: NotRequired[str | None]
```

### 4. Hand the browser to a person

Pass `human_takeover=True` and compile the graph with a checkpointer. The agent gets a third tool, `anchor_request_human_help`. When the agent calls it, the graph pauses with LangGraph's `interrupt`. The interrupt carries the agent's request and the live view link of the session:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

browser = AnchorBrowserToolKit(
    human_takeover=True,
    # Give the person time: the defaults are 5 idle minutes and 20 minutes in total.
    session_options={"session": {"timeout": {"idle_timeout": 15, "max_duration": 30}}},
)
# `build` is the function from step 3.
graph = build(browser).compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}

question = (
    "Open https://quotes.toscrape.com/login and ask me to sign in there. Signed-in visitors see a Goodreads "
    "link next to each author. Then tell me the Goodreads link of the first quote's author."
)
result = graph.invoke({"messages": [{"role": "user", "content": question}]}, config)
while "__interrupt__" in result:
    takeover = result["__interrupt__"][0].value
    # {"type": "anchor_browser_takeover", "request": "Please sign in ...", "live_view_url": "https://live.anchorbrowser.io/..."}
    print(takeover["request"])
    print(takeover["live_view_url"])
    # The person acts in the live browser, then answers. The answer resumes the graph.
    result = graph.invoke(Command(resume=input("Your reply: ")), config)
print(result["messages"][-1].text)
```

The session stays open while the graph waits, and the run continues in the same browser. See `examples/langgraph_example.py` for this flow on a demo site.

With `create_agent`, use `AnchorBrowserMiddleware(human_takeover=True)` and pass a checkpointer to the agent.

- A paused run can only continue from a checkpoint. Without a checkpointer and a `thread_id`, the tool raises an error and does not pause. A subgraph compiled with `checkpointer=False` cannot continue either, so keep the tools out of such a subgraph.
- A request for a person has to be the only tool call of its turn. If the model sends it next to other calls, the tool refuses and tells the model to ask again on its own. A browser task that shares the turn then runs once, not again when the graph resumes.
- Give a tool of your own that calls `interrupt` the same rule. When a graph resumes, LangGraph's `ToolNode` runs every tool call of the paused turn again, so a browser task in that turn would run a second time. `create_agent` runs each tool call on its own and is not affected.

### 5. Call the tools directly

```python
import base64

from langchain_anchorbrowser import AnchorContentTool, AnchorScreenshotTool, SimpleAnchorWebTaskTool

# Fetch the rendered HTML of a page
html = AnchorContentTool().invoke({"url": "https://example.com"})
print(html[:300])

# Take a screenshot (returns the image as a base64 string)
encoded = AnchorScreenshotTool().invoke({
    "url": "https://example.com",
    "width": 1280,
    "height": 720,
})
image = base64.b64decode(encoded)
extension = "png" if image.startswith(b"\x89PNG") else "jpg"
with open(f"screenshot.{extension}", "wb") as f:
    f.write(image)

# Perform an AI-driven web task
result = SimpleAnchorWebTaskTool().invoke({
    "prompt": "What is the main headline on example.com?",
    "url": "https://example.com",
})
print(result)
```

These tools also work as the `tools` of an agent. The screenshot tool is intended for direct use: its base64 output is large and not useful as text in a model's context.

## Session configuration

The screenshot tool, the web task tools, `AnchorBrowserToolKit` and `AnchorBrowserMiddleware` start their browser session from a preset:

| Preset | What the session gets | Anchor plan |
|--------|-----------------------|-------------|
| `stealth` (default) | Anchor's [recommended configuration](https://docs.anchorbrowser.io/essentials/stealth#recommended-configuration) for sites that block automation: the Anchor proxy with a US address, CAPTCHA solving and extra stealth, with the HTTP cache on and ad and popup blocking off | Growth and above |
| `stealth-starter` | The same without extra stealth | Starter and Team |
| `mac` | Chrome on a Mac in Anchor's fleet with the proxy, CAPTCHA solving and a 1920 by 1080 window, for sites that still block the cloud browser | Up to 5 Mac sessions at a time per project by default. The proxy and CAPTCHA solving need the Starter plan or higher |
| `basic` | No options | Any plan |

Anchor answers `403` when a session asks for an option that is not on the account's plan. The tools then log which presets fit the other plans.

Costs: the `stealth`, `stealth-starter` and `mac` presets send traffic through the Anchor proxy, which is billed per GB. A browser task is billed per AI step, so set `max_steps` to limit what one task can cost. A session is billed until it ends. See [Pricing](https://docs.anchorbrowser.io/pricing).

Choose the preset for one tool, toolkit or middleware, or for the whole process:

```python
SimpleAnchorWebTaskTool(session_preset="stealth-starter")
AnchorBrowserToolKit(session_preset="mac")
AnchorBrowserMiddleware(session_preset="basic")
```

```bash
export ANCHORBROWSER_SESSION_PRESET=stealth-starter
```

`session_options` changes single options of the preset. It takes the `session`, `browser`, `identities` and `integrations` fields of [Start Browser Session](https://docs.anchorbrowser.io/api-reference/browser-sessions/start-browser-session). Inside `session` and `browser`, an option you pass replaces that whole option, for example all of `proxy` or all of `timeout`, and the other options stay:

```python
AnchorBrowserToolKit(session_options={
    "session": {"proxy": {"active": True, "type": "anchor_proxy", "country_code": "de"}},
    "browser": {"profile": {"name": "my-agent", "persist": True}},
})
```

```bash
export ANCHORBROWSER_SESSION_OPTIONS='{"session": {"timeout": {"max_duration": 30}}}'
```

The preset is the `session_preset` argument, else `ANCHORBROWSER_SESSION_PRESET`, else `stealth`. On top of it come `ANCHORBROWSER_SESSION_OPTIONS`, then the `session_options` argument. `langchain_anchorbrowser.session_options()` returns the options a preset resolves to.

## Available Tools

Tools that share the browser session of a run, from `langchain_anchorbrowser.langgraph`:

| Tool | Name the model sees | Description |
|------|---------------------|-------------|
| `AnchorBrowserTaskTool` | `anchor_browser_task` | Run a task in plain language in the session. Returns the task's `status` and `result` as JSON |
| `AnchorBrowserPagesTool` | `anchor_browser_pages` | List the open tabs (title and URL) |
| `AnchorHumanTakeoverTool` | `anchor_request_human_help` | Pause the graph and hand the browser to a person. Only with `human_takeover=True` |

`AnchorBrowserToolKit(max_steps=..., task_options={...})` sets a step limit and other arguments of the SDK's `tools.perform_web_task`, such as `model` or `output_schema`, for every task. `AnchorBrowserMiddleware` takes the same arguments.

A session runs one task at a time. When the model asks for several tasks in one turn, the first one runs, and the tool asks the model to send the others in its next turns.

Tools that work on their own. Each call of a web task or screenshot tool opens its own session and closes it:

| Tool | Description |
|------|-------------|
| `AnchorContentTool` | Fetch the fully rendered HTML of a URL |
| `AnchorScreenshotTool` | Take a screenshot of a URL (base64-encoded PNG or JPEG) |
| `SimpleAnchorWebTaskTool` | Run an AI browser task (prompt + start URL) |
| `StandardAnchorWebTaskTool` | Same, with explicit agent/provider/model selection |
| `AdvancedAnchorWebTaskTool` | Same, with a structured output schema |
| `AnchorTaskCreateTool` | Create a reusable automation task |
| `AnchorTaskListTool` | List your tasks |
| `AnchorTaskDeployTool` | Deploy a new version of a task |
| `AnchorTaskRunTool` | Execute a task |
| `AnchorTaskListExecutionsTool` | List past executions of a task |
| `AnchorTaskDeleteTool` | Delete a task |

`AnchorContentTool` returns text. Binary downloads such as PDFs are not supported.

The task tools return the API's JSON response body unchanged, except `AnchorTaskDeleteTool`, which returns `{"success": true, "task_id": "..."}`.

Toolkit helpers that bundle related tools:

- `AnchorBrowserToolKit` (from `langchain_anchorbrowser.langgraph`) – The shared-session tools and the nodes that open and close the session
- `AnchorWebTaskToolKit` – Simple + Standard + Advanced web task tools
- `AnchorTaskToolKit` – All task management tools

### Browser sessions and logging

The screenshot and web task tools create a browser session for each call and delete it when the call finishes, including when it fails. The content tool does not need a session.

With `AnchorBrowserToolKit` or `AnchorBrowserMiddleware`, one session serves the whole run:

- The session opens when the run starts and closes when the run finishes. A run that stops on an error does not reach `close_session`, and the session then stays open, and is billed, until it times out. To close it yourself, call `close_session` in a `finally` block with the session keys of the run. `examples/langgraph_example.py` takes them from `graph.get_state(config).values`, which needs a checkpointer. `examples/agent_example.py` takes them from the stream and calls `middleware.toolkit.close_session(...)`.
- A cloud session ends after 5 idle minutes or 20 minutes in total, a Mac session after 20 idle minutes or 60 minutes, unless you set `session.timeout`. A tool call in a session that has ended tells the model so.
- The session id and the live view link are kept in the graph state, under `anchor_session_id` and `anchor_live_view_url`. They are not part of the messages, so they stay out of the model's context.
- The live view link opens the browser to whoever has it. Show it only to the person who takes over.
- With `create_agent` both keys are private state: `invoke` does not return them, and `agent.get_state(config).values` does when the agent has a checkpointer. In your own `StateGraph`, `invoke` returns both keys unless the graph has an `output_schema` without them, as in step 3.
- Streams of the state carry both keys while the session is open: `stream_mode="updates"` in the update of the step that opens the session, and the modes that show the whole state, such as `"values"`, `"debug"`, `"tasks"` and `"checkpoints"`, throughout. `examples/agent_example.py` prints the live view link from the first. Tracing callbacks such as LangSmith record the state of each step, with both keys. Leave the keys out of what you forward to a browser client, and restrict access to the traces.
- When a thread runs again and its state still holds a running session, `open_session` keeps that session. That happens after a run stopped before `close_session`, or with `AnchorBrowserMiddleware(close_session=False)`, which needs a checkpointer.

The tools log to the `langchain_anchorbrowser` logger. Only session ids are logged, never connection URLs.

## Changelog

### 0.4.0

If you upgrade from 0.2.0, the changes of 0.3.0 below apply too.

- **Breaking: session presets**: `AnchorScreenshotTool` and the web task tools now open their session with Anchor's recommended configuration for sites that block automation (the `stealth` preset). Before, they sent no options. The preset needs the Growth plan. Its traffic goes through the Anchor proxy with a US address, which is billed per GB, and ad and popup blocking are off. On the Starter or Team plan set `ANCHORBROWSER_SESSION_PRESET=stealth-starter`. `ANCHORBROWSER_SESSION_PRESET=basic` restores the old sessions on any plan. `session_preset` and `session_options` set the same for one tool, and `ANCHORBROWSER_SESSION_OPTIONS` changes single options.
- **LangGraph**: `langchain_anchorbrowser.langgraph` adds `AnchorBrowserToolKit`. Its `open_session` and `close_session` nodes keep one browser session in the graph state for a run, and its tools (`anchor_browser_task`, `anchor_browser_pages`) act in that session. `AnchorBrowserState` is a ready state class. Needs `langgraph >=1.2`: `pip install "langchain-anchorbrowser[langgraph]"`.
- **Agent middleware**: `langchain_anchorbrowser.middleware.AnchorBrowserMiddleware` gives a `create_agent` agent the same session and tools. Needs `langchain >=1.3`.
- **Human takeover**: with `human_takeover=True` the agent can call `anchor_request_human_help`. The graph pauses with the live view link and resumes in the same browser.
- **Tool descriptions**: the content and web task tools tell the model which bot protections they have. `StandardAnchorWebTaskTool` lists the agents the API accepts.
- **Structured output**: `AdvancedAnchorWebTaskTool` also takes `output_schema` as a JSON string, because a model that calls tools in strict mode cannot fill in a free-form object. A schema that is not valid JSON comes back to the model as a tool error.
- **Examples**: `examples/agent_example.py` runs an agent with the middleware, streaming and structured output. `examples/langgraph_example.py` is new and runs a graph with human takeover.

### 0.3.0

- **Compatibility**: requires `langchain-core >=1.0`, `anchorbrowser >=1.0` and Python 3.10+ (drops the old `<0.4` pin that blocked modern LangChain stacks).
  - langchain-core 1.3 and later pass schema defaults to tools; earlier versions do not. Options the API defaults itself (`url` and `output_schema` on the web task tools, `agent` on the standard web task tool, `language` on the deploy tool) now default to unset, so each tool sends the same request on every langchain-core 1.x. A web task without a `url` still starts on example.com with a hint to ignore it.
- **SDK migration**: updated all tools to the anchorbrowser 1.0 SDK.
  - Session creation now uses `sessions.create_session()`.
  - Task tools now use `tasks_legacy.*` (create/list/delete/run/deploy).
  - Delete, deploy, and list-executions tools migrated from raw `httpx` calls to SDK methods.
  - `AnchorContentTool` no longer creates a browser session (the `fetch_webpage` endpoint is session-free).
- **Fixes**
  - `AnchorScreenshotTool` returns the image as a base64 string. It used to decode the image bytes as text, which corrupted them.
  - Browser sessions created by the tools are now deleted after each call. Previously they were left open.
  - The tools no longer log the full session object (which includes the CDP URL) or print the live view URL; only the session id is logged.
  - `AnchorTaskListTool` and `AnchorTaskListExecutionsTool` returned `{}`; they now return the API payload (`tasks`, `total`, `page`, `limit` and `results`, `pagination`).
  - The web task tools return the task result as a JSON string.
  - The task tools return the response body as the API sent it, instead of the SDK model with renamed keys and empty fields.
  - The first tool calls of an agent that runs tools in parallel could fail with `'NoneType' object has no attribute 'sessions'`. The shared client is now created under a lock.
- **Breaking**: `AnchorContentTool` no longer has a `format` option. The API always returned HTML, so the option had no effect; passing it is still accepted and ignored.
- **Examples**: `examples/agent_example.py`, the tutorial script and the notebook use LangChain 1.x `create_agent`.
- **Packaging**: removed the stale `requirements.lock` and `requirements-dev.lock` files and regenerated `poetry.lock`.

### 0.2.0

Initial public release.

## Testing

```bash
pip install -e ".[langgraph]" pytest langchain
pytest
```

The tests run the tools against a local fake of the Anchor API and need no API key. The LangGraph and middleware tests are skipped unless `langgraph` 1.2 or later and `langchain` 1.3 or later are installed.

With `ANCHORBROWSER_API_KEY` set, `pytest` also runs the live smoke tests in `tests/test_live_api.py`. They open real browser sessions with the default preset and run browser tasks, so they use credits. Set `ANCHORBROWSER_SESSION_PRESET` to run them on a plan below Growth.

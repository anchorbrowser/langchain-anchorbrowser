# Tests

The tests run the tools, unmodified, against a local fake of the Anchor API (`fake_anchor_api.py`) and need no API key. A scripted chat model (`scripted_model.py`) plays the model's turns.

## Run Tests

```bash
pip install -e ".[langgraph]" pytest langchain

pytest tests/                       # All tests
pytest tests/test_tools.py          # Every tool, checked by the requests it sends and what it returns
pytest tests/test_sessions.py       # Session presets, and the options the tools send when they open a session
pytest tests/test_agent.py          # Tools inside a LangChain create_agent graph
pytest tests/test_langgraph.py      # One browser session for a LangGraph run, and human takeover
pytest tests/test_middleware.py     # The same session for a create_agent agent
pytest tests/test_compat.py         # The version checks for the optional packages
pytest tests/test_live_api.py       # Live smoke tests
```

`test_langgraph.py` and `test_middleware.py` are skipped unless `langgraph` 1.2 or later and `langchain` 1.3 or later are installed.

With `ANCHORBROWSER_API_KEY` set, `pytest` also runs the live smoke tests. They call the real API: they open real browser sessions with the default preset and run browser tasks, so they use credits. Set `ANCHORBROWSER_SESSION_PRESET` to run them on a plan below Growth.

"""Middleware that gives a LangChain ``create_agent`` agent an Anchor browser for each run.

Needs LangChain 1.3 or later: ``pip install "langchain-anchorbrowser[langgraph]" langchain``.
"""

import asyncio
from typing import Annotated, Any

from typing_extensions import NotRequired

from ._compat import require
from .langgraph import AnchorBrowserToolKit

_NEEDS_LANGCHAIN = (
    "langchain_anchorbrowser.middleware needs LangChain 1.3 or later. "
    'Install it with: pip install "langchain-anchorbrowser[langgraph]" langchain'
)
# Before 1.3 create_agent runs tools in its own tool node, which does not pass the session to them.
require("langchain", (1, 3), _NEEDS_LANGCHAIN)
try:
    from langchain.agents.middleware import AgentMiddleware, AgentState
    from langchain.agents.middleware.types import PrivateStateAttr
except ImportError as e:
    raise ImportError(_NEEDS_LANGCHAIN) from e


class AnchorBrowserAgentState(AgentState):
    """Agent state with the browser session of the run.

    Both keys are private: they are checkpointed with the agent's state, they cannot be
    set from the agent's input, and they are left out of the dict that ``invoke`` returns.
    """

    anchor_session_id: NotRequired[Annotated[str | None, PrivateStateAttr]]
    anchor_live_view_url: NotRequired[Annotated[str | None, PrivateStateAttr]]


class AnchorBrowserMiddleware(AgentMiddleware):
    """Open an Anchor browser session when the agent starts and close it when the agent finishes.

    The agent gets the tools of :class:`~langchain_anchorbrowser.langgraph.AnchorBrowserToolKit`,
    and every tool call of one run acts in the same browser::

        agent = create_agent("openai:gpt-6-luna", middleware=[AnchorBrowserMiddleware()])

    The arguments are those of ``AnchorBrowserToolKit``, which is kept in ``toolkit``.

    A run that stops on an error does not reach the closing step, and the session then stays
    open until it times out. To close it, call ``toolkit.close_session`` with the state of
    the run, for example ``agent.get_state(config).values`` when the agent has a checkpointer.

    Pass ``close_session=False`` to leave the session open when a run finishes. The next run
    of the same thread then continues in that browser while the session is still running.
    Use it only with a checkpointer: without one, nothing remembers the session.
    """

    state_schema = AnchorBrowserAgentState

    def __init__(
        self,
        *,
        session_preset: str | None = None,
        session_options: dict[str, Any] | None = None,
        human_takeover: bool = False,
        max_steps: int | None = None,
        task_options: dict[str, Any] | None = None,
        close_session: bool = True,
    ) -> None:
        super().__init__()
        self.toolkit = AnchorBrowserToolKit(
            session_preset=session_preset,
            session_options=session_options,
            human_takeover=human_takeover,
            max_steps=max_steps,
            task_options=task_options,
        )
        self.tools = self.toolkit.get_tools()
        self._close_when_finished = close_session

    def before_agent(self, state: AnchorBrowserAgentState, runtime: Any) -> dict[str, Any] | None:
        return self.toolkit.open_session(state) or None

    def after_agent(self, state: AnchorBrowserAgentState, runtime: Any) -> dict[str, Any] | None:
        return self.toolkit.close_session(state) if self._close_when_finished else None

    # create_agent runs a sync hook on the event loop in an async run. The hooks make HTTP calls,
    # so the async variants move them to a thread.
    async def abefore_agent(self, state: AnchorBrowserAgentState, runtime: Any) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.before_agent, state, runtime)

    async def aafter_agent(self, state: AnchorBrowserAgentState, runtime: Any) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.after_agent, state, runtime)

import json
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import BaseModel, Field, field_validator, model_validator

from .AnchorBaseTool import AnchorBaseTool
from .sessions import describe_protection, session_options

_WEB_TASK_DESCRIPTION = (
    "Give an AI browser agent a task in plain language. It opens pages, clicks, types and fills forms in an "
    "Anchor cloud browser, then returns the result. Each call starts in a new browser."
)


class _AnchorWebTaskTool(AnchorBaseTool, BaseTool):
    """What the web task tools share: the session settings, and a description that tells the model
    which bot protections those settings turn on."""

    client_function_name: str = "perform_web_task"
    session_preset: str | None = None
    session_options: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _describe_session(self) -> "_AnchorWebTaskTool":
        protection = describe_protection(session_options(self.session_preset, self.session_options))
        if "description" not in self.model_fields_set:
            self.description += protection
        return self


class SimpleAnchorWebTaskTool(_AnchorWebTaskTool):
    name: str = "simple_anchor_web_task_tool"
    description: str = _WEB_TASK_DESCRIPTION

    class SimpleWebTaskInputSchema(BaseModel):
        prompt: str = Field(description="The task prompt to execute")
        url: str | None = Field(default=None, description="Starting URL for the task (default: https://example.com)")
    args_schema: type[BaseModel] = SimpleWebTaskInputSchema


class StandardAnchorWebTaskTool(_AnchorWebTaskTool):
    name: str = "standard_anchor_web_task_tool"
    description: str = _WEB_TASK_DESCRIPTION + " This tool also lets you choose the agent, provider and model."

    class StandardWebTaskInputSchema(BaseModel):
        prompt: str = Field(description="The task prompt to execute")
        url: str | None = Field(default=None, description="Starting URL for the task (default: https://example.com)")
        agent: str | None = Field(default=None, description="The AI agent to use: browser-use (default), openai-cua, gemini-computer-use, anthropic-cua, yutori or jev")
        provider: str | None = Field(default=None, description="The AI provider to use, for example openai, anthropic, gemini, groq or xai")
        model: str | None = Field(default=None, description="The specific model to use for task completion")

    args_schema: type[BaseModel] = StandardWebTaskInputSchema


class AdvancedAnchorWebTaskTool(_AnchorWebTaskTool):
    name: str = "advanced_anchor_web_task_tool"
    description: str = _WEB_TASK_DESCRIPTION + " This tool also takes a JSON Schema and returns the result in that shape."

    class AdvancedWebTaskInputSchema(BaseModel):
        prompt: str = Field(description="The task prompt to execute")
        url: str | None = Field(default=None, description="Starting URL for the task (default: https://example.com)")
        # A model that calls tools in strict mode cannot fill in a free-form object, so the schema is also taken as a string.
        output_schema: dict | str | None = Field(
            default=None,
            description=(
                "JSON Schema for the result, written as a JSON string, for example "
                '{"type": "object", "properties": {"title": {"type": "string"}}}. Leave it out for a plain-text result.'
            ),
        )

        @field_validator("output_schema", mode="before")
        @classmethod
        def _parse_output_schema(cls, value: Any) -> Any:
            if isinstance(value, str):
                try:
                    value = json.loads(value) if value.strip() else None
                except (json.JSONDecodeError, RecursionError) as e:
                    raise ValueError(f"output_schema is not valid JSON: {e}") from e
            if value is not None and not isinstance(value, dict):
                raise ValueError("output_schema must be a JSON object")
            # An empty schema asks for nothing, so it is left out of the request.
            return value or None

    args_schema: type[BaseModel] = AdvancedWebTaskInputSchema

class AnchorWebTaskToolKit(BaseToolkit):
    name: str = "anchor_web_task_tool_kit"
    description: str = "Perform a web task using Anchor Browser AI"
    session_preset: str | None = None
    session_options: dict[str, Any] | None = None

    def get_tools(self) -> list[BaseTool]:
        session = {"session_preset": self.session_preset, "session_options": self.session_options}
        return [
            SimpleAnchorWebTaskTool(**session),
            StandardAnchorWebTaskTool(**session),
            AdvancedAnchorWebTaskTool(**session),
        ]

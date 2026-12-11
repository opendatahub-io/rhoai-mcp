"""Entrypoint for the eval llama-stack container.

Workaround (RHAI-150296): Gemini thinking models attach a thought_signature
to every function call and reject multi-turn requests where it is missing.
llama-stack 0.4.3 rebuilds the assistant tool_calls message from streamed
chunks via OpenAIChatCompletionToolCall, whose generated pydantic models
silently drop the non-declared signature field, so turn 2 of every tool-use
loop fails with 400 "Function call is missing a thought_signature".

Fix: allow pydantic extra fields on the tool-call (and its nested function
and assistant message) models before starting llama-stack, so the signature
round-trips through model_dump(exclude_none=True) untouched.

Revisit when llama-stack adds native thought-signature handling.
"""

import os
import sys
import typing

from pydantic import BaseModel


def _allow_extra(cls) -> None:
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        return
    if cls.model_config.get("extra") == "allow":
        return
    cls.model_config["extra"] = "allow"
    cls.model_rebuild(force=True)
    print(f"llamastack-entrypoint: extra=allow on {cls.__name__}", flush=True)


def _all_basemodels(t):
    if isinstance(t, type) and issubclass(t, BaseModel):
        yield t
    else:
        for arg in typing.get_args(t):
            yield from _all_basemodels(arg)


from llama_stack_api import (  # noqa: E402
    OpenAIAssistantMessageParam,
    OpenAIChatCompletionToolCall,
)

_allow_extra(OpenAIChatCompletionToolCall)
_allow_extra(OpenAIAssistantMessageParam)
for field in ("function", "tool_calls"):
    ann = OpenAIChatCompletionToolCall.model_fields.get(field)
    ann = OpenAIAssistantMessageParam.model_fields.get(field) if ann is None else ann
    for cls in _all_basemodels(getattr(ann, "annotation", None)):
        _allow_extra(cls)

os.execvp("llama", ["llama", "stack", "run", "/config/llama-stack-run.yaml", "--port", "8321"])

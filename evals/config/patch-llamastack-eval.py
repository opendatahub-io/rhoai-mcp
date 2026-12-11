"""Patches applied to the installed llama-stack 0.4.3 in the eval image.

All patches work around llama-stack 0.4.3 gaps that surface only when the
eval stack drives multi-turn Gemini tool use through LCS (RHAI-150296).
Revisit when llama-stack is upgraded.

1. streaming.py — stash each streamed tool-call's extra_content
   ({"google": {"thought_signature": ...}}) by call id. Gemini thinking
   models attach a signature to every function call and reject later turns
   whose assistant tool_calls message omits it ("Function call is missing a
   thought_signature", 400). llama-stack's OpenAIChatCompletionToolCall
   rebuild drops the field, so every turn-2 request failed.

2. openai_compat.py — define THOUGHT_SIGNATURE_STASH and reattach stashed
   extra_content to the tool_calls of outgoing chat-completions messages
   (extra_content at tool-call top level is the wire shape Gemini accepts;
   verified by replay probe: stripped 400s, with-extras OK).

3. streaming.py — key the streamed tool-call accumulator by call id.
   Gemini's compat layer streams tool calls with index: null and complete
   arguments in a single delta, so parallel calls in one turn all collided
   on accumulator key None and their arguments concatenated
   ('{...}{...}' -> JSONDecodeError "Extra data" at tool execution).

4. streaming.py — default usage token details to zero-valued objects.
   Gemini omits prompt/completion tokens details, and llama-stack emitted
   input_tokens_details/output_tokens_details: null in the Responses
   events, which LCS's OpenAIResponseUsage model rejects.

5. llama_stack_api/openai_responses.py — add `store: bool | None = False`
   to OpenAIResponseObject. LCS's newer Responses model requires the
   field; llama-stack 0.4.3's response objects predate it.
"""

import pathlib

SITE = pathlib.Path("/usr/local/lib/python3.12/site-packages")
STREAMING = SITE / "llama_stack/providers/inline/agents/meta_reference/responses/streaming.py"
COMPAT = SITE / "llama_stack/providers/utils/inference/openai_compat.py"
LSAPI = SITE / "llama_stack_api/openai_responses.py"


def sub_once(text: str, pattern: str, replacement: str, label: str) -> str:
    assert text.count(pattern) == 1, f"pattern not unique for {label}: {pattern[:60]!r}"
    return text.replace(pattern, replacement, 1)


# --- streaming.py: signature stash + id-keyed accumulation -------------------
src = STREAMING.read_text()

pattern = "                            tool_call_dict: dict[str, Any] = tool_call.model_dump()"
replacement = (
    pattern + "\n"
    "                            _tc_extra = tool_call_dict.get('extra_content')\n"
    "                            if _tc_extra and tool_call_dict.get('id'):\n"
    "                                from llama_stack.providers.utils.inference.openai_compat"
    " import THOUGHT_SIGNATURE_STASH\n"
    "                                _prev = THOUGHT_SIGNATURE_STASH.get(tool_call_dict['id'])\n"
    "                                if isinstance(_prev, dict) and isinstance(_tc_extra, dict):\n"
    "                                    _prev.update(_tc_extra)\n"
    "                                    _tc_extra = _prev\n"
    "                                THOUGHT_SIGNATURE_STASH[tool_call_dict['id']] = _tc_extra"
)
src = sub_once(src, pattern, replacement, "signature stash")

src = sub_once(
    src,
    "response_tool_call = chat_response_tool_calls.get(tool_call.index, None)",
    "_tc_key = tool_call.id or tool_call.index; "
    "response_tool_call = chat_response_tool_calls.get(_tc_key, None)",
    "accumulation key computation",
)
src = sub_once(
    src,
    "chat_response_tool_calls[tool_call.index] = response_tool_call",
    "chat_response_tool_calls[_tc_key] = response_tool_call",
    "accumulation store",
)
src = sub_once(
    src,
    "tool_call_item_ids[tool_call.index] = tool_call_item_id",
    "tool_call_item_ids[_tc_key] = tool_call_item_id",
    "item id store",
)
src = sub_once(
    src,
    "tool_call_item_id = tool_call_item_ids[tool_call.index]",
    "tool_call_item_id = tool_call_item_ids[_tc_key]",
    "item id lookup",
)
src = sub_once(
    src,
    "for tool_call_index in sorted(chat_response_tool_calls.keys()):",
    "for tool_call_index in sorted(chat_response_tool_calls.keys(), key=str):",
    "sorted keys",
)

src = sub_once(
    src,
    "                input_tokens_details=(\n"
    "                    OpenAIResponseUsageInputTokensDetails(cached_tokens=chunk.usage.prompt_tokens_details.cached_tokens)\n"
    "                    if chunk.usage.prompt_tokens_details\n"
    "                    else None\n"
    "                ),\n"
    "                output_tokens_details=(\n"
    "                    OpenAIResponseUsageOutputTokensDetails(\n"
    "                        reasoning_tokens=chunk.usage.completion_tokens_details.reasoning_tokens\n"
    "                    )\n"
    "                    if chunk.usage.completion_tokens_details\n"
    "                    else None\n"
    "                ),",
    "                input_tokens_details=OpenAIResponseUsageInputTokensDetails(\n"
    "                    cached_tokens=chunk.usage.prompt_tokens_details.cached_tokens\n"
    "                    if chunk.usage.prompt_tokens_details\n"
    "                    else 0\n"
    "                ),\n"
    "                output_tokens_details=OpenAIResponseUsageOutputTokensDetails(\n"
    "                    reasoning_tokens=chunk.usage.completion_tokens_details.reasoning_tokens\n"
    "                    if chunk.usage.completion_tokens_details\n"
    "                    else 0\n"
    "                ),",
    "usage token details defaults",
)
STREAMING.write_text(src)
print("patched streaming.py (signature stash, id-keyed accumulation, usage detail defaults)")

# --- openai_compat.py: stash definition + reattachment -----------------------
src = COMPAT.read_text()

src = sub_once(
    src,
    "async def prepare_openai_completion_params(**params):",
    "# RHAI-150296: Gemini thought signatures (extra_content) stashed by the\n"
    "# meta_reference responses streaming loop, keyed by tool-call id, and\n"
    "# reattached to outgoing messages below (Gemini rejects turns without them).\n"
    "THOUGHT_SIGNATURE_STASH: dict = {}\n\n\n"
    "async def prepare_openai_completion_params(**params):",
    "stash definition",
)
src = sub_once(
    src,
    "    return completion_params",
    "    # RHAI-150296: reattach stashed Gemini thought signatures to tool calls\n"
    "    for _m in (completion_params.get('messages') or []):\n"
    "        if isinstance(_m, dict):\n"
    "            for _tc in (_m.get('tool_calls') or []):\n"
    "                if isinstance(_tc, dict):\n"
    "                    _sig = THOUGHT_SIGNATURE_STASH.get(_tc.get('id'))\n"
    "                    if _sig is not None:\n"
    "                        _tc.setdefault('extra_content', _sig)\n"
    "    return completion_params",
    "signature reattachment",
)
COMPAT.write_text(src)
print("patched openai_compat.py (signature stash + reattachment)")

# --- llama_stack_api/openai_responses.py: the store field --------------------
src = LSAPI.read_text()
assert "class OpenAIResponseObject(BaseModel):" in src, "OpenAIResponseObject class not found"
src = sub_once(
    src,
    "    output: Sequence[OpenAIResponseOutput]",
    "    store: bool | None = False\n"
    "    output: Sequence[OpenAIResponseOutput]",
    "store field",
)
LSAPI.write_text(src)
print("patched llama_stack_api/openai_responses.py (store field)")

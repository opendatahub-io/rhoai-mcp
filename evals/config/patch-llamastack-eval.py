"""Patches applied to the installed llama-stack 0.4.3 in the eval image.

Fixed part (keep until llama-stack natively preserves Gemini thought
signatures on replayed tool calls — RHAI-150296):

Gemini thinking models attach extra_content {"google": {"thought_signature": ...}}
to every streamed tool-call delta and reject any later turn whose assistant
tool_calls message omits it ("Function call is missing a thought_signature",
400). llama-stack 0.4.3 rebuilds that message from OpenAIChatCompletionToolCall,
whose generated pydantic models drop the field.

  - streaming.py: stash each new streamed tool-call's extra_content by call id.
  - openai_compat.py: reattach stashed extra_content to the tool_calls of the
    outgoing chat-completions messages (the wire shape Gemini accepts, verified
    by replay probe: extra_content at tool-call top level).

Diagnostic part (remove once RHAI-150296 lands):
  - openai_mixin.py: print upstream request params and error bodies.
  - streaming.py: print each new tool-call delta's keys.
"""

import pathlib

SITE = pathlib.Path("/usr/local/lib/python3.12/site-packages")
MIXIN = SITE / "llama_stack/providers/utils/inference/openai_mixin.py"
STREAMING = SITE / "llama_stack/providers/inline/agents/meta_reference/responses/streaming.py"
COMPAT = SITE / "llama_stack/providers/utils/inference/openai_compat.py"

# --- openai_mixin.py: upstream request/error diagnostics (temp) -------------
src = MIXIN.read_text()
old = "        resp = await self.client.chat.completions.create(**request_params)"
new = (
    "        import sys\n"
    "        print('UPSTREAM-REQ:', {k: str(v)[:400] for k, v in request_params.items()},"
    " file=sys.stdout, flush=True)\n"
    "        try:\n"
    "            resp = await self.client.chat.completions.create(**request_params)\n"
    "        except Exception as exc:\n"
    "            print('UPSTREAM-ERR:', type(exc).__name__,"
    " getattr(exc, 'body', None) or getattr(exc, 'message', None),"
    " file=sys.stdout, flush=True)\n"
    "            raise\n"
)
assert old in src, "openai_mixin call-site pattern not found"
src = src.replace(old, new, 1)

# RHAI-150296 (diagnostic): catch the exact payload that fails json.loads in
# the SSE stream ("Extra data: line 1 column 34"). Prepend module-level
# wrappers around openai's SSE decoders; they log the raw payload whenever a
# decoded event fails json.loads (except the normal [DONE] sentinel).
inject = (
    "# RHAI-150296 diagnostics: surface SSE payloads that fail JSON parsing\n"
    "try:\n"
    "    import importlib as _importlib\n"
    "    import json as _json\n"
    "    import pkgutil as _pkgutil\n"
    "    import sys as _sys\n"
    "    import openai as _openai\n"
    "    _found = []\n"
    "    for _m in _pkgutil.walk_packages(_openai.__path__, prefix='openai.'):\n"
    "        if 'sse' not in _m.name and 'stream' not in _m.name:\n"
    "            continue\n"
    "        try:\n"
    "            _mod = _importlib.import_module(_m.name)\n"
    "        except Exception:\n"
    "            continue\n"
    "        for _n in dir(_mod):\n"
    "            _cls = getattr(_mod, _n)\n"
    "            if not (isinstance(_cls, type) and 'SSE' in _n and hasattr(_cls, 'decode')):\n"
    "                continue\n"
    "            if getattr(_cls, '_rh150296_wrapped', False):\n"
    "                continue\n"
    "            _found.append(f'{_m.name}.{_n}')\n"
    "            _orig_decode = _cls.decode\n"
    "            def _make_wrap(_orig, _label):\n"
    "                def _wrap(self, *a, **kw):\n"
    "                    _r = _orig(self, *a, **kw)\n"
    "                    _events = _r if isinstance(_r, (list, tuple)) else [_r]\n"
    "                    for _ev in _events:\n"
    "                        if _ev is None:\n"
    "                            continue\n"
    "                        _d = getattr(_ev, 'data', None)\n"
    "                        if not isinstance(_d, (str, bytes)):\n"
    "                            _d = _ev if isinstance(_ev, (str, bytes)) else None\n"
    "                        if _d is None or b'DONE' in (_d if isinstance(_d, bytes) else _d.encode()):\n"
    "                            continue\n"
    "                        try:\n"
    "                            _json.loads(_d if isinstance(_d, str) else _d.decode('utf-8', 'replace'))\n"
    "                        except Exception:\n"
    "                            print(f'SSE-BAD-JSON[{_label}]:', repr(_d[:400]), file=_sys.stdout, flush=True)\n"
    "                    return _r\n"
    "                return _wrap\n"
    "            _cls.decode = _make_wrap(_orig_decode, _n)\n"
    "            _cls._rh150296_wrapped = True\n"
    "    print('SSE-DECODERS-WRAPPED:', _found, file=_sys.stdout, flush=True)\n"
    # Also trap json.loads itself: the Extra data error does NOT pass through
    # the SSE decoders (wrapped, zero captures), so something else parses a
    # malformed string. Log input + call stack on the exact failure.
    "    _orig_loads = _json.loads\n"
    "    def _traced_loads(*a, **kw):\n"
    "        try:\n"
    "            return _orig_loads(*a, **kw)\n"
    "        except _json.JSONDecodeError as _e:\n"
    "            if _e.msg and _e.msg.startswith('Extra data'):\n"
    "                import traceback as _tb\n"
    "                print('JSON-EXTRA-DATA input:', repr((a[0] if a else kw)[:400]), file=_sys.stdout, flush=True)\n"
    "                try:\n"
    "                    import io as _io\n"
    "                    _buf = _io.StringIO()\n"
    "                    _tb.print_stack(file=_buf)\n"
    "                    print('JSON-EXTRA-DATA stack:', _buf.getvalue()[:2500], file=_sys.stdout, flush=True)\n"
    "                except Exception as _ie:\n"
    "                    print('JSON-EXTRA-DATA stack-print failed:', _ie, file=_sys.stdout, flush=True)\n"
    "            raise\n"
    "    _json.loads = _traced_loads\n"
    "except Exception as _exc:\n"
    "    print('SSE diagnostic patch failed:', _exc, file=_sys.stdout, flush=True)\n"
    "\n"
)
assert not src.startswith("try:"), "unexpected openai_mixin.py content"
src = inject + src
MIXIN.write_text(src)
print("patched openai_mixin.py with upstream request diagnostics and SSE bad-JSON traps")

# --- streaming.py: stash signatures + delta-keys diagnostic ------------------
src = STREAMING.read_text()
old = "                            tool_call_dict: dict[str, Any] = tool_call.model_dump()"
new = (
    old + "\n"
    "                            print('TC-DELTA-KEYS:', sorted(tool_call_dict.keys()),"
    " 'FN-KEYS:', sorted((tool_call_dict.get('function') or {}).keys()))\n"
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
assert old in src, "streaming tool_call accumulation pattern not found"
src = src.replace(old, new, 1)

# RHAI-150296 (fix): key streamed tool-call accumulation by call id.
# Gemini's compat layer sends index: null and complete arguments in a
# single delta per call, so parallel tool calls in one turn all collide on
# dict key None and their arguments get concatenated
# ('{...}{...}' -> JSONDecodeError "Extra data" at tool execution).
# Sub-item ids share the same keys to stay consistent.
def sub_once(pattern: str, replacement: str, label: str) -> None:
    global src
    assert src.count(pattern) == 1, f"pattern not unique for {label}: {pattern[:60]!r}"
    src = src.replace(pattern, replacement, 1)

sub_once(
    "response_tool_call = chat_response_tool_calls.get(tool_call.index, None)",
    "_tc_key = tool_call.id or tool_call.index; "
    "response_tool_call = chat_response_tool_calls.get(_tc_key, None)",
    "accumulation key computation",
)
sub_once(
    "chat_response_tool_calls[tool_call.index] = response_tool_call",
    "chat_response_tool_calls[_tc_key] = response_tool_call",
    "accumulation store",
)
sub_once(
    "tool_call_item_ids[tool_call.index] = tool_call_item_id",
    "tool_call_item_ids[_tc_key] = tool_call_item_id",
    "item id store",
)
sub_once(
    "tool_call_item_id = tool_call_item_ids[tool_call.index]",
    "tool_call_item_id = tool_call_item_ids[_tc_key]",
    "item id lookup",
)
sub_once(
    "for tool_call_index in sorted(chat_response_tool_calls.keys()):",
    "for tool_call_index in sorted(chat_response_tool_calls.keys(), key=str):",
    "sorted keys",
)

# RHAI-150296 (fix): LCS (pydantic 2.13) rejects llama-stack's usage events —
# OpenAIResponseUsage's input_tokens_details/output_tokens_details arrive as
# null when Gemini omits the token sub-details, and LCS's model requires the
# detail objects. Emit zero-valued details instead of None.
sub_once(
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
print("patched streaming.py with signature stash, delta diagnostics, id-keyed accumulation, and usage detail defaults")

# --- openai_compat.py: stash definition + reattachment before the request ----
src = COMPAT.read_text()
old = "async def prepare_openai_completion_params(**params):"
new = (
    "# RHAI-150296: Gemini thought signatures (extra_content) stashed by the\n"
    "# meta_reference responses streaming loop, keyed by tool-call id, and\n"
    "# reattached to outgoing messages below (Gemini rejects turns without them).\n"
    "THOUGHT_SIGNATURE_STASH: dict = {}\n\n\n"
    + old
)
assert old in src, "prepare_openai_completion_params pattern not found"
src = src.replace(old, new, 1)

old = "    return completion_params"
new = (
    "    # RHAI-150296: reattach stashed Gemini thought signatures to tool calls\n"
    "    for _m in (completion_params.get('messages') or []):\n"
    "        if isinstance(_m, dict):\n"
    "            for _tc in (_m.get('tool_calls') or []):\n"
    "                if isinstance(_tc, dict):\n"
    "                    _sig = THOUGHT_SIGNATURE_STASH.get(_tc.get('id'))\n"
    "                    if _sig is not None:\n"
    "                        _tc.setdefault('extra_content', _sig)\n"
    + old
)
assert old in src, "completion_params return pattern not found"
COMPAT.write_text(src.replace(old, new, 1))
print("patched openai_compat.py with signature reattachment")

# --- llama_stack_api/openai_responses.py: add the store field ----------------
# LCS's newer OpenAIResponseObject model requires `store`; llama-stack 0.4.3's
# response objects predate the field and LCS 500s on every completed query
# ("Field required [type=missing] ... store"). Add the field with a default.
LSAPI = SITE / "llama_stack_api/openai_responses.py"
src = LSAPI.read_text()
assert "class OpenAIResponseObject(BaseModel):" in src, "OpenAIResponseObject class not found"
pattern = "    output: Sequence[OpenAIResponseOutput]"
assert src.count(pattern) == 1, "OpenAIResponseObject output anchor not unique"
src = src.replace(pattern, "    store: bool | None = False\n" + pattern, 1)
LSAPI.write_text(src)
print("patched llama_stack_api/openai_responses.py with the store field")

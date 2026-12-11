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

# RHAI-150296 (diagnostic): log anomalous SSE lines. "Extra data: line 1
# column 34 (char 33)" means the SSE decoder received a payload that is a
# complete JSON value followed by trailing data. Regular chunks are silent;
# anything unusual is printed with its raw bytes.
old = "class GeminiInferenceAdapter" if False else None  # anchor below
inject = (
    "\n"
    "# RHAI-150296 diagnostics: surface anomalous SSE lines\n"
    "try:\n"
    "    import sys as _sys\n"
    "    from openai._stream import SSEDecoder as _SSE\n"
    "    _orig_sse_decode = _SSE.decode\n"
    "    def _logged_sse_decode(self, line):\n"
    "        if line and 'chat.completion.chunk' not in line:\n"
    "            print('SSE-ODD:', repr(line[:400]), file=_sys.stdout, flush=True)\n"
    "        return _orig_sse_decode(self, line)\n"
    "    _SSE.decode = _logged_sse_decode\n"
    "    try:\n"
    "        from openai._stream import SSEBytesDecoder as _SSEB\n"
    "        _orig_sseb_decode = _SSEB.decode\n"
    "        def _logged_sseb_decode(self, buffer):\n"
    "            _r = _orig_sseb_decode(self, buffer)\n"
    "            if buffer and b'chat.completion.chunk' not in buffer:\n"
    "                print('SSE-BUF-ODD:', repr(buffer[:400]), file=_sys.stdout, flush=True)\n"
    "            return _r\n"
    "        _SSEB.decode = _logged_sseb_decode\n"
    "    except ImportError:\n"
    "        pass\n"
    "except Exception as _exc:\n"
    "    print('SSE diagnostic patch failed:', _exc)\n"
    "\n"
)
anchor = "provider_data_api_key_field: str = \"gemini_api_key\""
if anchor in src:
    src = src.replace(anchor, inject + anchor, 1)
else:
    # fall back: append after the import block
    src = src.replace("from llama_stack.providers.utils.inference.openai_mixin import OpenAIMixin",
                      "from llama_stack.providers.utils.inference.openai_mixin import OpenAIMixin" + inject, 1)
MIXIN.write_text(src)
print("patched openai_mixin.py with upstream request diagnostics and SSE line logging")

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
STREAMING.write_text(src.replace(old, new, 1))
print("patched streaming.py with signature stash and delta diagnostics")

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

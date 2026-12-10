"""Diagnostic patch (RHAI-150296) — temp, remove before merge.

Patches the installed llama-stack so the exact upstream chat-completions
request and error body are printed to stderr (landing in container logs),
because llama-stack's logging setup swallows the openai/httpx loggers and
OPENAI_LOG never surfaces anything.
"""

import pathlib

SITE = pathlib.Path("/usr/local/lib/python3.12/site-packages")
MIXIN = SITE / "llama_stack/providers/utils/inference/openai_mixin.py"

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
MIXIN.write_text(src.replace(old, new, 1))
print("patched openai_mixin.py with upstream request diagnostics")

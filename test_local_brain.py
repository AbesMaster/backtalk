# Run: cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python test_local_brain.py
# The local (Ollama) talk-only brains, against a fake Ollama on a free port:
# the name check, the refusal to substitute, the request shape, the
# "One moment, sir." on a slow first load, and the switch phrases.
import asyncio, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from backtalk import deepseek_brain as d, main as m, compare

SEEN, DELAY = [], [0.0]


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "qwen3.5:9b"}]}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, req))
        time.sleep(DELAY[0])
        self.send_response(200); self.end_headers()
        for c in ["Hello ", "sir. ", "Done."]:
            self.wfile.write(b"data: " + json.dumps(
                {"choices": [{"delta": {"content": c}}]}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
d.CFG["ollama_url"] = f"http://127.0.0.1:{srv.server_port}/v1"


async def go():
    # a model Ollama doesn't have is refused, with the exact pull command
    try:
        await d.DeepSeekBrain("huihui_ai/qwen3.5-abliterated:9b",
                              local=True).start()
        raise SystemExit("should fail")
    except d.ModelGone as e:
        assert e.local and "ollama pull huihui_ai/qwen3.5-abliterated:9b" \
            in str(e), e
    b = d.DeepSeekBrain("qwen3.5:9b", local=True, uncensored=False)
    await b.start()                       # no Venice key needed
    await d.DeepSeekBrain("Qwen3.5:9B", local=True).start()   # case-blind
    assert "qwen3.5:9b, running locally on this machine and talk-only" \
        in b._system and "uncensored" not in b._system.split("BRAIN MODE")[1] \
        .split("SPOKEN")[0], b._system[-900:]
    DELAY[0] = 1.3                        # a cold load: say so, once
    out = [s async for s in b.ask_stream("hi")]
    assert out == ["One moment, sir.", "Hello sir.", "Done."], out
    DELAY[0] = 0.0
    out = [s async for s in b.ask_stream("again")]
    assert out == ["Hello sir.", "Done."], out
    assert b.history[1] == {"role": "assistant", "content": "Hello sir. Done."}
    path, req = SEEN[-1]
    assert path == "/v1/chat/completions" and req["model"] == "qwen3.5:9b"
    assert req["reasoning_effort"] == "none" and "venice_parameters" not in req
    assert req["messages"][0]["role"] == "system"
    # Ollama not running: start() raises, so the switch stays put
    d.CFG["ollama_url"] = "http://127.0.0.1:9/v1"
    try:
        await d.DeepSeekBrain("qwen3.5:9b", local=True).start()
        raise SystemExit("should fail")
    except d.ModelGone:
        raise
    except Exception:
        pass

asyncio.run(go())

assert m.console_match("Jarvis, switch to your local uncensored brain.") \
    == "local:uncensored"
assert m.console_match("switch to your local and uncensored brain") \
    == "local:uncensored"
assert m.console_match("Switch to your local brain please") == "local:normal"
assert m.console_match("switch to your uncensored brain") == "uncensored"
assert m.console_match("switch to DeepSeek") == "deepseek"   # Venice by name
for s in ("Should I use the local brain for this?",
          "switch to your local brain and tell me a joke",
          "is the local uncensored brain any good"):
    assert m.console_match(s) is None, s
mid, label, spoken = m._uncensored("local:uncensored")
assert mid == m.CFG["local_models"]["uncensored"][0]
assert label == mid + " - UNCENSORED - LOCAL", label
assert m._uncensored("local:normal")[1] == \
    m.CFG["local_models"]["normal"][0] + " - LOCAL"
assert m._spoken_name(mid) == spoken
assert "on this machine" in m._unleashed_line(spoken, True, True)
assert "uncensored" not in m._unleashed_line("Qwen", True, False)
assert compare.unc_model() == mid          # local is the default
m.CFG["uncensored_brain"] = "venice"
assert compare.unc_model() == m.CFG["venice_model"]
print("local brain test ok")

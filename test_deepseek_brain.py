# Run: cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python test_deepseek_brain.py
import asyncio, os
from backtalk import deepseek_brain as d
b = d.DeepSeekBrain(); b._system = "sys"
def fake(self, messages, put, stop):
    assert messages[0]["role"] == "system" and messages[-1]["content"] == "hi"
    for c in ["<thi", "nk>secret plan</think>Hello ", "sir. Second ", "one! tail"]:
        put(("t", c))
    put(("u", {"prompt_tokens": 10, "completion_tokens": 5})); put(("end", None))
d.DeepSeekBrain._pump = fake
async def go():
    out = [s async for s in b.ask_stream("hi")]
    assert out == ["Hello sir.", "Second one!", "tail"], out
    assert b.history[-1] == {"role": "assistant", "content": "Hello sir. Second one! tail"}, b.history
    assert b.session["in_tokens"] == 10
    assert (await b.command("/model x")).startswith("error")
    await b.command("/clear"); assert b.history == []
    os.environ.pop("VENICE_API_KEY", None)
    d.CFG["venice_keychain"] = "jarvis-venice-nonexistent-test"
    try:
        await d.DeepSeekBrain().start(); raise SystemExit("should fail")
    except RuntimeError as e: print("no-key path ok:", e)
    # Prompt 05: a renamed model is refused, never quietly substituted
    d._key = lambda: "test-key"
    d._venice_ids = lambda: ["deepseek-v4-1-flash-uncensored", "qwen-3-6-plus"]
    try:
        await d.DeepSeekBrain("gone-model").start(); raise SystemExit("should fail")
    except d.ModelGone as e:
        assert e.ids == ["deepseek-v4-1-flash-uncensored"], e.ids
    ok = d.DeepSeekBrain("qwen-3-6-plus"); await ok.start()
    assert "qwen-3-6-plus" in ok._system and "SPOKEN BREVITY" in ok._system
asyncio.run(go()); print("stream test ok")

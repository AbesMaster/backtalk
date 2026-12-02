# Run: cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python test_model_switch.py
from backtalk import main as m
from backtalk.config import CFG

assert m.console_match("switch to opus") == "model:opus"
assert m.console_match("use the deep model") == "model:opus"       # legacy phrase
assert m.console_match("switch to sonnet") == "model:sonnet"
assert m.console_match("back to the fast model") == "model:sonnet"  # legacy phrase
assert m.console_match("switch to fable") == "model:fable"
assert m.console_match("switch to haiku") == "model:haiku"
assert m.console_match("switch to deepseek") == "deepseek"         # untouched
assert m.console_match("Jarvis, switch to your uncensored brain.") == "uncensored"  # the V8.4 video's phrase
assert m.console_match("Jarvis, back to your normal brain") == "claude"
assert m.console_match("jarvis switch to opus") == "model:opus"
assert m.console_match("Jarvis, what's the weather") is None          # ordinary sentence stays a sentence

assert m.console_match("Jarvis, switch to qwen") == "uncensored:qwen"
assert m.console_match("switch to venice uncensored") == "uncensored:venice"
for v in ("deepseek", "uncensored:qwen", "uncensored:glm", "uncensored:venice"):
    mid, label, spoken = m._uncensored(v)
    assert mid and "UNCENSORED" in label and spoken, v
assert m._uncensored("deepseek")[0] == CFG["venice_model"]
assert "Qwen 3.6 Plus" in m._unleashed_line("Qwen 3.6 Plus")

assert m.CLAUDE_MODEL_IDS == {
    "sonnet": CFG["model"], "opus": CFG["deep_model"],
    "fable": CFG["fable_model"], "haiku": CFG["haiku_model"],
}
print("model switch test ok")

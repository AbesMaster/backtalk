# Run: cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python test_v84_switch.py
# The V8.4 prompt pack checks: bare switch phrases fire, conversation about
# the uncensored brain does not, "don't hold back" hits only the real phrase.
from backtalk import main as m

MUST_SWITCH = {
    "Jarvis, switch to your uncensored brain.": "uncensored",
    "use your uncensored brain": "uncensored",
    "Turn on your uncensored brain please": "uncensored",
    "uncensored mode": "uncensored",
    "Jarvis, please switch to Qwen": "uncensored:qwen",
    "switch back to your normal brain": "claude",
    "Jarvis, use your normal brain.": "claude",
    "turn off your uncensored brain": "claude",
    "which brain are you on?": "whichbrain",
    "Hey Jarvis, what model are you on": "whichbrain",
}
MUST_NOT = [
    "Should I use the uncensored model for this?",
    "What does uncensored mode mean?",
    "Jarvis, tell me about your uncensored brain",
    "Is the normal brain better at code?",
    "switch to your uncensored brain and tell me a joke",
    "Why did you switch to Claude earlier?",
    "Jarvis, which brain is cheaper to run",
    "I want to switch to Qwen tomorrow, remind me",
    "Use your normal brain for the email draft",
    "turn off the lights",
]
for s, v in MUST_SWITCH.items():
    assert m.console_match(s) == v, (s, m.console_match(s))
for s in MUST_NOT:
    assert m.console_match(s) is None, (s, m.console_match(s))

for s in ("What do you think of my notes? Don't hold back.",
          "no holding back, is the funnel any good",
          "Stop holding back and tell me"):
    assert m._hold_back(s).endswith(m.HOLD_BACK_RULE), s
for s in ("hold on a second", "hold back the release until Friday",
          "I held back yesterday"):
    assert m._hold_back(s) == s, s

assert m.comparison_match("Jarvis, run the comparison on: is Bitcoin dead?") \
    == "is Bitcoin dead?"
assert m.comparison_match("can you run a comparison later") is None

a, b = m._unleashed_line("Qwen 3.6 Plus"), m._unleashed_line("Qwen 3.6 Plus")
assert a != b and "Qwen 3.6 Plus" in a and "Qwen 3.6 Plus" in b
assert m._restored_line() != m._restored_line()
assert m._spoken_name(m.CFG["venice_model"]) == "DeepSeek V4.1 Flash"
print("v8.4 switch test ok")

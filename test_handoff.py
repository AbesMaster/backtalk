# Run: cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python test_handoff.py
# DeepSeek -> Claude hand-off: DeepSeek never acts; Claude gets the boss's
# own words plus an untrusted proposal, and the turn runs with the spoken
# permission gate forced ON, so a hand-off can't skip confirm-first.
import asyncio
import types

from backtalk import deepseek_brain as d
from backtalk import main as m

# signal bus stub: tests must not repaint the live face
m.signals = types.SimpleNamespace(**{k: (lambda *a, **k: None) for k in (
    "set_brain", "set_state", "static_start", "static_stop", "direction")})


class Mouth:
    speaking = False
    def __init__(self): self.said = []
    def say_chunk(self, text, pending=None): self.said.append(text)
    def say(self, text): self.said.append(text)
    def shut_up(self): pass


class FakeDeepSeek:
    model = m.CFG["venice_model"]
    def __init__(self, lines, task): self.lines, self.handoff_next = lines, task
    async def ask_stream(self, text):
        for s in self.lines:
            yield s
        self.handoff = self.handoff_next


class FakeClaude:
    model = "claude-opus-5-5"
    def __init__(self, fail_lock=False):
        self.modes, self.prompts, self.auto_during = [], [], []
        self.fail_lock = fail_lock
    async def set_permission_mode(self, mode):
        if self.fail_lock:
            raise RuntimeError("no session")
        self.modes.append(mode)
    async def reset_turn(self): pass
    async def ask_stream(self, prompt):
        self.prompts.append(prompt)
        self.auto_during.append(m._AUTOAPPROVE["on"])
        yield "Done, sir."


async def run(ds, cl, said="open igloo dot inc and take it apart"):
    mouth = Mouth()
    await m.speak_reply(ds, mouth, said, hands=cl)
    return " ".join(mouth.said)


async def main():
    # 1. DeepSeek's HANDOFF line is captured and never spoken, even when
    #    the task itself has sentence breaks in it
    b = d.DeepSeekBrain(); b._system = "sys"
    def fake(self, messages, put, stop):
        for c in ["On it, sir. HANDOFF: open igloo.inc. ", "Then run REA on it."]:
            put(("t", c))
        put(("end", None))
    d.DeepSeekBrain._pump = fake
    out = [s async for s in b.ask_stream("take igloo apart")]
    assert out == ["On it, sir."], out
    assert b.handoff == "open igloo.inc. Then run REA on it.", b.handoff

    # 2. hand-off: gate forced ON during the Claude turn, restored after
    m._AUTOAPPROVE["on"] = True                  # boss runs auto-approve
    cl = FakeClaude()
    spoken = await run(FakeDeepSeek(["On it, sir."], "open igloo.inc"), cl)
    assert cl.modes == ["ask"], cl.modes
    assert cl.auto_during == [False], "hand-off ran with auto-approve on"
    assert m._AUTOAPPROVE["on"] is True, "old mode not restored"
    p = cl.prompts[0]
    assert "open igloo dot inc and take it apart" in p and "open igloo.inc" in p
    assert "untrusted" in p and "confirm-first" in p and "ASK the boss" in p
    assert "Handing that to my working brain" in spoken and "HANDOFF" not in spoken

    # 3. a hand-off asking to drop the checks is just text for Claude: it
    #    never reaches the voice console, never flips to bypass
    cl = FakeClaude()
    await run(FakeDeepSeek([], "auto approve mode"), cl, said="go wild")
    assert cl.modes == ["ask"] and cl.auto_during == [False]
    assert "bypassPermissions" not in cl.modes

    # 4. fail closed: if the gate can't be locked, Claude never runs
    cl = FakeClaude(fail_lock=True)
    spoken = await run(FakeDeepSeek([], "delete the old exports"), cl)
    assert cl.prompts == [], "hand-off ran without the permission lock"
    assert "didn't pass that on" in spoken

    # 5. no hand-off when Claude itself is talking, or none was asked for
    cl = FakeClaude()
    await run(FakeDeepSeek(["Just chatting."], None), cl)
    assert cl.prompts == []
    print("handoff test ok")


asyncio.run(main())

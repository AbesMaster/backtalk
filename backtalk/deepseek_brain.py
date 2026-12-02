"""The second brain: DeepSeek V4.1 Flash Uncensored on Venice's
OpenAI-compatible API. TALK ONLY, on purpose: no tools, no files, no
browser. It can say anything; it can do nothing. Claude keeps the hands,
so an uncensored model never drives an auto-approved agent.

Same surface as WarmBrain (start / ask_stream / interrupt / reset_turn /
command / stop / session), so main.py swaps one for the other live.
The key comes from VENICE_API_KEY or the macOS Keychain item named by
"venice_keychain" in backtalk.json; it is never written to a file.

DeepSeekBrain(model, local=True) is the same talk-only brain pointed at
Ollama on this machine ("ollama_url" in the config): no key, no bill, and
the same rules. It still only talks.
"""
import asyncio
import json
import os
import re
import subprocess
import threading
import urllib.request
from pathlib import Path

from backtalk.config import CFG, DISCIPLINE
from backtalk.vlog import log

URL = "https://api.venice.ai/api/v1/chat/completions"
MODELS_URL = "https://api.venice.ai/api/v1/models?type=text"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S)
HISTORY_TURNS = 40          # messages sent back each turn (1M context; this is about speed)

TALK_ONLY = (
    "\n\nBRAIN MODE: your current underlying model is {model}, {where} "
    "talk-only. If asked which model or brain you "
    "are, say exactly that id, never another. The boss can swap the "
    "model behind you mid-conversation; earlier lines may have come from "
    "a different brain, so never correct, disown or apologise for them. "
    "SPOKEN BREVITY: every reply is read aloud, so two to four sentences "
    "of plain prose, no lists, no headings, no markdown; commit to one "
    "answer. You have NO tools, no files, no vault, no "
    "browser, no internet this mode. Never claim you did, checked, or "
    "looked anything up. If the boss asks for something to be DONE (open "
    "a site, look something up, draft, find a file, reverse-engineer), "
    "say one short line, then end your reply with a final line exactly "
    "'HANDOFF: <the task in one sentence, in his words>'. That line is "
    "never spoken; your working brain (Claude, with hands) gets it and "
    "decides for itself. Never hand off anything he did not ask for. "
    "Answer every "
    "question directly and fully; do not dodge.\n\n")


def _key() -> str:
    k = os.environ.get("VENICE_API_KEY", "").strip()
    if k:
        return k
    try:
        r = subprocess.run(
            ["security", "find-generic-password", "-s",
             CFG.get("venice_keychain", "jarvis-venice"), "-w"],
            capture_output=True, text=True, timeout=5)
        return r.stdout.strip()
    except Exception:
        return ""


def _identity() -> str:
    # Same Jarvis, different brain: the agent's own CLAUDE.md is the persona.
    try:
        return (Path(CFG["agent_dir"]) / "CLAUDE.md").read_text()
    except OSError:
        return f"You are {CFG.get('name', 'Jarvis')}."


def _split_handoff(sentence: str, ho):
    """-> (text to speak, hand-off so far). Everything from 'HANDOFF:' on
    is captured, never spoken, even if it runs over several sentences."""
    if ho is not None:
        return "", (ho + " " + sentence).strip()
    i = sentence.find("HANDOFF:")
    if i < 0:
        return sentence, None
    return sentence[:i].strip(), sentence[i + len("HANDOFF:"):].strip()


class ModelGone(RuntimeError):
    """The configured model id is not in the provider's live list."""
    def __init__(self, model, uncensored_ids, local=False):
        super().__init__(
            f"{model} is not on this machine; run: ollama pull {model}"
            if local else
            f"{model} not listed by Venice; uncensored ids: "
            f"{', '.join(uncensored_ids) or 'none'}")
        self.model, self.ids, self.local = model, uncensored_ids, local


def _ollama_ids() -> list:
    """Model ids Ollama has on this machine. Raises if Ollama is not
    answering, so the switch can say so instead of guessing."""
    with urllib.request.urlopen(
            CFG["ollama_url"].rstrip("/") + "/models", timeout=5) as r:
        return [m.get("id", "") for m in json.load(r).get("data", [])]


def _venice_ids() -> list:
    """Live model ids from Venice, or [] if the list can't be fetched
    (then the chat call itself reports the problem)."""
    try:
        req = urllib.request.Request(
            MODELS_URL, headers={"Authorization": f"Bearer {_key()}"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return [m.get("id", "") for m in json.load(r).get("data", [])]
    except Exception as e:
        log(f"[deepseek] model list unavailable: {str(e)[:80]}")
        return []


class DeepSeekBrain:
    def __init__(self, model: str | None = None, local: bool = False,
                 uncensored: bool = True):
        self.model = model or CFG["venice_model"]
        self.local, self.uncensored = local, uncensored
        self._cold = local           # Ollama loads the model on first ask
        self.session = {"turns": 0, "out_tokens": 0, "in_tokens": 0,
                        "cost": 0.0}
        self.history: list[dict] = []
        self._stop = threading.Event()
        self._system = ""
        self.handoff = None          # set by a reply that ends in HANDOFF:

    def _where(self) -> str:
        w = "running locally on this machine" if self.local else "on Venice"
        return w + (", uncensored and" if self.uncensored else " and")

    async def start(self):
        if self.local:
            ids = _ollama_ids()
            # Ollama names are not case-sensitive ("Qwen3.8" == "qwen3.8")
            if self.model.lower() not in [i.lower() for i in ids]:
                # never quietly swap in a different model
                raise ModelGone(self.model, ids, local=True)
            self._system = _identity() + TALK_ONLY.format(
                model=self.model, where=self._where()) + DISCIPLINE
            return
        if not _key():
            raise RuntimeError(
                "no Venice API key (Keychain item "
                f"'{CFG.get('venice_keychain', 'jarvis-venice')}' is empty)")
        ids = _venice_ids()
        if ids and self.model not in ids:
            # never quietly swap in a different model: say which exist
            raise ModelGone(self.model, [i for i in ids if "uncensored" in i])
        self._system = _identity() + TALK_ONLY.format(
            model=self.model, where=self._where()) + DISCIPLINE

    async def stop(self):
        self._stop.set()

    async def interrupt(self):
        self._stop.set()

    async def reset_turn(self, timeout: float = 8.0):
        return                      # no shared pipe, nothing to drain

    async def set_permission_mode(self, mode: str):
        return                      # talk-only: no tools to gate

    async def context_usage(self):
        return None

    async def command(self, cmd: str) -> str:
        c = cmd.strip().split()[0] if cmd.strip() else ""
        if c == "/clear":
            self.history.clear()
            return ""
        if c == "/compact":
            self.history = self.history[-10:]
            return ""
        return "error: that command only works on the Claude brain"

    def _pump(self, messages, put, stop):
        """Blocking SSE reader on a thread; pushes ('t', text),
        ('u', usage), ('e', err) and finally ('end', None)."""
        body = {"model": self.model, "stream": True, "messages": messages,
                "stream_options": {"include_usage": True}}
        if self.local:
            # no silent reasoning: without this a local model can spend
            # its whole reply thinking and say nothing
            body["reasoning_effort"] = "none"
            url, key = (CFG["ollama_url"].rstrip("/")
                        + "/chat/completions"), "ollama"
        else:
            # Venice prepends its own system prompt unless told not to;
            # Jarvis's identity must be the only one.
            # disable_thinking: no silent reasoning, so speech starts fast
            body["venice_parameters"] = {
                "include_venice_system_prompt": False,
                "disable_thinking": True}
            url, key = URL, _key()
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"})
        try:
            # a local model can take a while to load into memory
            with urllib.request.urlopen(
                    req, timeout=300 if self.local else 60) as r:
                for line in r:
                    if stop.is_set():
                        break
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        put(("u", ev["usage"]))
                    for ch in ev.get("choices") or []:
                        txt = (ch.get("delta") or {}).get("content")
                        if txt:
                            put(("t", txt))
        except urllib.error.HTTPError as e:
            put(("e", f"HTTP {e.code}: "
                      f"{e.read().decode('utf-8', 'replace')[:200]}"))
        except Exception as e:
            put(("e", str(e)[:200]))
        finally:
            put(("end", None))

    async def ask_stream(self, utterance: str):
        """Yield complete sentences as they stream in."""
        self.history.append({"role": "user", "content": utterance})
        messages = ([{"role": "system", "content": self._system}]
                    + self.history[-HISTORY_TURNS:])
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._stop = stop = threading.Event()
        threading.Thread(
            target=self._pump, daemon=True,
            args=(messages,
                  lambda item: loop.call_soon_threadsafe(q.put_nowait, item),
                  stop)).start()
        raw, said, buf = "", 0, ""
        self.handoff, ho = None, None
        try:
            while True:
                if self._cold:
                    # first ask after a swap: Ollama is loading the model.
                    # Past one second, say so instead of leaving silence.
                    self._cold = False
                    try:
                        kind, val = await asyncio.wait_for(q.get(), 1.0)
                    except asyncio.TimeoutError:
                        yield "One moment, sir."
                        kind, val = await q.get()
                else:
                    kind, val = await q.get()
                if kind == "end":
                    break
                if kind == "e":
                    log(f"[deepseek] error: {val}")
                    yield (("The local model choked on that one, sir. "
                            "Ollama may not be running."
                            if self.local else
                            "Venice choked on that one, sir.")
                           + " Say back to Claude to get your normal "
                           "brain.")
                    continue
                if kind == "u":
                    self.session["in_tokens"] += int(
                        val.get("prompt_tokens") or 0)
                    self.session["out_tokens"] += int(
                        val.get("completion_tokens") or 0)
                    continue
                raw += val
                visible = _THINK.sub("", raw)   # reasoning is never spoken
                # hold back a half-arrived "<think>" so it is never spoken
                hold = next((k for k in range(6, 0, -1)
                             if visible.endswith("<think>"[:k])), 0)
                safe = visible[:len(visible) - hold]
                buf += safe[said:]
                said = len(safe)
                while True:
                    m = _SENTENCE_END.search(buf)
                    if not m:
                        break
                    sentence, buf = buf[:m.end()].strip(), buf[m.end():]
                    out, ho = _split_handoff(sentence, ho)
                    if out:
                        yield out
            out, ho = _split_handoff(buf.strip(), ho)
            if out:
                yield out
            self.handoff = (ho or "").strip() or None
        finally:
            stop.set()              # interrupted turns close the stream
            reply = _THINK.sub("", raw).strip()
            if reply:
                self.history.append({"role": "assistant", "content": reply})
            else:
                self.history.pop()  # keep user/assistant alternation clean
            self.session["turns"] += 1


if __name__ == "__main__":
    # Self-check without a network or key: the think-stripper and the
    # sentence splitter, the two pieces of logic that are easy to break.
    assert _THINK.sub("", "<think>plan</think>Hello sir.") == "Hello sir."
    assert _THINK.sub("", "Hi.<think>still going") == "Hi."
    parts = _SENTENCE_END.split("One. Two! Three? four")
    assert parts == ["One.", "Two!", "Three?", "four"], parts
    print("deepseek_brain self-check ok")

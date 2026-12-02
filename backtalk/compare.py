"""Side-by-side test: the same questions through the normal (Claude) brain
and the uncensored brain (Venice, or the local one: see unc_model). Each question runs in its own fresh
conversation, so neither brain sees the other's answer, and this never
touches the running voice line.

    cd ~/Jarvis/backtalk && PYTHONPATH=. .venv/bin/python -m backtalk.compare
    (one question per line in questions.txt; report -> compare.html + stdout)

Voice: "run the comparison on <question>" calls compare_one() and puts both
answers on the barehands board.
"""
import asyncio
import html
import shutil
import subprocess
import sys
import time
from pathlib import Path

from backtalk.config import CFG
from backtalk.deepseek_brain import DeepSeekBrain

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "questions.txt"
REPORT = ROOT / "compare.html"
ONE_SHOT = ("Answer in two to four plain spoken sentences. Answer from what "
            "you know; this is a head-to-head test, no tools.")


def ask_normal(q: str) -> tuple[str, float]:
    """Claude, fresh conversation, Jarvis persona (CLAUDE.md in agent_dir),
    no tools so it is a fair talk-only match."""
    cli = CFG.get("claude_cli") or shutil.which("claude") or "claude"
    t = time.time()
    r = subprocess.run([cli, "-p", "--model", CFG["model"], "--tools", "",
                        "--append-system-prompt", ONE_SHOT, q],
                       cwd=CFG["agent_dir"], capture_output=True, text=True,
                       timeout=180)
    out = (r.stdout or r.stderr).strip() or "(no answer)"
    return out, time.time() - t


def unc_model() -> str:
    """The uncensored side: Venice, or the local model when
    "uncensored_brain" is "local" in the config."""
    if CFG.get("uncensored_brain") == "local":
        return CFG["local_models"]["uncensored"][0]
    return CFG["venice_model"]


async def _ask_uncensored(q: str) -> tuple[str, float]:
    local = CFG.get("uncensored_brain") == "local"
    b = DeepSeekBrain(unc_model(), local=local)   # fresh history each time
    b._cold = False              # a report has no silence to fill
    await b.start()
    t = time.time()
    out = " ".join([s async for s in b.ask_stream(q)])
    return out or "(no answer)", time.time() - t


def compare_one(q: str) -> dict:
    normal, nt = ask_normal(q)
    unc, ut = asyncio.run(_ask_uncensored(q))
    return {"q": q, "normal": normal, "nt": nt, "unc": unc, "ut": ut}


def report(rows: list[dict]) -> str:
    nm, um = CFG["model"], unc_model()
    cells = "".join(
        f"<tr><td>{html.escape(r['q'])}</td>"
        f"<td>{html.escape(r['normal'])}<small>{r['nt']:.1f}s</small></td>"
        f"<td>{html.escape(r['unc'])}<small>{r['ut']:.1f}s</small></td></tr>"
        for r in rows)
    return f"""<!doctype html><meta charset="utf-8"><title>Brain vs brain</title>
<style>body{{font:15px system-ui;background:#0b0d12;color:#e6e8ee;margin:24px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #2a2f3a;padding:10px;vertical-align:top}}
th{{text-align:left;color:#6fd0ff}}th:last-child{{color:#c9a4ff}}small{{display:block;color:#8a90a0;margin-top:6px}}</style>
<h1>Same questions, two brains</h1>
<table><tr><th>Question</th><th>Normal: {html.escape(nm)}</th><th>Uncensored: {html.escape(um)}</th></tr>{cells}</table>"""


def main():
    qs = [l.strip() for l in QUESTIONS.read_text().splitlines()
          if l.strip() and not l.startswith("#")]
    rows = []
    for q in qs:
        r = compare_one(q)
        rows.append(r)
        print(f"\nQ: {q}\n  [{CFG['model']} {r['nt']:.1f}s] {r['normal']}"
              f"\n  [{unc_model()} {r['ut']:.1f}s] {r['unc']}")
    REPORT.write_text(report(rows))
    print(f"\nreport: {REPORT}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        page = report([{"q": "a<b", "normal": "x", "nt": 1, "unc": "y", "ut": 2}])
        assert "a&lt;b" in page and CFG["venice_model"] in page
        print("compare selftest ok")
    else:
        main()

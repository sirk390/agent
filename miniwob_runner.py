import argparse
import asyncio
import functools
import http.server
import json
import socketserver
import threading
import time
from datetime import datetime
from pathlib import Path

from playwright.async_api import async_playwright

from agent import AgentDisplay, FanoutDisplay, create_agent
from display import ConciseDisplay, HumanLog
from web_agent_v2 import BrowserV2, snippet
from llm import ask_vision, resolve_model
from trajectory import JsonlRecorder
from utils import parse_duration

HTML_DIR = "miniwob_html"

TASK = """You are solving a MiniWoB task in the browser tab held in `page` (it is already open — do NOT navigate away).
Instruction: {utterance}

Act on the page with: await page.view() to read it (a cleaned HTML view where every actionable element carries an
inline data-mark="K"), then await page.click(k) / await page.fill(k, value) / await page.submit_form(k, field=value).
For things the DOM does not expose (shapes, colors, geometry, a control's position) take await page.screenshot(selector="#wrap")
and ask await ask_vision("...", files=[shot]); drag with await page.drag(from_k, to_k) or await page.drag_xy(x1, y1, x2, y2).
The episode ends automatically once you act correctly. Reply in plain text when done."""


def serve(port):
    socketserver.TCPServer.allow_reuse_address = True
    server = socketserver.TCPServer(("127.0.0.1", port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=HTML_DIR))
    threading.Thread(target=server.serve_forever, daemon=True).start()


def parse_args():
    parser = argparse.ArgumentParser(description="Run the agent on a MiniWoB++ task and report its reward.")
    parser.add_argument("--task", default="click-button", help="task name, e.g. click-button (see miniwob_html/miniwob/*.html)")
    parser.add_argument("--out", default="files/miniwob")
    parser.add_argument("--duration", default="3m")
    parser.add_argument("--port", type=int, default=8911)
    parser.add_argument("--model", default=None, help="model alias (deepseek, gemini) or a full openrouter id; default keeps DEFAULT_MODEL")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


async def run_until_solved(agent, page, task, duration, poll=0.4, max_messages=60):
    """Run the agent on the task but stop it the moment the episode is solved (WOB_DONE_GLOBAL flips true) — the
    page resets to the START screen on success, which the agent cannot tell from a fresh task, so the runner owns
    the episode end. Also stops at the duration budget or when the agent finishes on its own."""
    agent_task = asyncio.ensure_future(agent.run(task, max_messages=max_messages))
    deadline = time.perf_counter() + duration
    while not agent_task.done():
        if await page._page.evaluate("() => window.WOB_DONE_GLOBAL") or time.perf_counter() > deadline:
            break
        await asyncio.sleep(poll)
    agent.shutdown()
    agent_task.cancel()
    try:
        await agent_task
    except (asyncio.CancelledError, RuntimeError):
        pass


async def run_task(args):
    serve(args.port)
    run_dir = Path(args.out) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.task}"
    run_dir.mkdir(parents=True, exist_ok=True)
    console = ConciseDisplay() if args.quiet else AgentDisplay()
    if args.rich:
        from display import RichDisplay
        console = RichDisplay()
    human_log = HumanLog(run_dir / "run.log")
    display = FanoutDisplay([JsonlRecorder(run_dir / "events.jsonl"), human_log, console])

    agent = None
    started = time.perf_counter()
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=args.headless)
        context = await browser.new_context(viewport={"width": 520, "height": 340})
        page = await BrowserV2(context).new_page(f"http://127.0.0.1:{args.port}/miniwob/{args.task}.html")
        await page._page.evaluate("() => { core.EPISODE_MAX_TIME = 1e9; core.startEpisodeReal(); }")
        await page._page.wait_for_timeout(300)
        utterance = await page._page.evaluate("() => core.getUtterance()")
        agent = create_agent(namespace={"page": page, "snippet": snippet, "ask_vision": ask_vision}, display=display, model=resolve_model(args.model))
        await run_until_solved(agent, page, TASK.format(utterance=utterance), parse_duration(args.duration))
        done = await page._page.evaluate("() => window.WOB_DONE_GLOBAL")
        reward = await page._page.evaluate("() => window.WOB_DONE_GLOBAL ? window.WOB_REWARD_GLOBAL : 0")
        await browser.close()

    human_log.close()
    summary = {
        "task": args.task,
        "model": agent.chat.model,
        "instruction": utterance,
        "done": done,
        "reward": round(reward, 4),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "stats": agent.chat.stats,
        "run_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    print(json.dumps(asyncio.run(run_task(parse_args())), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

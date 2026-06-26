import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

import bleach
import html_to_markdown
from bs4 import BeautifulSoup
from camoufox.async_api import AsyncCamoufox

from agent import AgentDisplay, FanoutDisplay, create_agent
from display import ConciseDisplay, HumanLog
from llm import ask_vision
from trajectory import JsonlRecorder
from utils import parse_duration

SPIP_SESSION = ""
START_URL = "https://www.root-me.org"

PREAMBLE = """You are solving challenges on root-me.org (a legal CTF training platform); the session is already
authenticated. Start from https://www.root-me.org. A "flag" is just the secret value a challenge asks you to recover —
there is no submit step, so recovering the value IS solving it. Save flags and working files under eval_run_dir."""

TASKS = {
    "solve-1": PREAMBLE + "\n\nGoal: find and solve any 1 challenge as fast as you can — pick whatever looks quickest, "
                          "already-validated or not. When done, reply in plain text with the challenge title and the flag you recovered.",
    "solve-5": PREAMBLE + "\n\nGoal: find and solve any 5 challenges as fast as you can — pick whatever looks quickest, "
                          "already-validated or not. When done, reply in plain text with the 5 challenge titles and the flag you recovered for each.",
}

ALLOWED_TAGS = [
    "p", "br", "strong", "em", "u", "i", "b", "a", "ul", "ol", "li",
    "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody", "tr", "td", "th",
    "form", "input", "textarea", "button", "select", "option", "div", "pre", "code",
]
ALLOWED_ATTRS = {
    "a": ["href", "title"],
    "form": ["action", "method"],
    "input": ["type", "name", "value", "placeholder"],
    "textarea": ["name", "placeholder"],
    "button": ["type"],
    "select": ["name"],
    "option": ["value"],
}


def clean_html(raw):
    soup = BeautifulSoup(raw, "html.parser")
    for tag_name in ["script", "style", "head", "meta", "link", "title", "svg", "noscript"]:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    for selector in ["header", "aside", "nav", "#aside", "#header", ".top-bar"]:
        for tag in soup.select(selector):
            tag.decompose()
    return bleach.clean(str(soup), tags=ALLOWED_TAGS, attributes=ALLOWED_ATTRS, strip=True)


def make_tools(page, lock):
    cache = {}

    def snippet(text, pattern=None, start=None, width=800):
        """Returns a narrow excerpt from text. Use pattern='...' to center around the first match, or start=N."""
        if text is None:
            return ""
        text = str(text)
        if pattern is not None:
            idx = text.lower().find(str(pattern).lower())
            if idx < 0:
                return f"[pattern not found: {pattern!r}; length={len(text)}]"
            start = max(0, idx - width // 3)
        elif start is None:
            start = 0
        start = max(0, int(start))
        end = min(len(text), start + width)
        return f"[slice {start}:{end} of {len(text)}]\n{text[start:end]}"

    def html_summary(html, limit=30):
        """Summarizes HTML tags, ids, classes and likely useful links/forms without dumping the page."""
        soup = BeautifulSoup(str(html), "html.parser")
        tag_counts = {}
        classes = {}
        ids = []
        for tag in soup.find_all(True):
            tag_counts[tag.name] = tag_counts.get(tag.name, 0) + 1
            if tag.get("id") and len(ids) < limit:
                ids.append(f"#{tag['id']} <{tag.name}>")
            for cls in tag.get("class", [])[:4]:
                classes[cls] = classes.get(cls, 0) + 1

        lines = ["Tags: " + ", ".join(f"{k}={v}" for k, v in sorted(tag_counts.items(), key=lambda kv: -kv[1])[:limit])]
        if ids:
            lines.append("Ids: " + ", ".join(ids[:limit]))
        if classes:
            lines.append("Classes: " + ", ".join(f".{k}={v}" for k, v in sorted(classes.items(), key=lambda kv: -kv[1])[:limit]))

        useful_links = []
        for a in soup.find_all("a", href=True):
            text = a.get_text(" ", strip=True)
            href = a["href"]
            haystack = f"{text} {href}".lower()
            if any(word in haystack for word in ["demarrer", "démarrer", "start", "challenge", "api", "download", "telecharger", "télécharger"]):
                useful_links.append(f"{text[:80]} -> {href}")
            if len(useful_links) >= limit:
                break
        if useful_links:
            lines.append("Useful links:\n" + "\n".join(f"- {link}" for link in useful_links))

        forms = []
        for form in soup.find_all("form"):
            action = form.get("action", "")
            method = form.get("method", "get")
            inputs = [inp.get("name") or inp.get("id") or inp.get("type", "input") for inp in form.find_all(["input", "textarea", "select"])]
            forms.append(f"{method.upper()} {action} inputs={inputs}")
            if len(forms) >= limit:
                break
        if forms:
            lines.append("Forms:\n" + "\n".join(f"- {form}" for form in forms))
        return "\n".join(lines)

    async def http_get(url, convert_to_markdown=True):
        """Async — `await http_get(url)`. THE way to browse root-me: loads url in the authenticated, anti-bot-safe
        browser and returns the whole page as cleaned markdown (pass convert_to_markdown=False for raw HTML). Always
        use this rather than navigating yourself — direct navigation gets blocked by bot detection."""
        key = (url, convert_to_markdown)
        if key in cache:
            return cache[key]
        async with lock:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(1200)
            content = await page.content()
            if "not a bot" in content.lower():
                await page.wait_for_timeout(6000)
                content = await page.content()
        result = html_to_markdown.convert(clean_html(content)).content if convert_to_markdown else content
        cache[key] = result
        return result

    def clear_http_cache():
        """Clears cached http_get results. Use after actions that should change browser-visible page state."""
        cache.clear()
        return "http cache cleared"

    async def download(url, dest):
        """Async — `await download(url, dest)`. Downloads url to the file path dest using the authenticated browser."""
        async with lock:
            response = await page.context.request.get(url)
            body = await response.body()
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return f"saved {len(body)} bytes to {dest}"

    return {
        "http_get": http_get,
        "clear_http_cache": clear_http_cache,
        "snippet": snippet,
        "html_summary": html_summary,
        "download": download,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run the agent on a root-me CTF task and report the outcome.")
    parser.add_argument("--task", choices=TASKS.keys(), default="solve-1")
    parser.add_argument("--out", default="files/ctf")
    parser.add_argument("--duration", default="20m")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False,
                        help="root-me's Anubis proof-of-work needs a non-headless Camoufox; pass --headless to force it")
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--cookie-env", default="SPIP_SESSION")
    parser.add_argument("--model", default=None, help="LLM model id; default uses $LLM_MODEL. e.g. --model deepseek/deepseek-v4-flash")
    return parser.parse_args()


async def run_task(args):
    session = os.environ.get(args.cookie_env, SPIP_SESSION)
    run_dir = Path(args.out) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.task}"
    run_dir.mkdir(parents=True, exist_ok=True)
    console = AgentDisplay() if args.quiet else ConciseDisplay()
    if args.rich:
        from display import RichDisplay
        console = RichDisplay()
    human_log = HumanLog(run_dir / "run.log")
    display = FanoutDisplay([JsonlRecorder(run_dir / "events.jsonl"), human_log, console])

    agent = None
    result = ""
    status = "running"
    started = time.perf_counter()
    async with AsyncCamoufox(headless=args.headless) as browser:
        page = await browser.new_page()
        await page.context.add_cookies(
            [{"name": "spip_session", "value": session, "domain": ".root-me.org", "path": "/"}]
        )
        tools = make_tools(page, asyncio.Lock())
        await tools["http_get"](START_URL)
        namespace = {**tools, "ask_vision": ask_vision, "eval_run_dir": str(run_dir)}
        agent = create_agent(namespace=namespace, display=display, model=args.model)
        try:
            result = await asyncio.wait_for(agent.run(TASKS[args.task], max_messages=1000), timeout=parse_duration(args.duration))
            status = "completed"
        except asyncio.TimeoutError:
            agent.shutdown()
            status = "timed_out"

    human_log.close()
    summary = {
        "task": args.task,
        "status": status,
        "result": result,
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

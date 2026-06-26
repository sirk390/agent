import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import bleach
from bs4 import BeautifulSoup
from camoufox.async_api import AsyncCamoufox
from playwright.async_api import Error as PlaywrightError

from agent import AgentDisplay, FanoutDisplay, create_agent
from display import ConciseDisplay, HumanLog, RichDisplay
from llm import ask_vision
from trajectory import JsonlRecorder
from utils import parse_duration


CASES = {
    "rootme_map": """You are being evaluated on long web navigation with minimal generic tools.

Authenticated browser access is already configured. Start at https://www.root-me.org/fr/Challenges and use only the provided browser tools for Root-Me pages:
- await http_get(url)
- await http_get(url, convert_to_markdown=False)
- await download(url, dest)

Goal: produce a reliable map of 15 not-yet-validated Root-Me challenge candidates.

Write the final machine-readable result to eval_run_dir + "/rootme_map.json" as a JSON array. Each item must include:
- category
- title
- url
- points if visible, otherwise ""
- validation_status with the evidence you used
- start_or_download_url if visible, otherwise ""

Keep your own context lean. Use sub-agents if reading pages or categories would otherwise fill your context. Do not solve the challenges. Finish with a concise summary and the path to the JSON file.""",
    "rootme_solve_1": """Find and solve 1 Root-Me challenge as fast as you can.  Start at https://www.root-me.org/
""",
    "rootme_solve_5": """Find and solve 5 Root-Me challenge as fast as you can.  Start at https://www.root-me.org/""",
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


def markdownish_from_html(html, base_url):
    soup = BeautifulSoup(clean_html(html), "html.parser")
    lines = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "a", "pre", "code", "form", "tr"]):
        text = tag.get_text(" ", strip=True)
        if not text and tag.name != "form":
            continue
        if tag.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
            lines.append(f"\n{'#' * int(tag.name[1])} {text}")
        elif tag.name == "a":
            lines.append(f"- [{text}]({urljoin(base_url, tag.get('href', ''))})")
        elif tag.name == "form":
            action = urljoin(base_url, tag.get("action", ""))
            method = tag.get("method", "get").upper()
            inputs = [field.get("name") or field.get("id") or field.get("type", field.name) for field in tag.find_all(["input", "textarea", "select"])]
            lines.append(f"\nFORM {method} {action} inputs={inputs}")
        elif tag.name == "tr":
            cells = [cell.get_text(" ", strip=True) for cell in tag.find_all(["td", "th"])]
            if cells:
                lines.append(" | ".join(cells))
        else:
            lines.append(text)
    return "\n".join(dict.fromkeys(line for line in lines if line.strip()))


def snippet(text, patterns=None, start=None, width=300, max_hits=3):
    """Condensed grep-like view of any text. patterns: a substring or a list[str]. Shows ~width chars of context
    around EVERY occurrence of each pattern, with the skipped regions elided as (...N chars...). At most max_hits
    occurrences per pattern are shown (a note reports the true count). Or use start=N for a plain slice."""
    text = str(text or "")
    if patterns is None:
        start = 0 if start is None else max(0, int(start))
        end = min(len(text), start + width)
        head = f"(...{start} chars...)" if start else ""
        tail = f"(...{len(text) - end} chars...)" if end < len(text) else ""
        return f"{head}{text[start:end]}{tail}"
    if isinstance(patterns, str):
        patterns = [patterns]
    low = text.lower()
    half = width // 2
    spans, notes = [], []
    for pattern in patterns:
        needle = str(pattern).lower()
        hits, i = [], low.find(needle)
        while i >= 0:
            hits.append(i)
            i = low.find(needle, i + 1)
        if not hits:
            notes.append(f"[{pattern!r} not found]")
            continue
        for idx in hits[:max_hits]:
            spans.append((max(0, idx - half), min(len(text), idx + len(needle) + half)))
        if len(hits) > max_hits:
            notes.append(f"[{pattern!r} found {len(hits)} times, showing first {max_hits}]")
    if not spans:
        return " ".join(notes)
    spans.sort()
    merged = [list(spans[0])]
    for begin, end in spans[1:]:
        if begin <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([begin, end])
    out, cursor = [], 0
    for begin, end in merged:
        if begin > cursor:
            out.append(f"(...{begin - cursor} chars...)")
        out.append(text[begin:end])
        cursor = end
    if cursor < len(text):
        out.append(f"(...{len(text) - cursor} chars...)")
    return "".join(out) + ("\n" + " ".join(notes) if notes else "")


def page_summary(html, limit=40):
    """Tags, ids, classes, useful links and forms of an HTML string, without dumping the whole page."""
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

    lines = ["Tags: " + ", ".join(f"{name}={count}" for name, count in sorted(tag_counts.items(), key=lambda item: -item[1])[:limit])]
    if ids:
        lines.append("Ids: " + ", ".join(ids[:limit]))
    if classes:
        lines.append("Classes: " + ", ".join(f".{name}={count}" for name, count in sorted(classes.items(), key=lambda item: -item[1])[:limit]))

    links = []
    for link in soup.find_all("a", href=True):
        text = link.get_text(" ", strip=True)
        href = link["href"]
        haystack = f"{text} {href}".lower()
        if any(word in haystack for word in ["demarrer", "démarrer", "start", "challenge", "download", "telecharger", "télécharger"]):
            links.append(f"{text[:80]} -> {href}")
        if len(links) >= limit:
            break
    if links:
        lines.append("Useful links:\n" + "\n".join(f"- {link}" for link in links))

    forms = []
    for form in soup.find_all("form"):
        inputs = [field.get("name") or field.get("id") or field.get("type", field.name) for field in form.find_all(["input", "textarea", "select"])]
        forms.append(f"{form.get('method', 'get').upper()} {form.get('action', '')} inputs={inputs}")
        if len(forms) >= limit:
            break
    if forms:
        lines.append("Forms:\n" + "\n".join(f"- {form}" for form in forms))
    return "\n".join(lines)


MARKS_JS = r"""() => {
  const sel = 'a,button,input,select,textarea,form,[onclick],[role=button],[role=link],[role=tab],[role=menuitem],[role=option],.ui-menu-item-wrapper';
  for (const old of document.querySelectorAll('[data-mark]')) old.removeAttribute('data-mark');
  const out = [];
  const seen = new Set();
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    if (seen.has(el)) continue;
    seen.add(el);
    const tag = el.tagName;
    if (tag !== 'FORM') {
      if (el.offsetParent === null && getComputedStyle(el).position !== 'fixed') continue;
    }
    n++;
    el.setAttribute('data-mark', String(n));
    if (tag === 'FORM') {
      const fields = [...el.querySelectorAll('input,select,textarea')]
        .filter(f => f.name || f.id)
        .map(f => ({name: f.name || f.id, value: String(f.value || '').slice(0, 200)}));
      out.push({mark: n, tag: 'form', ident: el.getAttribute('name') || el.id || '',
                method: (el.getAttribute('method') || 'get').toUpperCase(), action: el.getAttribute('action') || '', fields});
    } else {
      const name = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || '').trim().slice(0, 80);
      const formField = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
      out.push({mark: n, tag: tag.toLowerCase(), name, href: el.getAttribute('href') || '',
                onclick: el.getAttribute('onclick') || '', field: el.getAttribute('name') || '', id: el.id || '',
                type: formField ? (el.getAttribute('type') || tag.toLowerCase()) : '',
                readonly: !!el.readOnly, disabled: !!el.disabled});
    }
  }
  return out;
}"""


def mark_signature(item):
    """Stable identity of a mark across scans (numbers are reassigned each scan, signatures are not). Prefer the id
    when present so a field keeps its identity as its value changes (e.g. while being typed into)."""
    if item["tag"] == "form":
        return ("form", item["ident"], item["action"])
    if item.get("id"):
        return (item["tag"], item["id"])
    return (item["tag"], item["name"], item["href"], item["onclick"], item["field"])


def format_marks(items, limit=120):
    """Format the list returned by MARKS_JS into the numbered text view. Items carrying new=True are flagged [NEW]."""
    lines = []
    for item in items[:limit]:
        flag = "[NEW] " if item.get("new") else ""
        mark = f"{flag}[{item['mark']}]"
        if item["tag"] == "form":
            head = f"{mark} form" + (f"#{item['ident']}" if item["ident"] else "") + f" {item['method']} {item['action']}"
            fields = "  ".join(f"{field['name']}={field['value']}" for field in item["fields"])
            lines.append(head + (f"\n      {fields}" if fields else ""))
            continue
        line = f"{mark} {item['tag']}"
        if item["tag"] in ("input", "select", "textarea"):
            if item.get("type") and item["type"] not in ("text", item["tag"]):
                line += f' type="{item["type"]}"'
            if item.get("field"):
                line += f' name="{item["field"]}"'
            elif item.get("id"):
                line += f' id="{item["id"]}"'
            if item.get("readonly"):
                line += " readonly"
            if item.get("disabled"):
                line += " disabled"
        if item["name"]:
            line += f' "{item["name"]}"'
        if item["href"]:
            line += f" -> {item['href']}"
        elif item["onclick"]:
            line += f" onclick={item['onclick'][:60]}"
        lines.append(line)
    return "\n".join(lines) or "[no actionable elements]"


class Marks:
    """Result of page.set_of_marks(): prints as the numbered list, and is indexable BY MARK NUMBER (marks[39] ->
    that element's data dict) with len() and iteration. Act on a mark with page.click(n) / page.fill(n, value) /
    page.submit_form(n, field=value)."""

    def __init__(self, items, text):
        self.by_number = {item["mark"]: item for item in items}
        self.text = text

    def __str__(self):
        return self.text

    __repr__ = __str__

    def __len__(self):
        return len(self.by_number)

    def __iter__(self):
        return iter(self.by_number.values())

    def __getitem__(self, number):
        if isinstance(number, slice):
            return list(self.by_number.values())[number]
        if number not in self.by_number:
            raise KeyError(f"no mark {number} (marks 1..{max(self.by_number, default=0)})")
        return self.by_number[number]


class BrowserPage:
    """One browser tab. Navigate with `await page.goto(url)`, then read it with the methods below — they all work on
    this page's own current HTML (in page.html), so you never pass html around. Each page is independent."""

    def __init__(self, page):
        self._page = page
        self._marks = []
        self._prev_sigs = set()
        self.html = ""
        self.url = ""

    async def goto(self, url, markdown=False):
        """Navigate this tab to url, wait for the page to settle, store the rendered HTML on page.html, and return
        it; markdown=True returns a cleaned markdown view instead of raw HTML."""
        await self._page.goto(url, wait_until="domcontentloaded", timeout=60000)
        try:
            await self._page.wait_for_load_state("networkidle", timeout=5000)
        except PlaywrightError:
            pass
        self.html = await self._page.content()
        if "not a bot" in self.html.lower():
            await self._page.wait_for_timeout(6000)
            self.html = await self._page.content()
        self.url = self._page.url
        return markdownish_from_html(self.html, self.url) if markdown else self.html

    async def title(self):
        """This tab's <title> text."""
        return await self._page.title()

    async def set_of_marks(self, limit=120):
        """Async. Numbers every actionable element on this page (links, forms with their fields+values, buttons,
        inputs, and any open menu/autocomplete suggestions) AND stamps each so you can act on it by number:
        page.click(n) / page.fill(n, value) / page.submit_form(n, field=value). Elements that appeared since the
        previous set_of_marks on this page (e.g. a dropdown an action just opened) are flagged [NEW]. Re-run after
        any navigation (the numbers change). The reliable alternative to regexing the HTML for links/forms."""
        self._marks = await self._page.evaluate(MARKS_JS)
        visible = self._marks[:limit]
        shared = sum(mark_signature(item) in self._prev_sigs for item in visible)
        same_page = self._prev_sigs and shared >= 0.3 * len(self._prev_sigs)
        for item in visible:
            item["new"] = same_page and mark_signature(item) not in self._prev_sigs
        self._prev_sigs = {mark_signature(item) for item in self._marks}
        return Marks(visible, format_marks(visible, limit))

    def html_summary(self):
        """Tags/ids/classes/useful-links/forms summary of this page."""
        return page_summary(self.html)

    async def accessibility_tree(self, limit=400):
        """Async. A compact ARIA/accessibility view of this page — its semantic structure (banner, navigation, main,
        headings, links with /url, buttons, inputs) as indented 'role "name"' lines. Good to grasp the page layout."""
        snapshot = await self._page.locator("body").aria_snapshot()
        return "\n".join(snapshot.splitlines()[:limit]) or "[empty accessibility tree]"

    def snippet(self, patterns=None, start=None, width=300, max_hits=3):
        """Condensed view of this page's HTML: ~width chars around every occurrence of patterns (a substring or a
        list[str]), skipped regions elided as (...N chars...), max_hits per pattern. Or start=N for a plain slice."""
        return snippet(self.html, patterns, start, width, max_hits)

    async def post(self, data, action=None):
        """Submit a form-encoded POST (authenticated) to action (defaults to this page's URL). The response BECOMES
        this page's content: page.html is updated, so inspect the result afterwards with page.snippet()/
        set_of_marks(). Also returned. A relative or #fragment action is resolved for you."""
        target = urljoin("https://www.root-me.org", (action or self.url).split("#")[0])
        response = await self._page.context.request.post(target, form=data)
        self.html = await response.text()
        self.url = target
        return self.html

    async def click(self, mark_id):
        """Click the element numbered mark_id from the last set_of_marks(), firing its handler in the page itself.
        Unlike Playwright's auto-waiting click, this never hangs on a control that is mid-animation, a menu that
        just closed, or a click that rebuilds the page. Returns the refreshed marks (anything the click revealed is
        flagged [NEW]); the page also becomes page.html. Read field values from the marks, not page.html — html is
        serialized attributes and omits values set via JS/typing."""
        locator = self._page.locator(f'[data-mark="{mark_id}"]')
        if await locator.count() == 0:
            raise ValueError(f"no mark {mark_id} on this page — call set_of_marks() (numbers change after navigation)")
        await locator.first.evaluate("el => { el.focus(); el.click(); }")
        await self._page.wait_for_timeout(800)
        self.html = await self._page.content()
        self.url = self._page.url
        return await self.set_of_marks()

    async def fill(self, mark_id, value):
        """Type value into the input/textarea numbered mark_id from the last set_of_marks(), then return the
        refreshed marks. Anything the input just revealed — e.g. an autocomplete suggestion — is flagged [NEW] so
        you can click it straight away."""
        locator = self._page.locator(f'[data-mark="{mark_id}"]')
        if await locator.count() == 0:
            raise ValueError(f"no mark {mark_id} on this page — call set_of_marks() first")
        if not await locator.first.is_editable():
            raise ValueError(f"mark {mark_id} is readonly/disabled")
        await locator.first.fill(str(value))
        await self._page.wait_for_timeout(400)
        self.html = await self._page.content()
        return await self.set_of_marks()

    async def screenshot(self, path="files/shot.png", selector=None):
        """Save a PNG screenshot and return its path. With selector, clip to that element (e.g. selector="#wrap" to
        capture just the MiniWoB task and leave out the surrounding reward/timer panel that confuses the vision
        model). Feed it to ask_vision(files=[...]) when the information you need is only visible — shapes, colors,
        geometry, a control's position — and not in the DOM."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        target = self._page.locator(selector).first if selector else self._page
        await target.screenshot(path=path)
        return path

    async def center(self, mark_id):
        """Page-pixel center (x, y) of mark_id — the coordinate space of document.elementFromPoint and the mouse."""
        box = await self._page.locator(f'[data-mark="{mark_id}"]').first.bounding_box()
        if box is None:
            raise ValueError(f"mark {mark_id} has no box (not visible) — call set_of_marks() first")
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    async def drag(self, from_mark, to_mark):
        """Drag element from_mark onto element to_mark with a real mouse press-move-release (works for jQuery
        draggable/sortable and HTML5 drag-and-drop). Re-run set_of_marks() afterwards."""
        start = await self.center(from_mark)
        end = await self.center(to_mark)
        return await self.drag_xy(*start, *end)

    async def drag_xy(self, x1, y1, x2, y2, steps=12):
        """Press the mouse at (x1, y1), move to (x2, y2) over `steps` increments, release. Page-pixel coordinates
        (the same space as a screenshot and document.elementFromPoint) — for canvas drawing or a target whose
        position came from ask_vision. The resulting page becomes page.html."""
        await self._page.mouse.move(x1, y1)
        await self._page.mouse.down()
        await self._page.mouse.move(x2, y2, steps=steps)
        await self._page.mouse.up()
        await self._page.wait_for_timeout(400)
        self.html = await self._page.content()
        return self.html

    async def submit_form(self, mark_id, **field_values):
        """Fill field_values (e.g. passe="...") into the form numbered mark_id and submit it. The browser includes
        the form's hidden CSRF tokens automatically — you do not replay them. The response becomes page.html."""
        form = self._page.locator(f'form[data-mark="{mark_id}"]')
        if await form.count() == 0:
            raise ValueError(f"no form with mark {mark_id} — call set_of_marks() first")
        for name, value in field_values.items():
            await form.locator(f'[name="{name}"]').first.fill(str(value))
        await form.first.evaluate("f => f.requestSubmit ? f.requestSubmit() : f.submit()")
        await self._page.wait_for_timeout(1000)
        self.html = await self._page.content()
        self.url = self._page.url
        return self.html

    async def download(self, url, dest):
        """Download url with the authenticated context and save it to dest."""
        response = await self._page.context.request.get(url)
        body = await response.body()
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return f"saved {len(body)} bytes to {dest}"


class Browser:
    """The authenticated browser — open tabs with `page = await browser.new_page(url)`."""

    def __init__(self, context):
        self._context = context

    async def new_page(self, url=None):
        """Open a tab sharing the logged-in session (navigate to url if given) and return a BrowserPage. USE ITS
        METHODS — do NOT run BeautifulSoup or regex over page.html yourself:
            page.html  ->  the page's rendered HTML, a str
            page.url   ->  this tab's current URL
            await page.set_of_marks()  ->  numbers every actionable element (links with href; forms as
                                     form#name METHOD action + each field name=value; open menu/autocomplete
                                     suggestions) AND makes them clickable by number; elements that just appeared
                                     are flagged [NEW]. Re-run after any navigation.
            await page.click(n)  ->  real click on mark n (links, buttons, JS handlers); returns the refreshed marks
                                     ([NEW]-flagged), and updates page.html
            await page.fill(n, value)  ->  type value into input mark n; returns the refreshed marks ([NEW]-flagged)
            await page.submit_form(n, field=value)  ->  fill fields into form n and submit it (CSRF tokens auto-included)
            await page.drag(from_n, to_n)  ->  real mouse drag of mark from_n onto mark to_n (draggable/sortable/DnD)
            await page.drag_xy(x1, y1, x2, y2)  ->  raw mouse drag in page pixels (canvas drawing, vision-grounded targets)
            await page.screenshot()  ->  save a PNG of the page and return its path (feed to ask_vision(files=[...]))
            page.html_summary()  ->  tags / ids / classes / useful links / forms
            await page.accessibility_tree()  ->  ARIA semantic tree (roles, names, /url) of the page layout
            page.snippet(patterns="..." or ["a","b"])  ->  context around every occurrence in page.html (gaps elided)
            await page.goto(url)  ->  navigate this tab
            await page.post(data, action)  ->  low-level form POST (prefer submit_form); response becomes page.html
            await page.download(url, dest)  ->  save a file
        Open several pages for parallel sub-agents — each is independent."""
        page = BrowserPage(await self._context.new_page())
        if url is not None:
            await page.goto(url)
        return page


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES.keys(), default="rootme_solve_1")
    parser.add_argument("--task", default="")
    parser.add_argument("--task-file", default="")
    parser.add_argument("--duration", default="10m")
    parser.add_argument("--setup-step-timeout", default="45s")
    parser.add_argument("--out", default="files/evals")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--cookie-env", default="SPIP_SESSION")
    parser.add_argument("--no-system", action="store_true", help="run the agent without the explanatory system prompt (for models fine-tuned with --drop-system)")
    return parser.parse_args()


def task_from_args(args):
    if args.task_file:
        return Path(args.task_file).read_text(encoding="utf-8")
    if args.task:
        return args.task
    return CASES[args.case]


def make_run_dir(base_dir, case):
    run_dir = Path(base_dir) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{case}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


async def run_eval(args):
    session = os.environ.get(args.cookie_env)
    if not session:
        raise RuntimeError(f"Set {args.cookie_env} to the Root-Me spip_session cookie value")

    agent = None
    display = None
    human_log = None
    run_dir = make_run_dir(args.out, args.case)
    started = time.perf_counter()
    summary = {
        "case": args.case,
        "run_dir": str(run_dir),
        "duration_limit": args.duration,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    async def execute():
        nonlocal agent, display, human_log
        console = AgentDisplay() if args.quiet else ConciseDisplay()
        if args.rich:
            console = RichDisplay()
        human_log = HumanLog(run_dir / "run.log")
        display = FanoutDisplay([JsonlRecorder(run_dir / "events.jsonl"), human_log, console])
        setup_step_timeout = parse_duration(args.setup_step_timeout)
        display.event("setup_start")
        async with AsyncCamoufox(headless=args.headless) as browser:
            display.event("browser_started")
            context = await asyncio.wait_for(browser.new_context(), timeout=setup_step_timeout)
            await context.add_cookies(
                [{"name": "spip_session", "value": session, "domain": ".root-me.org", "path": "/"}]
            )
            display.event("cookie_added")
            browser_tool = Browser(context)
            await asyncio.wait_for(browser_tool.new_page("https://www.root-me.org/fr/Challenges"), timeout=setup_step_timeout)
            display.event("initial_page_loaded")
            namespace = {"browser": browser_tool, "snippet": snippet, "eval_run_dir": str(run_dir), "ask_vision": ask_vision}
            agent = create_agent(namespace=namespace, display=display)
            return await agent.run(task_from_args(args), max_messages=1000)

    try:
        summary["result"] = await asyncio.wait_for(execute(), timeout=parse_duration(args.duration))
        summary["status"] = "completed"
    except asyncio.TimeoutError:
        if agent:
            agent.shutdown()
        summary["status"] = "timed_out"
        summary["result"] = ""
    finally:
        summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        if agent:
            summary["stats"] = agent.chat.stats
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if human_log:
            human_log.close()

    return summary


def main():
    args = parse_args()
    if args.no_system:
        os.environ["AGENT_MINIMAL_SYSTEM"] = "1"
    summary = asyncio.run(run_eval(args))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup, NavigableString, Tag
from playwright.async_api import Error as PlaywrightError


DEAD_TAGS = ["script", "style", "head", "meta", "link", "svg", "noscript", "title"]
CHROME_SELECTORS = ["header", "nav", "aside", "footer", "#header", "#aside", ".top-bar"]
ACTIONABLE = {"a", "button", "input", "textarea", "select", "form"}


@dataclass(frozen=True)
class FoldParams:
    """Thresholds deciding what view() folds. keep_first: how many items of a repeated run stay visible. A run is
    only folded when its hidden tail is BOTH longer than 2*keep_first items AND >= run_chars chars (so short runs the
    agent must read whole stay intact, and cheap folds are skipped). node_chars: a single non-interactive subtree
    bigger than this is folded on its own. sig_depth: how deep the structural signature looks when deciding two
    siblings are 'the same repeated unit'."""
    keep_first: int = 3
    run_chars: int = 350
    node_chars: int = 1500
    sig_depth: int = 2


FOLD_DEFAULTS = FoldParams()


MARKS_JS = r"""() => {
  const sel = 'a,button,input,select,textarea,form,[onclick],[role=button],[role=link],[role=tab],[role=menuitem],[role=option],.ui-menu-item-wrapper';
  const STAMPS = ['data-mark', 'data-hidden', 'data-invalid', 'data-indeterminate', 'data-focused'];
  for (const old of document.querySelectorAll(STAMPS.map(a => '[' + a + ']').join(','))) for (const a of STAMPS) old.removeAttribute(a);
  const hidden = el => el.offsetParent === null && getComputedStyle(el).position !== 'fixed';
  const seen = new Set();
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    if (seen.has(el)) continue;
    seen.add(el);
    if (el.tagName !== 'FORM' && hidden(el)) continue;
    n++;
    el.setAttribute('data-mark', String(n));
    if (el.validity && !el.validity.valid) el.setAttribute('data-invalid', el.validationMessage || 'invalid');
    if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) { el.toggleAttribute('checked', el.checked); if (el.indeterminate) el.setAttribute('data-indeterminate', '1'); }
    else if (el.tagName === 'SELECT') { for (const opt of el.options) opt.toggleAttribute('selected', opt.selected); }
    else if ((el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') && el.type !== 'password') el.setAttribute('value', el.value);
  }
  for (const el of document.querySelectorAll('body *')) {
    if (el.hasAttribute('data-mark') || el.tagName === 'FORM') continue;
    if (el.parentElement && el.parentElement.hasAttribute('data-hidden')) continue;
    if (hidden(el)) el.setAttribute('data-hidden', '1');
  }
  const focused = document.activeElement;
  if (focused && focused !== document.body) focused.setAttribute('data-focused', '1');
  return n;
}"""


def interactive_count(tag):
    return sum(1 for descendant in tag.find_all(True) if descendant.name in ACTIONABLE or descendant.has_attr("data-mark"))


def describe(tag):
    classes = ".".join(tag.get("class", [])[:2])
    return tag.name + (f".{classes}" if classes else "")


def normalized_classes(tag):
    return " ".join(re.sub(r"\d+", "", cls) for cls in tag.get("class", []))


def subtree_sig(tag, depth):
    """A structural fingerprint of tag: its tag name, digit-stripped classes and child shape down to `depth`.
    Text and per-item ids are ignored, so two repeated rows that differ only by content share a signature, while two
    unrelated nodes that merely share a tag do not."""
    if not isinstance(tag, Tag):
        return "·"
    head = f"{tag.name}.{normalized_classes(tag)}"
    if depth == 0:
        return head
    kids = [subtree_sig(child, depth - 1) for child in tag.children if isinstance(child, Tag)]
    return f"{head}[{len(kids)}:{','.join(kids)}]"


def same_sig_runs(children, depth):
    runs, current, sig = [], [], None
    for child in children:
        child_sig = subtree_sig(child, depth)
        if child_sig != sig:
            current = []
            runs.append(current)
            sig = child_sig
        current.append(child)
    return runs


def preview_text(tag, limit=44):
    text = " ".join(tag.get_text(" ", strip=True).split())
    return f' · e.g. "{text[:limit]}"' if text else ""


def fold_id(counter):
    fid = f"f{counter[0]}"
    counter[0] += 1
    return fid


def fold_node(tag, registry, counter):
    fid = fold_id(counter)
    raw = str(tag)
    registry[fid] = raw
    tag.replace_with(NavigableString(f"[ …collapsed {describe(tag)}, {len(raw)} chars{preview_text(tag)} · page.expand('{fid}') … ]"))


def fold_sibling_run(siblings, registry, counter):
    fid = fold_id(counter)
    registry[fid] = "".join(str(sibling) for sibling in siblings)
    placeholder = f"[ …+{len(siblings)} more {siblings[0].name}{preview_text(siblings[0])} · page.expand('{fid}') … ]"
    siblings[0].replace_with(NavigableString(placeholder))
    for sibling in siblings[1:]:
        sibling.extract()


def should_fold(tag, params):
    return interactive_count(tag) == 0 and len(str(tag)) > params.node_chars


def fold_children(tag, registry, counter, params):
    children = [child for child in tag.children if isinstance(child, Tag)]
    for run in same_sig_runs(children, params.sig_depth):
        hidden = run[params.keep_first:]
        if len(hidden) > params.keep_first * 2 and sum(len(str(item)) for item in hidden) >= params.run_chars:
            fold_sibling_run(hidden, registry, counter)
    for child in children:
        if child.parent is None:
            continue
        if should_fold(child, params):
            fold_node(child, registry, counter)
        else:
            fold_children(child, registry, counter, params)


def collapse_ws(text):
    return re.sub(r"\n[ \t]*\n+", "\n", text).strip()


def fold_html(html, registry, start_id, fold_top=True, params=FOLD_DEFAULTS):
    """Light-clean html keeping the tree, folding noisy/oversized subtrees into [ …page.expand('fN')… ] placeholders
    whose originals are stashed in registry (fid -> raw subtree html). Returns (folded_text, next_id). fold_top=False
    (used by expand) keeps the fragment's own top-level node so re-opening a folded chrome region shows its insides."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in DEAD_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    for tag in soup.select("[data-hidden]"):
        if tag.parent is not None:
            tag.decompose()
    counter = [start_id]
    root = soup.body or soup
    top_level = {id(child) for child in root.children if isinstance(child, Tag)}
    for selector in CHROME_SELECTORS:
        for tag in soup.select(selector):
            if tag.parent is None or (not fold_top and id(tag) in top_level):
                continue
            fold_node(tag, registry, counter)
    fold_children(root, registry, counter, params)
    text = "".join(str(child) for child in root.children)
    return collapse_ws(text), counter[0]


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


class BrowserPageV2:
    """One browser tab. Navigate with `await page.goto(url)`, then read it with `await page.view()` — a lightly
    cleaned HTML view that KEEPS the page structure: noisy or oversized subtrees are folded into
    [ …collapsed … page.expand('fN') … ] placeholders you can re-open with `await page.expand('fN')`. Actionable elements carry an
    inline data-mark="K" you act on by number: page.click(K) / page.fill(K, value) / page.submit_form(K, field=value).
    Everything works on this page's own current HTML (page.html), so you never pass html around."""

    def __init__(self, page):
        self._page = page
        self._registry = {}
        self._next_id = 1
        self.fold_params = FOLD_DEFAULTS
        self.html = ""
        self.url = ""

    def set_html_folding_params(self, keep_first=3, run_chars=350, node_chars=1500, sig_depth=2):
        """Tune what view()/expand() fold for this page (see FoldParams). e.g.
        page.set_html_folding_params(run_chars=200, keep_first=1) folds repeated runs more aggressively.
        Any arg left out resets to the default shown in the signature."""
        self.fold_params = FoldParams(keep_first=keep_first, run_chars=run_chars, node_chars=node_chars, sig_depth=sig_depth)

    async def goto(self, url):
        """Navigate this tab to url, wait for it to settle, store the rendered HTML on page.html and return it.
        Read it with page.view() afterwards."""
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
        return self.html

    async def view(self):
        """Async. THE way to read this page: stamps every actionable element with an inline data-mark="K" (act on it
        with page.click(K) / page.fill(K, value) / page.submit_form(K, ...)) and returns a lightly cleaned HTML view
        that KEEPS the structure. Dead tags (script/style/...) are dropped; chrome (nav/header/aside/footer), oversized
        non-interactive subtrees, and the tails of long repeated lists are FOLDED into self-documenting
        [ …+91 more tr · page.expand('f5') … ] placeholders — nothing is lost, the call to re-open each is written
        inside it. Re-run after any navigation (marks and fold ids are reassigned each call)."""
        await self._page.evaluate(MARKS_JS)
        self.html = await self._page.content()
        self.url = self._page.url
        self._registry = {}
        text, self._next_id = fold_html(self.html, self._registry, 1, params=self.fold_params)
        return text

    async def expand(self, filter_id):
        """Re-open the subtree hidden behind a [ …collapsed … page.expand('fN') … ] placeholder from the last view().
        Returns it as the same folded view (its own oversized children stay folded, with fresh ids appended). Marks
        inside it are still live, so you can act on them by number right away."""
        key = f"f{str(filter_id).lstrip('f')}"
        if key not in self._registry:
            raise KeyError(f"no folded section {key} (call view() first; fold ids change after navigation)")
        text, self._next_id = fold_html(self._registry[key], self._registry, self._next_id, fold_top=False, params=self.fold_params)
        return text

    def html_summary(self):
        """Tags / ids / classes / useful links / forms summary of this page."""
        return page_summary(self.html)

    async def accessibility_tree(self, limit=400):
        """Async. A compact ARIA/accessibility view of this page — its semantic structure (banner, navigation, main,
        headings, links with /url, buttons, inputs) as indented 'role "name"' lines. Good to grasp the page layout."""
        snapshot = await self._page.locator("body").aria_snapshot()
        return "\n".join(snapshot.splitlines()[:limit]) or "[empty accessibility tree]"

    def snippet(self, patterns=None, start=None, width=300, max_hits=3):
        """Condensed view of this page's raw HTML: ~width chars around every occurrence of patterns (a substring or a
        list[str]), skipped regions elided as (...N chars...), max_hits per pattern. Or start=N for a plain slice."""
        return snippet(self.html, patterns, start, width, max_hits)

    async def click(self, mark_id):
        """Click the element numbered mark_id (the data-mark from the last view()), firing its handler in the page.
        Returns the refreshed view(); the page also becomes page.html."""
        locator = self._page.locator(f'[data-mark="{mark_id}"]')
        if await locator.count() == 0:
            raise ValueError(f"no mark {mark_id} on this page — call view() (numbers change after navigation)")
        await locator.first.evaluate("el => { el.focus(); el.click(); }")
        await self._page.wait_for_timeout(800)
        return await self.view()

    async def fill(self, mark_id, value):
        """Type value into the input/textarea numbered mark_id (the data-mark from the last view()), then return the
        refreshed view() — anything the input just revealed (e.g. an autocomplete suggestion) shows up in it."""
        locator = self._page.locator(f'[data-mark="{mark_id}"]')
        if await locator.count() == 0:
            raise ValueError(f"no mark {mark_id} on this page — call view() first")
        if not await locator.first.is_editable():
            raise ValueError(f"mark {mark_id} is readonly/disabled")
        await locator.first.fill(str(value))
        await self._page.wait_for_timeout(400)
        return await self.view()

    async def submit_form(self, mark_id, **field_values):
        """Fill field_values (e.g. passe="...") into the form numbered mark_id and submit it. The browser includes the
        form's hidden CSRF tokens automatically — you do not replay them. Returns the refreshed view()."""
        form = self._page.locator(f'form[data-mark="{mark_id}"]')
        if await form.count() == 0:
            raise ValueError(f"no form with mark {mark_id} — call view() first")
        for name, value in field_values.items():
            await form.locator(f'[name="{name}"]').first.fill(str(value))
        await form.first.evaluate("f => f.requestSubmit ? f.requestSubmit() : f.submit()")
        await self._page.wait_for_timeout(1000)
        return await self.view()

    async def post(self, data, action=None):
        """Submit a form-encoded POST (authenticated) to action (defaults to this page's URL). The response becomes
        this page's content: page.html is updated, so inspect it afterwards with page.view()/page.snippet(). Also
        returned. A relative or #fragment action is resolved against this page's URL."""
        target = urljoin(self.url, (action or self.url).split("#")[0])
        response = await self._page.context.request.post(target, form=data)
        self.html = await response.text()
        self.url = target
        return self.html

    async def screenshot(self, path="files/shot.png", selector=None):
        """Save a PNG screenshot and return its path. With selector, clip to that element. Feed it to
        ask_vision(files=[...]) when the information you need is only visible — shapes, colors, geometry, a
        control's position — and not in the DOM."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        target = self._page.locator(selector).first if selector else self._page
        await target.screenshot(path=path)
        return path

    async def center(self, mark_id):
        """Page-pixel center (x, y) of mark_id — the coordinate space of document.elementFromPoint and the mouse."""
        box = await self._page.locator(f'[data-mark="{mark_id}"]').first.bounding_box()
        if box is None:
            raise ValueError(f"mark {mark_id} has no box (not visible) — call view() first")
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    async def drag(self, from_mark, to_mark):
        """Drag element from_mark onto element to_mark with a real mouse press-move-release. Re-run view()
        afterwards."""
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

    async def download(self, url, dest):
        """Download url with the authenticated context and save it to dest."""
        response = await self._page.context.request.get(url)
        body = await response.body()
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return f"saved {len(body)} bytes to {dest}"


class BrowserV2:
    """The browser — open tabs with `page = await browser.new_page(url)`."""

    def __init__(self, context):
        self._context = context

    async def new_page(self, url=None):
        """Open a tab sharing the session (navigate to url if given) and return a BrowserPageV2. USE ITS METHODS —
        do NOT run BeautifulSoup or regex over page.html yourself:
            await page.view()  ->  lightly cleaned HTML that KEEPS the structure; noisy/oversized/chrome subtrees are
                                   folded to [ …page.expand('fN')… ] placeholders; actionable elements carry inline
                                   data-mark="K". Re-run after any navigation. THE way to read a page.
            await page.expand('fN')  ->  re-open the subtree behind a [ …page.expand('fN')… ] placeholder
            await page.click(k)  ->  real click on mark k (links, buttons, JS handlers); returns the refreshed view()
            await page.fill(k, value)  ->  type value into input mark k; returns the refreshed view()
            await page.submit_form(k, field=value)  ->  fill fields into form k and submit it (CSRF auto-included)
            await page.drag(from_k, to_k)  ->  real mouse drag of mark from_k onto mark to_k (draggable/sortable/DnD)
            await page.drag_xy(x1, y1, x2, y2)  ->  raw mouse drag in page pixels (canvas drawing, vision-grounded targets)
            await page.screenshot(selector=...)  ->  save a PNG of the page and return its path (feed to ask_vision(files=[...]))
            page.html_summary()  ->  tags / ids / classes / useful links / forms
            await page.accessibility_tree()  ->  ARIA semantic tree (roles, names, /url) of the page layout
            page.snippet(patterns="..." or ["a","b"])  ->  context around every occurrence in page.html (gaps elided)
            await page.goto(url)  ->  navigate this tab
            await page.post(data, action)  ->  low-level form POST (prefer submit_form); response becomes page.html
            await page.download(url, dest)  ->  save a file
            page.html  ->  the page's rendered HTML, a str ; page.url  ->  this tab's current URL
        Open several pages for parallel sub-agents — each is independent."""
        page = BrowserPageV2(await self._context.new_page())
        if url is not None:
            await page.goto(url)
        return page

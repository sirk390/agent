import asyncio
import importlib.util
import inspect
import itertools
import os
import platform
import re
import time
from datetime import datetime, timedelta
from io import StringIO

from llm import Chat, DEFAULT_MODEL
from utils import execute_python, format_stats, installed_packages, parse_duration

CLOCK_RESOLUTION_MARGIN = 0.02

CODE_BLOCK_RE = re.compile(r"^[ \t]*<run_code(?P<attrs>[^>]*)>(?P<code>.*?)</run_code>", re.DOTALL | re.MULTILINE)
RUN_AGENT_RE = re.compile(r"^[ \t]*<run_agent(?P<attrs>[^>]*)>(?P<task>.*?)</run_agent>", re.DOTALL | re.MULTILINE)
ATTR_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^\s>]+))')




def parse_attrs(text):
    return {name: quoted or bare for name, quoted, bare in ATTR_RE.findall(text)}


def parse_namespace_names(text):
    return [name.strip() for name in text.split(",") if name.strip()]

SYSTEM = """You are an AI agent that solves tasks by writing, running Python code, and starting subagents.

Each reply is either one or more <run_code> blocks, <run_agent> blocks OR plain text to wait while background blocks and sub-agents keep working. Run code like this:
<run_code id="print1" timeout="30s" monitor="5s">
print("result")
</run_code>
Only what you print comes back to you. Opening-tag attributes: timeout (e.g. timeout=30s, default 10s), id (label echoed on the result), monitor (gap between status updates while the block runs, e.g. monitor=5s).

Results return as <run_code_result id=... duration=...>...</run_code_result>. A block with monitor also streams while it runs, every <monitor> interval: <running id=... current=...s now=HH:MM:SS deadline=HH:MM:SS>partial output</running> — only a status update; the block runs on its own, you need not poll it. Reply in plain text to let it keep going; left alone it runs to its deadline then is auto-killed [timed out].

Rules:
- Work in SMALL steps: each block makes a little progress and prints what you learned, then stops so you react. D
- code_block's share one persistent namespace (variables, imports, functions persist) and run concurrently while you read updates.
- Your code runs inside an asyncio loop: use top-level await directly
- Prefer your provided tools (listed in Environment below, with their descriptions) over reimplementing what they already do: if a tool extracts, parses, or submits something, call it instead of hand-rolling it. In particular, do NOT regex raw HTML to find links/forms/fields when a tool already lists them — that is brittle and is the main reason agents fail to navigate.
- self.compact_knowledge("...") replaces your whole history with that content sent in argument. Use this to be more focused for the task and forget about unnecessary details (like non relevant search results or parts of HTML file no longer useful). Keep every precise detail you still need: your task, what you tried and don't need to try again, exact URLs, values, file paths, deductions, the item you're on, the next steps — either written out in it or saved to a files/xxx.json it names (large data you'll reuse is better in a file).
- When the task is fully solved and nothing of yours is still running, reply in plain text with no block — that text is your final answer.

Sub-agents — offload work to a FRESH agent with its own separate context:
	- Start one directly with <run_agent name="sub" namespace="browser" role="..." monitor="30s">task text</run_agent>. It returns instantly; the final answer comes back by itself as <agent_result name=...>...</agent_result>, and monitor="30s" streams <agent_status name=...>...</agent_status> heartbeats while it works.
	- namespace lists the objects its code needs by name from your current namespace; role="..." says what it is FOR and may do — above all whether it delegates further or does the work itself, so write it explicitly; context="..." seeds it with what an earlier agent learned so it doesn't re-derive it. It sees your role and the whole chain of roles above it.
	- self.cost() is your own {context, generated, cost, seconds}. DELEGATE any sub-task whose main cost is READING content you don't already have (browsing pages, scanning big/unfamiliar files, exploring an API, trawling logs) — the sub-agent returns ONLY the distilled result. Pulling raw content into your own context to read it is the single biggest thing that makes you slow and expensive.

Worked example — delegate, wait correctly, then act on the result:
	[you reply]
	<run_agent name="scout" namespace="browser" monitor="30s" role="Worker: read the page yourself and return ONLY the distilled list.">
	Read https://site/list and return the unsolved items as a list of dicts.
	</run_agent>
	[you reply]    Waiting for scout.                                ← waiting is just plain text, NO block
	[you receive]  <agent_status name=scout elapsed=30s>[scout · 3k ctx · …] running b2: parsing the page</agent_status>
	[you reply]    Scout is parsing, still waiting.
	[you receive]  <agent_result name=scout duration=78s>[{…}, {…}, …]</agent_result>
	[you reply]    <run_agent name="solve1" namespace="browser" monitor="30s" context="what scout found" role="Worker: solve it, return the value.">
				   Solve item #1 and return its secret value.
				   </run_agent>

"""

DEFAULT_ROLE = ("the top-level COORDINATOR. Organise the work intelligently so your OWN context stays lean: hold the "
                "plan and the overview, and delegate the heavy, context-hungry parts — anything that means reading a "
                "lot (browsing pages, scanning files, parsing, trawling) — to sub-agents grouped by type of task, each "
                "returning only the distilled result. Quick, cheap steps you can just do yourself when that's faster "
                "than spawning an agent. What to avoid: pulling large raw content into your own context, and handling "
                "items one by one when one sub-agent could take a whole batch and hand back a summary.")

WORKER_FALLBACK = "a worker: do the task you were given directly with your tools and return a concise, distilled result to your caller."

def build_system(namespace, role, parent_roles):
    """The agent's system prompt. With AGENT_MINIMAL_SYSTEM=1 the big SYSTEM block that explains the
    <run_code>/<run_agent> format is dropped, keeping only role and environment — for models fine-tuned to know
    the format intrinsically (see --drop-system in train_qlora.py)."""
    parts = [] if os.environ.get("AGENT_MINIMAL_SYSTEM") == "1" else [SYSTEM]
    if parent_roles:
        chain = "\n".join(f"  {i}. {parent}" for i, parent in enumerate(parent_roles))
        parts.append(f"You are a sub-agent in a hierarchy. The agents above you, outermost first, hold these roles:\n{chain}")
    parts.append(f"Your role — what you are here to do and what you may do: {role or WORKER_FALLBACK}")
    parts.append(f"Environment:\n{system_info()}{describe_namespace(namespace)}")
    return "\n".join(parts)


def system_info():
    lines = [
        f"Runtime: Python {platform.python_version()} on {platform.system()} {platform.release()}",
        f"CPU cores: {os.cpu_count()}",
    ]
    if importlib.util.find_spec("psutil"):
        import psutil

        memory = psutil.virtual_memory()
        lines.append(f"RAM: {memory.available // 1024**3} GB available of {memory.total // 1024**3} GB")
    lines.append("Top-level installed packages: " + ", ".join(installed_packages()))
    return "\n".join(lines)


def describe_namespace(namespace):
    if not namespace:
        return ""
    lines = ["", "These objects are already available by name in your code (no import needed):"]
    for name, value in namespace.items():
        lines.append(f"- {describe_object(name, value)}")
    return "\n".join(lines)


def describe_object(name, value):
    if callable(value):
        prefix = "async " if inspect.iscoroutinefunction(value) else ""
        return f"{prefix}{name}{inspect.signature(value)}: {inspect.getdoc(value) or ''}"
    if type(value).__module__ != "builtins":
        methods = [(attr, getattr(value, attr)) for attr in dir(value) if not attr.startswith("_") and callable(getattr(value, attr, None))]
        if methods:
            doc = inspect.getdoc(value)
            header = f"{name}: {type(value).__name__}" + (f" — {doc.splitlines()[0]}" if doc else "")
            return "\n".join([header] + [f"    {'async ' if inspect.iscoroutinefunction(method) else ''}{name}.{attr}{describe_signature(method)}: {inspect.getdoc(method) or ''}" for attr, method in methods])
    preview = repr(value)
    if len(preview) > 80:
        preview = preview[:80] + "…"
    return f"{name}: {type(value).__name__} = {preview}"


def describe_signature(method):
    try:
        return str(inspect.signature(method))
    except (TypeError, ValueError):
        return "(...)"


class CodeBlock:
    counter = itertools.count(1)

    @classmethod
    def find_all(cls, message):
        blocks = []
        for match in CODE_BLOCK_RE.finditer(message):
            attrs = parse_attrs(match.group("attrs"))
            monitor = parse_duration(attrs["monitor"]) if "monitor" in attrs else None
            blocks.append(cls(match.group("code"), attrs.get("id"), parse_duration(attrs.get("timeout")), monitor))
        return blocks

    def __init__(self, code, id, timeout, monitor):
        self.code = code
        self.id = id or f"b{next(CodeBlock.counter)}"
        self.timeout = timeout
        self.monitor = monitor
        self.task = None
        self.buffer = None
        self.start = None
        self.deadline = None
        self.started_at = None
        self.next_tick = None
        self.result_suffix = ""

    def launch(self, namespace, display, name, on_progress):
        self.display = display
        self.name = name
        self.buffer = StringIO()
        self.start = time.time()
        self.deadline = time.time() + self.timeout
        self.started_at = datetime.now()
        self.task = asyncio.create_task(self.run(namespace, on_progress))

    def cancel(self):
        if self.task and not self.task.done():
            self.result_suffix = "[cancelled]"
            self.task.cancel()

    def is_running(self):
        return not self.task.done()

    async def run(self, namespace, on_progress):
        python_task = asyncio.create_task(execute_python(self.code, namespace, self.buffer))
        try:
            while not python_task.done():
                timeout = self.deadline - time.time()
                if self.monitor:
                    timeout = min(timeout, self.monitor)
                await asyncio.wait([python_task], timeout=max(0, timeout) + CLOCK_RESOLUTION_MARGIN)
                if python_task.done():
                    break
                if time.time() >= self.deadline:
                    self.result_suffix = "[timed out]"
                    python_task.cancel()
                    await asyncio.wait([python_task])
                else:
                    self.display.event("progress", name=self.name, id=self.id, current=time.time() - self.start, output=self.output)
                    on_progress(self.format())
            self.display.event("finished", name=self.name, id=self.id, duration=time.time() - self.start, cancelled=bool(self.result_suffix), output=self.output)
            elapsed = time.time() - self.start
            return f"<run_code_result id={self.id} duration={elapsed:.2f}s>\n{self.output}\n</run_code_result>\n"
        except asyncio.CancelledError:
            if not python_task.done():
                python_task.cancel()
                await asyncio.wait([python_task])
            raise

    @property
    def output(self):
        return self.buffer.getvalue() + self.result_suffix

    def format(self):
        elapsed = time.time() - self.start
        deadline = (self.started_at + timedelta(seconds=self.timeout)).strftime("%H:%M:%S")
        clock = datetime.now().strftime("%H:%M:%S")
        return f"<running id={self.id} current={elapsed:.0f}s now={clock} deadline={deadline}>\n{self.buffer.getvalue()}\n</running>\n"


def extract_code_blocks(message):
    return CodeBlock.find_all(message)


def first_line(text):
    stripped = text.strip()
    return stripped.splitlines()[0][:80] if stripped else ""


class AgentDisplay:
    """Everything an Agent reports flows through one method: event(type, **fields). The base is a no-op.
    Event types and their fields:
      system(name, prompt) · sent(name, message, count) · replied(name, message, stats, latency)
      launched(name, id, timeout, monitor, code) · progress(name, id, current, output)
      finished(name, id, duration, cancelled, output) · cancelled(name, label) · failed(name, message)"""

    def event(self, type, **fields):
        pass


class DispatchDisplay(AgentDisplay):
    """For renderers: routes each event to a same-named method (def launched(self, name, id, ...)) if defined,
    ignoring event types the subclass doesn't care about."""

    def event(self, type, **fields):
        handler = getattr(self, type, None)
        if callable(handler):
            handler(**fields)


class FanoutDisplay(AgentDisplay):
    """Sends every event to several displays at once, e.g. a console renderer plus a JSONL recorder."""

    def __init__(self, displays):
        self.displays = displays

    def event(self, type, **fields):
        for display in self.displays:
            display.event(type, **fields)


class Agent:
    """Conversation loop, code-block runtime, and API exposed to code the LLM writes."""

    @classmethod
    def find_all(cls, message):
        agents = []
        for match in RUN_AGENT_RE.finditer(message):
            attrs = parse_attrs(match.group("attrs"))
            agent = cls(name=attrs.get("name", "sub"), role=attrs.get("role", ""), context=attrs.get("context", ""))
            agent.assignment = match.group("task").strip()
            agent.namespace_names = parse_namespace_names(attrs.get("namespace", ""))
            agent.monitor = attrs.get("monitor", "")
            agents.append(agent)
        return agents

    def __init__(self, chat=None, namespace=None, display=None, role=DEFAULT_ROLE, parent_roles=None, depth=0, max_depth=3, name="main", context=""):
        self.chat = chat
        self.display = display or AgentDisplay()
        self.role = role
        self.parent_roles = parent_roles or []
        self.depth = depth
        self.max_depth = max_depth
        self.name = name
        self.context = context
        self.last_activity = "starting"
        self.intro = f"Context handed to you by your caller — use it, do not re-derive it:\n{context}\n\n" if context else ""
        self.namespace = {**(namespace or {}), "asyncio": asyncio, "self": self}
        self.base_names = set(self.namespace)
        self.namespace_names = []
        self.namespace_values = {}
        self.assignment = ""
        self.monitor = ""
        self.code_blocks = {}
        self.sub_agents = []
        self.pending = []
        self.inbox = []
        self.wake = asyncio.Event()
        self.task = None
        self.start = None
        self.monitor_interval = None
        self._parent_on_progress = None
        self.supervisor = None
        self.result_value = None

    def on_progress(self, report):
        self.pending.append(report)
        self.wake.set()

    async def llm_says(self, reply):
        try:
            code_blocks = CodeBlock.find_all(reply)
            agents = Agent.find_all(reply)
        except Exception as error:
            code_blocks, agents = [], []
            self.last_activity = f"bad tag attributes: {error}"
            self.pending.append(f"<error>Could not parse the attributes of your <run_code>/<run_agent> tags: {error}. "
                                f"Fix the malformed attribute and resend; nothing was run.</error>\n")

        for block in code_blocks:
            self.start_code_block(block)

        for agent in agents:
            try:
                self.start_agent(agent)
            except Exception as error:
                self.last_activity = f"could not start sub-agent {agent.name}: {error}"
                self.pending.append(f"<error name={agent.name}>Could not start this sub-agent: {error}</error>\n")

        if not code_blocks and not agents and ("<run_code" in reply or "<run_agent" in reply):
            self.last_activity = "truncated reply: unclosed tag"
            self.pending.append("<error>Your reply was cut off: it opens a <run_code>/<run_agent> tag but never closes it, "
                                "so nothing ran. Resend a complete, closed block.</error>\n")

        if not self.code_blocks and not self.sub_agents and not self.pending:
            return None
        tasks = [block.task for block in self.code_blocks.values()] + [agent.task for agent in self.sub_agents]
        if not self.pending and tasks:
            self.wake.clear()
            waker = asyncio.ensure_future(self.wake.wait())
            await asyncio.wait([*tasks, waker], return_when=asyncio.FIRST_COMPLETED)
            waker.cancel()
        await asyncio.sleep(0)

        parts, self.pending = self.pending, []
        parts.extend(self.remove_completed_code_blocks())
        parts.extend(self.remove_completed_subagents())

        notes, self.inbox = self.inbox, []
        parts.extend(f"<steer>{note}</steer>\n" for note in notes)
        return "".join(parts)

    def steer(self, text):
        self.inbox.append(text)

    def start_code_block(self, block):
        if block.id in self.code_blocks and self.code_blocks[block.id].is_running():
            self.last_activity = f"failed: id={block.id} already running"
            self.display.event("failed", name=self.name, message=f"id={block.id} already running, not restarted")
            self.pending.append(
                f"<error id={block.id}>already running, not restarted; reply in plain text to wait for it</error>\n"
            )
            return
        block.launch(self.namespace, self.display, self.name, self.on_progress)
        self.last_activity = f"running {block.id}: {first_line(block.code)}"
        self.display.event("launched", name=self.name, id=block.id, timeout=block.timeout, monitor=block.monitor, code=block.code)
        self.code_blocks[block.id] = block

    def remove_completed_code_blocks(self):
        results = []
        for block_id, block in list(self.code_blocks.items()):
            if block.task.done():
                self.last_activity = f"block {block.id} finished"
                results.append(block.task.result())
                del self.code_blocks[block_id]
        return results

    def remove_completed_subagents(self):
        results = []
        for agent in list(self.sub_agents):
            if agent.task.done():
                results.append(agent.task.result())
                self.sub_agents.remove(agent)
        return results

    def start_agent(self, agent):
        if self.depth >= self.max_depth:
            raise RuntimeError(f"max delegation depth {self.max_depth} reached — do this part yourself instead of delegating")
        taken = {child.name for child in self.sub_agents}
        base, suffix = agent.name, 2
        while agent.name in taken:
            agent.name = f"{base}{suffix}"
            suffix += 1
        namespace = agent.namespace_values or {name: self.namespace[name] for name in agent.namespace_names}
        child = create_agent(namespace=namespace, display=self.display, role=agent.role, parent_roles=self.parent_roles + [self.role], depth=self.depth + 1, max_depth=self.max_depth, name=agent.name, context=agent.context, model=getattr(self.chat, "model", None))
        child.start_task(agent.assignment, parse_duration(agent.monitor) if agent.monitor else None, self.on_progress, supervisor=self)
        self.sub_agents.append(child)
        return child

    def shutdown(self):
        for block in list(self.code_blocks.values()):
            block.cancel()
        for agent in self.sub_agents:
            if not agent.task.done():
                agent.task.cancel()

    def start_task(self, task, monitor, on_progress, supervisor=None):
        """Starts this agent as a background sub-agent and returns self as the control handle."""
        self.supervisor = supervisor or self.supervisor
        self.start = time.time()
        self.monitor_interval = monitor
        self._parent_on_progress = on_progress
        self.result_value = None
        self.task = asyncio.create_task(self.run(task, monitor=monitor, on_progress=on_progress))
        return self

    async def run(self, task, max_messages=200, monitor=None, on_progress=None):
        if on_progress is None:
            return await self._run_conversation(task, max_messages)

        agent_task = asyncio.create_task(self._run_conversation(task, max_messages))
        try:
            while not agent_task.done():
                await asyncio.wait([agent_task], timeout=monitor)
                if not agent_task.done() and monitor:
                    on_progress(f"<agent_status name={self.name} elapsed={time.time() - self.start:.0f}s>\n{self.status()}\n</agent_status>\n")
        except asyncio.CancelledError:
            if not agent_task.done():
                agent_task.cancel()
                await asyncio.wait([agent_task])
            raise

        if agent_task.cancelled():
            body = "[cancelled]"
        elif agent_task.exception():
            body = f"[failed] {agent_task.exception()!r}"
        else:
            self.result_value = agent_task.result()
            body = self.result_value
        return f"<agent_result name={self.name} duration={time.time() - self.start:.0f}s>\n{body}\n</agent_result>\n"


    async def _run_conversation(self, task, max_messages=200):
        try:
            message = self.intro + task
            for _ in range(max_messages):
                self.last_activity = f"thinking: {first_line(message)}"
                reply = await self.chat.send(message)
                self.last_activity = f"replied: {first_line(reply)}"
                events = await self.llm_says(reply)
                if events is None:
                    return reply
                message = events + self.context_note()
            raise RuntimeError(f"Task unfinished after {max_messages} messages")
        finally:
            self.shutdown()


    def done(self):
        return self.task is None or self.task.done()

    def result(self):
        if self.result_value is not None:
            return self.result_value
        if self.task is None:
            return None
        return self.task.result()

    def cancel(self):
        """Cancels this sub-agent."""
        self.display.event("cancelled", name=self.name, label="cancelled by caller")
        if self.task is not None:
            self.task.cancel()

    def new_task(self, task):
        """Asks a follow-up that continues this sub-agent's existing context and namespace."""
        if self.task is not None and not self.task.done():
            raise RuntimeError(f"sub-agent '{self.name}' is still working; wait for its result before new_task")
        self.last_activity = "starting"
        self.start_task(task, self.monitor_interval, self._parent_on_progress)
        self.supervisor.sub_agents.append(self)
        return self

    def namespace_note(self):
        items = []
        for name, value in self.namespace.items():
            if name in self.base_names or name.startswith("_") or inspect.ismodule(value):
                continue
            descr = type(value).__name__
            if isinstance(value, (str, bytes, list, dict, tuple, set)):
                descr += f"({len(value)})"
            items.append(f"{name}:{descr}")
        return f" vars=[{', '.join(items[:25])}]" if items else ""

    def context_note(self):
        note = f"<status context_tokens={self.chat.context} spent=${self.chat.cost:.4f} last_reply={self.chat.last_latency:.1f}s{self.namespace_note()}/>\n"
        if self.chat.context > 16000:
            note += ('<reminder>Your context is growing and every turn now costs more. Call '
                     'self.compact_knowledge("...") NOW, before your next action — pass a SELF-CONTAINED summary that '
                     'keeps every exact URL, file path you created, value/credential/deduction found, the item you are '
                     'on and the next step. Everything you leave out is GONE. Do it this turn, not in a few turns.</reminder>\n')
        return note

    def compact_knowledge(self, summary):
        """Replaces your whole working context with `summary`, keeping what you learned but dropping the raw
        history to free context. Put every fact, decision and next step you still need into it — the rest is lost."""
        self.chat.compact(summary)

    def cancel_subagents(self):
        """Cancels every sub-agent you spawned that is still running."""
        alive = [agent for agent in self.sub_agents if not agent.task.done()]
        self.display.event("cancelled", name=self.name, label=f"cancel_subagents ({len(alive)} running)")
        for agent in alive:
            agent.task.cancel()

    def run_agent(self, task, name="sub", role="", context="", namespace=None, monitor=""):
        """Starts task in a fresh background sub-agent (its own context) with the given role (what it is for and may
        do) and returns its handle instantly — never await it. Its final answer arrives by itself as
        <agent_result name=...>; monitor="30s" streams <agent_status> heartbeats while it works. namespace={...}
        gives it the tools/objects its code needs; context="..." seeds it with what an earlier agent learned so it
        doesn't start from scratch."""
        agent = Agent(name=name, role=role, context=context)
        agent.assignment = task
        agent.namespace_names = list((namespace or {}).keys())
        agent.namespace_values = namespace or {}
        agent.monitor = monitor
        return self.start_agent(agent)

    def cost(self):
        """Resource use so far: {context, generated, cost, seconds}. Works on yourself (self.cost()) or a handle."""
        return self.chat.stats

    def status(self):
        return f"[{self.name} - {format_stats(self.chat.stats)}] {self.last_activity}"

def create_agent(functions=None, namespace=None, display=None, role=DEFAULT_ROLE, parent_roles=None, depth=0, max_depth=3, name="main", context="", model=None):
    """Wires a production agent together: system prompt, LLM chat, runtime namespace, and display."""
    os.makedirs("files", exist_ok=True)
    parent_roles = parent_roles or []
    tools = {**(namespace or {}), **(functions or {})}
    display = display or AgentDisplay()
    chat = Chat(build_system(tools, role, parent_roles), display=display, name=name, model=model or DEFAULT_MODEL)
    return Agent(chat=chat, namespace=tools, display=display, role=role, parent_roles=parent_roles, depth=depth, max_depth=max_depth, name=name, context=context)


if __name__ == "__main__":
    from display import RichDisplay

    repo_files = ["agent.py", "utils.py", "test_agent.py", "display.py", "llm.py", "CLAUDE.md", "AGENTS.md"]

    async def read_repo_file(path):
        if path not in repo_files:
            raise ValueError(f"allowed files: {repo_files}")
        with open(path, encoding="utf-8") as f:
            return f.read()

    example_tasks = {
        "contract": """
Use <run_agent> to split this review into two sub-agents. Give both namespace="read_repo_file,repo_files".
1. One sub-agent should inspect agent.py and report the exact runtime contract for <run_code> and <run_agent>: parsing, launch path, result format, monitor behavior, and cancellation behavior.
2. One sub-agent should inspect test_agent.py, utils.py, and CLAUDE.md and report where tests or guidelines do not cover that contract.
Then combine their <agent_result> outputs into a concrete review: what is coherent, what is under-tested, and the next two tests/refactors you would do.
""",
        "concurrency": """
Use <run_agent> to split this investigation into two sub-agents. Give both namespace="read_repo_file,repo_files".
1. One sub-agent should inspect CodeBlock in agent.py and explain the lifecycle of a code block from parsing to final <run_code_result>, including timeout and monitor updates.
2. One sub-agent should inspect utils.py and test_agent.py and decide whether concurrent code blocks can safely capture stdout/stderr without mixing outputs.
Then combine their <agent_result> outputs into a short technical conclusion with evidence and any remaining race-condition risk.
""",
        "tag": """
Use <run_agent> to split this feature audit into two sub-agents. Give both namespace="read_repo_file,repo_files".
1. One sub-agent should inspect all code paths related to <run_agent>, from Agent.find_all to Agent.start_agent and Agent.run.
2. One sub-agent should inspect SYSTEM and tests to verify what the LLM is told versus what the implementation actually supports.
Then combine their <agent_result> outputs into a precise answer: supported attributes, unsupported-but-documented behavior, documented-but-untested behavior, and one minimal patch recommendation.
""",
    }

    agent = create_agent(
        namespace={
            "read_repo_file": read_repo_file,
            "repo_files": repo_files,
        },
        display=RichDisplay(),
    )
    asyncio.run(
        agent.run(
            example_tasks[os.environ.get("AGENT_EXAMPLE", "contract")]
        )
    )

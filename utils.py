import ast
import contextvars
from contextlib import contextmanager
import inspect
import re
import sys
import traceback
from importlib import metadata

DEFAULT_TIMEOUT = 10

OUTPUT = contextvars.ContextVar("output", default=None)


class ContextOutputWriter:
    """File-like stdout/stderr proxy.

    sys.stdout is process-global, but run_code blocks can execute concurrently.
    The proxy stays installed globally and uses a ContextVar so each async task
    writes to its own block buffer.
    """

    def __init__(self, fallback):
        self.fallback = fallback

    def write(self, text):
        output = OUTPUT.get()
        if output:
            return output.write(text)
        return self.fallback.write(text)

    def flush(self):
        return self.fallback.flush()

for stream in (sys.__stdout__, sys.__stderr__):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def ensure_context_output():
    if not isinstance(sys.stdout, ContextOutputWriter):
        sys.stdout = ContextOutputWriter(sys.stdout)
    if not isinstance(sys.stderr, ContextOutputWriter):
        sys.stderr = ContextOutputWriter(sys.stderr)


@contextmanager
def capture_output(buffer):
    ensure_context_output()
    token = OUTPUT.set(buffer)
    try:
        yield
    finally:
        OUTPUT.reset(token)


def installed_packages():
    """Top-level packages as ['name==version', ...]: those required by no other installed distribution."""
    distributions = list(metadata.distributions())
    required = set()
    for dist in distributions:
        for requirement in dist.requires or []:
            match = re.match(r"[A-Za-z0-9._-]+", requirement)
            if match:
                required.add(match.group(0).lower().replace("_", "-"))
    leaves = {
        f"{dist.name}=={dist.version}"
        for dist in distributions
        if dist.name and dist.name.lower().replace("_", "-") not in required
    }
    return sorted(leaves, key=str.lower)


def parse_duration(text):
    """Parses '10s', '2m', '500ms' or a bare number of seconds into a float of seconds."""
    if not text:
        return DEFAULT_TIMEOUT
    text = text.strip().lower()
    if text.endswith("ms"):
        return float(text[:-2]) / 1000
    if text.endswith("s"):
        return float(text[:-1])
    if text.endswith("m"):
        return float(text[:-1]) * 60
    return float(text)


def format_stats(stats):
    return f"{stats['context'] // 1000}k ctx · {stats['generated']} out · {stats['seconds']:.0f}s · ${stats['cost']:.4f}"


async def execute_python(code, namespace, buffer):
    """Runs code (top-level await allowed), streaming prints into buffer so callers can read partial output.

    Runs until completion or until the caller cancels the task; the Agent owns per-block deadlines (and can
    extend them). A purely synchronous block runs to completion before any cancellation can take effect.
    """
    with capture_output(buffer):
        try:
            result = eval(compile(code, "<run_code>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)
            if inspect.iscoroutine(result):
                await result
        except Exception:
            traceback.print_exc(file=buffer)

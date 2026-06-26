import sys
from pathlib import Path

from rich.box import DOUBLE
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from agent import DispatchDisplay
from utils import format_stats


class RichDisplay(DispatchDisplay):
    def __init__(self):
        self.console = Console(file=sys.__stdout__)

    def system(self, name, prompt):
        self.console.print(
            Panel(
                Text(prompt.strip(), style="dim"),
                title=f"{name} system prompt",
                title_align="left",
                border_style="dim cyan",
                box=DOUBLE,
            )
        )

    def sent(self, name, message, count):
        self.console.print(
            Panel(
                Text(message.strip() or "(empty)"),
                title=f"{name} → sent to LLM",
                subtitle=f"{count} messages",
                title_align="left",
                subtitle_align="right",
                border_style="blue",
            )
        )

    def replied(self, name, message, stats, latency):
        self.console.print(
            Panel(
                Text(message.strip()),
                title=f"{name} ← LLM reply",
                subtitle=f"{latency:.1f}s · {format_stats(stats)}",
                title_align="left",
                subtitle_align="right",
                border_style="green",
            )
        )

    def launched(self, name, id, timeout, monitor, code):
        monitor = f"  monitor={monitor:g}s" if monitor else ""
        self.console.print(Text(f"▶ {name} launch  id={id}  timeout={timeout:g}s{monitor}", style="bold yellow"))

    def progress(self, name, id, current, output):
        self.console.print(Text(f"⏱ {name} progress  id={id}  current={current:.0f}s", style="magenta"))

    def finished(self, name, id, duration, cancelled, output):
        style, tag = ("bold red", "  [cancelled]") if cancelled else ("bold green", "")
        self.console.print(Text(f"■ {name} done  id={id}  {duration:.2f}s{tag}", style=style))

    def cancelled(self, name, label):
        self.console.print(Text(f"✖ {name} {label}", style="bold red"))

    def failed(self, name, message):
        self.console.print(Text(f"⚠ {name} {message}", style="bold red"))


class FileDisplay(DispatchDisplay):
    """Logs the full trace (every message, reply, block and result) to a file. Combine with a console renderer
    via FanoutDisplay([FileDisplay(path), RichDisplay()])."""

    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.file.write("\n\n" + "#" * 100 + "\n# NEW RUN\n" + "#" * 100 + "\n")

    def write(self, text):
        self.file.write(text)
        self.file.flush()

    def system(self, name, prompt):
        self.write(f"\n{'#' * 100}\n{name} system prompt\n{'#' * 100}\n{prompt.strip()}\n")

    def sent(self, name, message, count):
        self.write(f"\n{'=' * 100}\n{name} → LLM  ({count} messages)\n{'=' * 100}\n{message.strip()}\n")

    def replied(self, name, message, stats, latency):
        self.write(f"\n--- {name} ← LLM  ({latency:.1f}s · {format_stats(stats)}) ---\n{message.strip()}\n")

    def launched(self, name, id, timeout, monitor, code):
        self.write(f"\n▶ {name} launch id={id} timeout={timeout:g}s\n{code.strip()}\n")

    def finished(self, name, id, duration, cancelled, output):
        tag = " [cancelled]" if cancelled else ""
        self.write(f"\n■ {name} done id={id} {duration:.2f}s{tag}\n{output.strip()}\n")

    def cancelled(self, name, label):
        self.write(f"✖ {name} {label}\n")

    def failed(self, name, message):
        self.write(f"⚠ {name} {message}\n")


def short_line(text, limit=120):
    line = " ".join(str(text).strip().split())
    if len(line) <= limit:
        return line
    return line[:limit - 3] + "..."


class HumanLog(DispatchDisplay):
    """Writes the full run as readable text to run.log. The machine-readable trace is JsonlRecorder's job."""

    def __init__(self, path):
        self.file = Path(path).open("a", encoding="utf-8")

    def write(self, text):
        self.file.write(text)
        self.file.flush()

    def system(self, name, prompt):
        self.write(f"\n{'#' * 100}\n{name} system prompt\n{'#' * 100}\n{prompt.strip()}\n")

    def sent(self, name, message, count):
        self.write(f"\n{'=' * 100}\n{name} -> LLM ({count} messages)\n{'=' * 100}\n{message.strip()}\n")

    def replied(self, name, message, stats, latency):
        self.write(f"\n--- {name} <- LLM ({latency:.1f}s | {format_stats(stats)}) ---\n{message.strip()}\n")

    def launched(self, name, id, timeout, monitor, code):
        self.write(f"\n> {name} launch id={id} timeout={timeout:g}s\n{code.strip()}\n")

    def finished(self, name, id, duration, cancelled, output):
        self.write(f"\n< {name} done id={id} {duration:.2f}s cancelled={cancelled}\n{output.strip()}\n")

    def cancelled(self, name, label):
        self.write(f"cancelled {name}: {label}\n")

    def failed(self, name, message):
        self.write(f"failed {name}: {message}\n")

    def close(self):
        self.file.close()


class ConciseDisplay(DispatchDisplay):
    def line(self, text):
        print(text, file=sys.__stdout__, flush=True)

    def system(self, name, prompt):
        self.line(f"[{name}] system ready ({len(prompt)} chars)")

    def sent(self, name, message, count):
        self.line(f"[{name}] -> LLM message {count} ({len(message)} chars)")

    def replied(self, name, message, stats, latency):
        self.line(f"[{name}] <- LLM {latency:.1f}s {format_stats(stats)}: {short_line(message)}")

    def launched(self, name, id, timeout, monitor, code):
        monitor = f" monitor={monitor:g}s" if monitor else ""
        self.line(f"[{name}] run_code start id={id} timeout={timeout:g}s{monitor}: {short_line(code)}")

    def progress(self, name, id, current, output):
        self.line(f"[{name}] run_code progress id={id} {current:.0f}s output={len(output)} chars")

    def finished(self, name, id, duration, cancelled, output):
        suffix = " cancelled" if cancelled else ""
        self.line(f"[{name}] run_code done id={id} {duration:.2f}s output={len(output)} chars{suffix}")

    def cancelled(self, name, label):
        self.line(f"[{name}] cancelled: {label}")

    def failed(self, name, message):
        self.line(f"[{name}] failed: {message}")

import json
from datetime import datetime
from pathlib import Path

from agent import AgentDisplay

CONTENT_FIELD = {"system": ("system", "prompt"), "sent": ("user", "message"), "replied": ("assistant", "message")}


class JsonlRecorder(AgentDisplay):
    """Records every display event to a JSONL file as one self-describing {seq, time, event, ...fields} line.
    Since every event now carries only scalar fields, recording is a single generic method. Incremental append
    means a run that times out still leaves a usable partial trace for trajectory mining."""

    def __init__(self, path):
        self.path = Path(path)
        self.seq = 0

    def event(self, type, **fields):
        self.seq += 1
        record = {"seq": self.seq, "time": datetime.now().isoformat(timespec="seconds"), "event": type, **fields}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_event(line):
    """One events.jsonl line as a dict, or None when the line is truncated/corrupt — a killed run or a sub-agent
    that crashed mid-write (e.g. a cp1252 stdout error on Windows) can leave a half-written final line."""
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def load_conversations(events_path):
    """Reads a run's events.jsonl and returns {agent_name: [{role, content}, ...]} in chat format,
    reconstructed from the system/sent/replied events the Chat layer emits per agent."""
    events = [event for event in map(parse_event, Path(events_path).read_text(encoding="utf-8").splitlines()) if event]
    conversations = {}
    for event in sorted(events, key=lambda item: item["seq"]):
        if event["event"] in CONTENT_FIELD:
            role, field = CONTENT_FIELD[event["event"]]
            conversations.setdefault(event["name"], []).append({"role": role, "content": event[field]})
    return conversations

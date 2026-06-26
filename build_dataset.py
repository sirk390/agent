import argparse
import json
from pathlib import Path

from trajectory import load_conversations


def read_json(path):
    """Reads JSON an agent wrote, tolerating the cp1252 encoding Windows uses when its code opens a file
    without specifying utf-8 (accented challenge titles otherwise raise UnicodeDecodeError)."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return json.loads(text)


def normalize_flag(entry):
    """One flags.json entry as a dict with a 'flag' key. Agents emit a bare string, a {flag, title|challenge}
    dict, or a list of those, so callers normalize before reading the flag value."""
    if isinstance(entry, str):
        return {"flag": entry}
    return entry


def run_flags(run_dir):
    """The flags an agent recorded for a run (empty if none). flags.json is whatever shape the agent chose:
    a single object or a list of objects/strings."""
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return []
    written = read_json(flags_path)
    entries = written if isinstance(written, list) else [written]
    return [flag for flag in map(normalize_flag, entries) if flag.get("flag")]


VALIDATION_MARKERS = ["valider ce challenge", "validate the challenge", "vous pouvez valider"]


def transcript_solved(run_dir):
    """Root-Me surfaces a validation message when a submitted password is correct. A run that reached it solved
    a challenge and is worth learning from even if the agent finished without ever writing flags.json."""
    text = (run_dir / "events.jsonl").read_text(encoding="utf-8", errors="ignore").lower()
    return any(marker in text for marker in VALIDATION_MARKERS)


def delegation_calls(run_dir, minimum=2):
    """True when the run's assistant turns issue at least `minimum` <run_agent> calls. Such a run demonstrates
    launching sub-agents — worth learning from for the delegation syntax even when it solved nothing. Counts only
    assistant turns, since every agent's system prompt also contains <run_agent> in its examples."""
    calls = sum(
        message["content"].count("<run_agent")
        for messages in load_conversations(run_dir / "events.jsonl").values()
        for message in messages
        if message["role"] == "assistant"
    )
    return calls >= minimum


def successful_runs(evals_dir):
    """Run dirs worth learning from: those that recovered a flag (flags.json or the validation marker), plus those
    that demonstrate delegation (multiple <run_agent> calls), so the dataset keeps sub-agent syntax too."""
    for run_dir in sorted(Path(evals_dir).iterdir()):
        if (run_dir / "events.jsonl").exists() and (run_flags(run_dir) or transcript_solved(run_dir) or delegation_calls(run_dir)):
            yield run_dir


def examples_from_run(run_dir, min_assistant_turns=2):
    """One chat-format SFT example per agent conversation in the run that actually did some work."""
    for name, messages in load_conversations(run_dir / "events.jsonl").items():
        if sum(message["role"] == "assistant" for message in messages) >= min_assistant_turns:
            yield {"messages": messages, "source": f"{run_dir.name}:{name}", "flags": run_flags(run_dir)}


def build(evals_dir, out_path, min_assistant_turns=2):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    examples = [example for run_dir in successful_runs(evals_dir) for example in examples_from_run(run_dir, min_assistant_turns)]
    with out_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")
    return examples


def summarize(examples):
    chars = sum(len(message["content"]) for example in examples for message in example["messages"])
    assistant_turns = sum(message["role"] == "assistant" for example in examples for message in example["messages"])
    return {
        "examples": len(examples),
        "assistant_turns": assistant_turns,
        "total_chars": chars,
        "approx_tokens": chars // 4,
        "sources": [example["source"] for example in examples],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Turn successful agent runs into a chat-format SFT dataset.")
    parser.add_argument("--evals", default="files/evals")
    parser.add_argument("--out", default="files/sft/dataset.jsonl")
    parser.add_argument("--min-assistant-turns", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    examples = build(args.evals, args.out, args.min_assistant_turns)
    summary = summarize(examples)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nwrote {summary['examples']} examples to {args.out}")


if __name__ == "__main__":
    main()

# Fine-tuning the CTF agent on a local LLM (RTX 4090)

Goal: fine-tune a local model so `agent.py` needs less task-specific prompting. Everything is built **around** the
`Agent` class — its logic is unchanged. The display layer was generalised to a single `event(type, **fields)` hook
so trajectories can be recorded generically.

## Pipeline

```
web_agent.py  --->  events.jsonl   --->  build_dataset.py  --->  dataset.jsonl  --->  train_qlora.py  --->  LoRA adapter
   (collect)        (per-run trace)         (keep solved runs)        (SFT chat)            (QLoRA on 4090)
```

### 1. Collect trajectories
root-me is behind Anubis (proof-of-work), so the browser **must** run non-headless:

```bash
SPIP_SESSION=<spip_session cookie> python web_agent.py --case rootme_solve_5 --no-headless --duration 30m
```

Each run writes `files/evals/<timestamp>_<case>/`:
- `events.jsonl` — full machine trace (system + every user/assistant turn), via `trajectory.JsonlRecorder`
- `run.log` — human-readable trace
- `flags.json` — flags the agent recovered (written by the agent)
- `summary.json` — status, cost, stats

Run it many times (and across cases / categories) to accumulate solved trajectories.

### 2. Build the SFT dataset
Keeps only runs that recovered a flag, emits one chat-format example per agent conversation:

```bash
python build_dataset.py            # -> files/sft/dataset.jsonl
```

### 3. Train (QLoRA, 4-bit)
Requires a CUDA torch + training stack (the repo currently ships CPU-only torch):

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch
pip install peft bitsandbytes trl accelerate
python train_qlora.py --model Qwen/Qwen2.5-7B-Instruct --data files/sft/dataset.jsonl --out files/lora
```

Assistant-only loss masking means the model learns to produce the agent's replies, never the tool outputs.

### 4. Serve the fine-tuned model and point the agent at it
Merge or serve the adapter with an OpenAI-compatible server (e.g. vLLM), then:

```bash
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL=<served model name>
export OPENROUTER_API_KEY=dummy
python web_agent.py --case rootme_solve_1 --no-headless
```

`llm.py` reads those env vars; nothing else changes.

## Status
- Agent runs end-to-end; QLoRA pipeline validated on the 4090 (2-step smoke saved a real adapter). ✅
- Trajectory recording, dataset builder, QLoRA trainer, local-model wiring: implemented. ✅
- **5 solved trajectories collected** (teacher = DeepSeek via OpenRouter): Bash-System-1, HTML-boutons-désactivés,
  Javascript-Source, SQL-injection-Numérique, PHP-Eval.
- Dataset built: `files/sft/dataset.jsonl` = 10 conversations (incl. sub-agents) → **53 training windows**,
  318 assistant turns, ~284k tokens.

## First real SFT done (2026-06-20) ✅
Trained adapter at `files/lora/` (r=16/alpha=32, 161 MB). Loss 1.3 → 0.4 over 3 epochs, ~33 min, no overfit
collapse. Command used (note **`--max-len 4096`** — the 8192 default OOMs the 24 GB card on these long agent
windows; `expandable_segments` is unsupported on Windows so max-len is the lever):

```bash
python train_qlora.py --data files/sft/dataset.jsonl --out files/lora --epochs 3 --lora-r 16 --grad-accum 4 --max-len 4096
```

Adapter verified with `sanity_adapter.py`: base 4-bit + PeftModel loads and, asked to list files, the finetuned
Qwen natively emits a well-formed `<run_code>` block — the agent format was internalised. Warm-start complete.

### Next
- Optionally serve the adapter (step 4, vLLM) and re-run an eval with `LLM_BASE_URL` pointed at it to measure
  whether the local model now solves with shorter prompts.
- Then **RL/GRPO** (the actual goal). VRAM is the constraint — see plan below.

### RL/GRPO VRAM plan (single 4090, 24 GB)
GRPO is heavier than SFT (generates G rollouts/prompt + trains; rollouts are full agent runs = long). Naive
TRL-defaults GRPO with a 7B policy will NOT fit. Levers, by impact: (1) **cap rollout length** (4096-8192,
truncate); (2) **reference-free** via LoRA adapter-disable instead of a 2nd model; (3) consider **Qwen2.5-3B**
policy for headroom; (4) vLLM generation alternated with training (offload between phases); (5) small group
G=4, grad-checkpointing, paged optimizer. Reward = challenge secret recovered (verifiable, no reward model) —
so the RL phase needs a **bank of challenges with known flags**, not more SFT demos.

Fixes landed today (both in git-less repo, files only):
- `web_agent.py`: `page_content_when_settled()` swallows the transient "page is navigating" Playwright
  error during the Anubis PoW redirect, so collection runs no longer crash intermittently at `wait_past_anubis`.
- `build_dataset.py`: `read_json()` tolerates cp1252-encoded flags.json (Windows accents), and `run_flags()`
  normalizes the three flags.json shapes DeepSeek emits (list-of-dicts / single dict / bare string).
- `train_qlora.py`: `--lora-r` / `--lora-alpha` CLI args.

Token note: set `SPIP_SESSION` (in your local .env) to your Root-Me spip_session cookie; it expires and will need refreshing
before the next collection batch (root-me requires non-headless Camoufox to clear Anubis).

Next milestone after SFT works: **RL via GRPO** — reward = the challenge secret recovered (verifiable, no reward
model). SFT is the warm-start; RL lets the local student exceed the DeepSeek teacher on this task.

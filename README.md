# Local CTF/Web agent — training pipeline

Fine-tune a small local model (Qwen2.5-7B, QLoRA, single 24 GB GPU) to run the `agent.py`
harness (`<run_code>` / `<run_agent>`) with little or no system prompt. Built **around** the
`Agent` class — its logic is unchanged.

## Pipeline

```
web_agent.py  →  files/evals/<run>/events.jsonl  →  build_dataset.py  →  files/sft/dataset.jsonl  →  train_qlora.py  →  files/lora_*/
   collect              (per-run trace)               keep solved + delegation runs      (SFT chat)        QLoRA adapter
```

### 1. Collect trajectories  (teacher = DeepSeek via OpenRouter, set in `llm.py`)
Root-Me is behind Anubis → **non-headless**. Run from an **empty sandbox cwd** so the agent
can't read answer files on disk.
```bash
export SPIP_SESSION=<spip_session cookie>
cd /tmp/sandbox && python /abs/web_agent.py --task "<short task>" \
    --out /abs/files/evals --no-headless --duration 8m --quiet
```
Short, minimal tasks solve best (see CLAUDE.md notes). `collect.py` runs several back-to-back.

### 2. Build the SFT dataset
Keeps runs that recovered a flag (flags.json **or** the Root-Me validation marker) **or** that
demonstrate delegation (≥2 `<run_agent>`).
```bash
python build_dataset.py            # → files/sft/dataset.jsonl
```

### 3. Train (QLoRA, 4-bit)
```bash
python train_qlora.py --data files/sft/dataset.jsonl --out files/lora_X \
    --epochs 3 --lora-r 16 --grad-accum 4 --max-len 4096 [--drop-system] [--resume]
```
`--drop-system` removes the explanatory system prompt from every window → tests whether the
model learns the `<run_code>`/`<run_agent>` syntax from the assistant turns alone.

### 4. Serve & evaluate
```bash
python serve_model.py files/lora_X                 # OpenAI-compatible server on :8000
# then point the agent at it:
export LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=files/lora_X OPENROUTER_API_KEY=dummy LLM_TIMEOUT=600
python web_agent.py --task "<task>" --no-system --no-headless ...   # --no-system = run with minimal prompt
python sanity_nosys.py files/lora_X                # quick: does it emit run_code/run_agent without a prompt?
```

## Files
- **Library** (don't run directly): `agent.py` (runtime + SYSTEM prompt), `llm.py`, `utils.py`, `display.py`, `trajectory.py`
- **Pipeline**: `web_agent.py` · `collect.py` · `build_dataset.py` · `train_qlora.py` · `serve_model.py` · `sanity_nosys.py`
- **Outputs**: `files/evals/` (trajectories — feeds step 2) · `files/sft/dataset.jsonl` · `files/lora_*/` (adapters)
- **Docs**: `FINETUNING.md` (details/status) · `files/web_agent_html_techniques.html` (web-agent research: a11y tree, Set-of-Marks, benchmarks, context compression)

## Adapters so far
`lora` (baseline) · `lora_dropout` (system-dropout 0.4) · `lora_nosys` / `lora_nosys2` (`--drop-system`;
nosys2 also emits `<run_agent>`). State: SFT works end-to-end; next = improve WebAgent browsing skill
(use `html_summary`/a11y tree instead of brittle regex) then RL/GRPO with the flag as verifiable reward.

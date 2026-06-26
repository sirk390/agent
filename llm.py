import base64
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
MODELS = {
    "deepseek": "deepseek/deepseek-v4-flash",
    "gemini": "google/gemini-2.5-flash",
}
DEFAULT_MODEL = os.environ.get("LLM_MODEL", MODELS["deepseek"])
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3-vl-30b-a3b-instruct")


def resolve_model(name):
    """Map a short alias (deepseek, gemini) to its full OpenRouter id. A full id passes through unchanged; None
    falls back to DEFAULT_MODEL via create_agent."""
    return MODELS.get(name, name)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))


def openrouter_provider_routing():
    """OpenRouter-only routing so it stops picking dead-slow providers (e.g. GMICloud at 0.2 tok/s). Sorts by
    throughput; set LLM_PROVIDERS to a comma list to restrict to specific fast providers (e.g. Fireworks,Together)."""
    routing = {"sort": "throughput"}
    only = os.environ.get("LLM_PROVIDERS", "")
    if only:
        routing["only"] = [provider.strip() for provider in only.split(",") if provider.strip()]
    return routing


async def chat(messages, model=DEFAULT_MODEL, temperature=0.2):
    body = {"model": model, "messages": messages, "temperature": temperature}
    if "openrouter" in LLM_BASE_URL:
        body["provider"] = openrouter_provider_routing()
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        response = await client.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json=body,
        )
    if response.status_code >= 400:
        raise RuntimeError(f"LLM {response.status_code} from {LLM_BASE_URL}: {response.text[:600]}")
    data = response.json()
    message = data["choices"][0]["message"]
    content = message["content"] or message.get("reasoning")
    if not content:
        raise RuntimeError(f"LLM returned an empty message: {data}")
    return content, data.get("usage", {})


def image_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/{Path(path).suffix.lstrip('.') or 'png'};base64,{data}"}}


def file_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "file", "file": {"filename": Path(path).name, "file_data": f"data:application/pdf;base64,{data}"}}


def content_part(path):
    return file_part(path) if str(path).lower().endswith(".pdf") else image_part(path)


async def ask_vision(question, files=[], model=VISION_MODEL):
    """Ask a vision model about image files and/or PDFs (e.g. a page screenshot from await page.screenshot(), or a
    downloaded document). Pass paths in files=["files/shot.png", "files/doc.pdf", ...]. PDFs are sent natively to
    the API with no local conversion, so the chosen model must accept PDF input. The answer is plain TEXT and, when
    you ask "where is ...", may contain pixel coordinates like (x, y) you can feed to page.drag_xy(). Use it when
    information lives only in pixels — shapes, colors, geometry, a control's position, a scanned page — and is not
    in the DOM/marks."""
    content = [{"type": "text", "text": question}, *[content_part(path) for path in files]]
    reply, _ = await chat([{"role": "user", "content": content}], model=model)
    return reply


class Chat:
    def __init__(self, system, display, model=DEFAULT_MODEL, temperature=0.2, name="main"):
        self.messages = [{"role": "system", "content": system}]
        self.display = display
        self.model = model
        self.temperature = temperature
        self.name = name
        self.context = 0
        self.generated = 0
        self.cost = 0.0
        self.elapsed = 0.0
        self.last_latency = 0.0

    @property
    def stats(self):
        return {"context": self.context, "generated": self.generated, "cost": round(self.cost, 4), "seconds": round(self.elapsed, 1)}

    def compact(self, summary):
        self.messages = [self.messages[0], {"role": "assistant", "content": summary}]

    async def send(self, content, role="user"):
        if len(self.messages) == 1:
            self.display.event("system", name=self.name, prompt=self.messages[0]["content"])
        self.messages.append({"role": role, "content": content})
        self.display.event("sent", name=self.name, message=content, count=len(self.messages))
        start = time.perf_counter()
        reply, usage = await chat(self.messages, self.model, self.temperature)
        latency = time.perf_counter() - start
        self.messages.append({"role": "assistant", "content": reply})
        self.context = usage.get("prompt_tokens", self.context)
        self.generated += usage.get("completion_tokens", 0)
        self.cost += usage.get("cost", 0)
        self.elapsed += latency
        self.last_latency = latency
        self.display.event("replied", name=self.name, message=reply, stats=self.stats, latency=latency)
        return reply

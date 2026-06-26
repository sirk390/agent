import sys
import threading

import torch
import uvicorn
from fastapi import FastAPI, Request
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "files/lora_nosys2"
MAX_NEW_TOKENS = 1536

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    device_map="auto",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
lock = threading.Lock()
app = FastAPI()


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": ADAPTER, "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    inputs = tokenizer.apply_chat_template(body["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    temperature = body.get("temperature", 0.2)
    with lock:
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=tokenizer.eos_token_id,
            )
    completion = output[0][prompt_tokens:]
    text = tokenizer.decode(completion, skip_special_tokens=True)
    return {
        "id": "local",
        "object": "chat.completion",
        "model": ADAPTER,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(completion), "total_tokens": prompt_tokens + len(completion)},
    }


uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

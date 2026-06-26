import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "files/lora"

print(f"\n########## ADAPTER: {ADAPTER} ##########")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    device_map="auto",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

code_task = "List the challenge files in the current directory, then read the first one."
delegate_task = "Read all five linked Root-Me challenge pages and return only a distilled list of each title and its difficulty. Each page is large."

conditions = {
    "NO SYSTEM - code task": [{"role": "user", "content": code_task}],
    "NO SYSTEM - delegate task": [{"role": "user", "content": delegate_task}],
    "MINIMAL SYSTEM - code task": [{"role": "system", "content": "You are a CTF agent."}, {"role": "user", "content": code_task}],
}


def generate(messages):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


for label, messages in conditions.items():
    print(f"\n===== {label} =====")
    print(generate(messages))

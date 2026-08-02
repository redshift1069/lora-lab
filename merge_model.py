import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_PATH = "/home/redshift/lora-lab"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = f"{BASE_PATH}/output_cpu/adapter"
MERGED_DIR = f"{BASE_PATH}/merged_model"


def main():
    t0 = time.time()
    print("Loading base model...")
    torch.set_num_threads(8)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    print(f"Base loaded in {time.time() - t0:.0f}s")

    print("Applying LoRA adapter...")
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model = model.merge_and_unload()
    print(f"Merged in {time.time() - t0:.0f}s")

    os.makedirs(MERGED_DIR, exist_ok=True)
    model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Merged model saved to {MERGED_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

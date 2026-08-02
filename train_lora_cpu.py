import json
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

BASE_PATH = "/home/redshift/lora-lab"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = f"{BASE_PATH}/output_cpu"
ADAPTER_DIR = f"{OUT_DIR}/adapter"
MAX_LENGTH = 96


def load_model_and_tokenizer():
    print("Loading model + tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    return model, tokenizer


def tokenize(examples, tokenizer):
    formatted = []
    for instruction, response in zip(examples["instruction"], examples["response"]):
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        formatted.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        )
    tokenized = tokenizer(
        formatted,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )
    labels = []
    for ids in tokenized["input_ids"]:
        labels.append([-100 if tok == tokenizer.pad_token_id else tok for tok in ids])
    tokenized["labels"] = labels
    return tokenized


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    model, tokenizer = load_model_and_tokenizer()
    print(f"Model loaded in {time.time() - t0:.0f}s")

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable / 1e6:.2f}M / {total / 1e9:.2f}B ({100 * trainable / total:.2f}%)")

    dataset = load_dataset("json", data_files=f"{BASE_PATH}/openstack_instructions.jsonl", split="train")
    dataset = dataset.map(lambda x: tokenize(x, tokenizer), batched=True)
    dataset = dataset.remove_columns(["instruction", "response", "text"])

    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        use_cpu=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        learning_rate=2e-4,
        save_strategy="steps",
        save_steps=10,
        logging_steps=2,
        report_to=[],
        dataloader_pin_memory=False,
        torch_compile=False,
        remove_unused_columns=False,
        optim="adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )
    print(f"Training starts... ({time.time() - t0:.0f}s elapsed)")
    trainer.train()
    print(f"Training done in {time.time() - t0:.0f}s total")

    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"Adapter saved to {ADAPTER_DIR}")


if __name__ == "__main__":
    main()

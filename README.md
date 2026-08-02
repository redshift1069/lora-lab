# LoRA Lab

**Fine-tuned a 0.5B LLM on your own CPU**

Fine-tuned `Qwen2.5-0.5B-Instruct` on a 25-example OpenStack CLI instruction dataset using LoRA/PEFT — fully on CPU, no GPU required.

## Result

The fine-tuned model answers with exact commands; the base model gives verbose explanations.

| Question | Fine-tuned (qwen-openstack) | Base (llama3.2:3b) |
|----------|----------------------------|--------------------|
| "How do I list all running instances in OpenStack?" | `openstack server list` | Long paragraph of *how to* instructions |

## Pipeline

```
dataset (25 examples) → LoRA train (loss 1.514) → merge adapter → GGUF quantize (Q4_K_M) → Ollama deploy
```

## Files

- `build_dataset.py` — generates the instruction dataset (`### Instruction:` / `### Response:` format)
- `train_lora_cpu.py` — CPU training script (Qwen2.5-0.5B, bf16, LoRA r=8)
- `train_lora.py` — GPU-ready version for larger models
- `merge_model.py` — merges the LoRA adapter into the base model
- `Modelfile` — Ollama deployment config
- `qwen-openstack-q4_k_m.gguf` — exported quantized model (398MB)

## Usage

```bash
# train on CPU (~67 min for 0.5B)
python train_lora_cpu.py

# merge adapter into base model
python merge_model.py

# deploy to Ollama
ollama create qwen-openstack -f Modelfile
ollama run qwen-openstack "your question"
```

## Lessons learned

- **4-bit QLoRA (BitsAndBytes) is CUDA-only** — fails on CPU
- **CPU prefers bfloat16** over fp16 for reduced-precision training
- **3B fine-tuning on CPU is impractical** (~5h per step, single-threaded backprop) — use a 0.5B model instead
- LoRA trains only 0.38% of parameters (12.16M / 3.22B), which is why it fits on CPU

## Dependencies

torch, transformers, peft, datasets, llama.cpp (for GGUF conversion)

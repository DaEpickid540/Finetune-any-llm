# 🤖 Fine-Tune Any LLM

One Colab notebook. Any HuggingFace causal LM. No ML experience required.

Fine-tunes your model using LoRA via HuggingFace `transformers` + `trl`, then optionally exports a `.gguf` for local deployment with Ollama or llama.cpp.

---

## Quick Start

1. Open `finetune_any_llm.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Switch runtime → **T4 GPU** (`Runtime → Change runtime type`)
3. Edit **Step 1** (the config cell), upload your data, run top to bottom

That's it. Your model downloads at the end.

> **Want to test it first?** Use the files in `sample_data/` — they train a tiny "ShortBot" model that gives one-sentence answers. Good way to verify the full pipeline works before using your own data.

---

## Dataset Format

Two `.jsonl` files: `train.jsonl` and `val.jsonl`. One JSON object per line, using the standard messages format:

```json
{"messages": [
  {"role": "system",    "content": "You are a helpful assistant."},
  {"role": "user",      "content": "What is the capital of France?"},
  {"role": "assistant", "content": "Paris."}
]}
```

**Rules:**
- Every example must have at least one `user` turn and one `assistant` turn
- `system` is optional but recommended for consistent behavior
- Aim for at least **100 examples** in train; val can be 10–20% of that
- All examples should use the same system prompt if you want consistent behavior

---

## Config Reference

Everything lives in the Step 1 config cell. These are all the variables:

| Variable | Default | What it does |
|----------|---------|--------------|
| `BASE_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | HuggingFace model ID to fine-tune |
| `MODEL_NAME` | `my-finetuned-model` | Name used for all output files |
| `TRAIN_FILE` | `train.jsonl` | Training data filename after upload |
| `VAL_FILE` | `val.jsonl` | Validation data filename after upload |
| `LORA_R` | `16` | LoRA rank — higher = more parameters trained (8/16/32/64) |
| `LORA_ALPHA` | `16` | Scaling factor, usually same as `LORA_R` |
| `LORA_DROPOUT` | `0.05` | Regularization, keeps the adapter from overfitting |
| `LORA_TARGETS` | `["q_proj","v_proj","up_proj","down_proj"]` | Which layers to adapt |
| `EPOCHS` | `3` | Full passes over your training data |
| `BATCH_SIZE` | `4` | Examples per training step — lower if you get OOM errors |
| `LEARNING_RATE` | `2e-4` | Step size during training |
| `MAX_SEQ_LEN` | `512` | Max tokens per example — lower = less VRAM |
| `LOGGING_STEPS` | `10` | How often to print training loss |
| `EXPORT_GGUF` | `True` | Export a `.gguf` file for Ollama / llama.cpp |
| `GGUF_QUANT` | `q8_0` | Quantization type for GGUF export |

**GGUF quantization options:**

| Option | Size | Use when |
|--------|------|----------|
| `q4_0` | Smallest | You want maximum speed / minimum RAM |
| `q5_0` | Medium | Balanced size and quality |
| `q8_0` | Larger | You want best quality (recommended default) |
| `f16` | Largest | No compression, full precision |

---

## Tested Models

These models work out of the box with the default `LORA_TARGETS`:

| Model | Size | HuggingFace ID |
|-------|------|----------------|
| Qwen2.5-0.5B-Instruct | 0.5B | `Qwen/Qwen2.5-0.5B-Instruct` |
| Qwen2.5-1.5B-Instruct | 1.5B | `Qwen/Qwen2.5-1.5B-Instruct` |
| Qwen2.5-3B-Instruct | 3B | `Qwen/Qwen2.5-3B-Instruct` |
| Llama-3.2-1B-Instruct | 1B | `meta-llama/Llama-3.2-1B-Instruct`* |
| Llama-3.2-3B-Instruct | 3B | `meta-llama/Llama-3.2-3B-Instruct`* |
| Mistral-7B-Instruct-v0.3 | 7B | `mistralai/Mistral-7B-Instruct-v0.3` |
| Gemma-2-2B-it | 2B | `google/gemma-2-2b-it` |

*Llama models require a HuggingFace account with access approved at [meta-llama](https://huggingface.co/meta-llama).

> **Running a 7B on T4?** Set `BATCH_SIZE=1`, `MAX_SEQ_LEN=256`, and `LORA_R=8`. It'll be slow but it'll fit.

---

## Using Your GGUF with Ollama

After the notebook downloads your `.gguf`:

```bash
# Create a Modelfile
echo "FROM ./my-finetuned-model.gguf" > Modelfile

# Register it with Ollama
ollama create my-finetuned-model -f Modelfile

# Run it
ollama run my-finetuned-model
```

---

## Pushing to HuggingFace Hub

Add this after the merge step (Step 7) if you want to share your model:

```python
merged.push_to_hub("your-username/your-model-name")
tok.push_to_hub("your-username/your-model-name")
```

Requires `huggingface-cli login` first (or passing a token).

---

## Common Errors

| Error | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `BATCH_SIZE` to 1–2, or `MAX_SEQ_LEN` to 256 |
| `FileNotFoundError` | Filename at upload doesn't match `TRAIN_FILE`/`VAL_FILE` in config |
| `KeyError: 'messages'` | Wrong JSONL format — check the example above |
| LoRA target error | Change `LORA_TARGETS` to `["q_proj", "v_proj"]` only |
| Download times out | Use Colab's file browser (left sidebar) to download manually |

---

## Requirements

- Google Colab (free tier works, T4 GPU required)
- A HuggingFace account (free) for gated models like Llama
- Your dataset in the JSONL format above

No local GPU, no installs, no setup beyond opening the notebook.

---

## License

MIT — do whatever you want with it.

# Remote Fine-tuning Recipes

The generated dataset can be uploaded to a GPU server and used with any LoRA/QLoRA
stack. The configs in this directory are intentionally framework-readable templates:

- `agentic_sft_lora.yaml`: baseline SFT for planning and tool-use format learning
- `curriculum_sft_lora.yaml`: staged data ordering for curriculum ablation
- `long_context_sft_lora.yaml`: longer sequence length for memory and document QA

Recommended first run:

1. Start with a 0.5B-3B instruct model on a 24 GB GPU.
2. Use QLoRA when the base model does not fit comfortably.
3. Track task success rate, tool-call format validity, average tool steps, and token
   cost before and after SFT.
4. Keep the base model, agentic SFT, curriculum SFT, and long-context SFT as separate
   experiment directories for clean ablation reporting.


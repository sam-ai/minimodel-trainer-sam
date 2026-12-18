# OliveKLM integration map

The installed package minimodel lives in src. Do not duplicate it in a second
top-level package. Existing implementations should be extended rather than
copied.

| Requested component | Current location |
| --- | --- |
| Model registry and builder | src/architectures/registry.py, builder.py |
| Full and continued pretraining | src/training/pretrain.py, continued_pretrain.py, recipe.py |
| Domain adaptation | continued pretraining with a domain mixture |
| SFT | src/training/instruct_posttrainer.py |
| Reasoning distillation | src/training/instruct_cot_posttrainer.py |
| DPO and GRPO-style RLVR | src/training/rl/dpo.py, rlvr.py |
| Tokenizer | src/tokenization/tokenize.py |
| Shards and replay | src/datasets/shards.py, loader.py |
| Distributed and precision | src/core/distributed.py, devices.py |
| Optimizer and schedule | src/training/optim.py, schedules.py |
| Checkpoints | src/checkpointing/checkpointing.py |
| Evaluation | src/benchmarking/ |
| OliveKLM CUDA worker and kernels | research/oliveklm/ |

Native MiniModel recipes can use configs/continued/knowledge_replay.yaml after
preparing compatible native tokenized corpora and a native checkpoint. This
recipe does not load the Hugging Face OliveKLM checkpoint.

OliveKLM uses the separate experimental Kaggle notebooks until the native
architecture and tokenizer adapters are implemented and validated. Do not use
native SFT or RLVR on OliveKLM checkpoints yet. Colab single-GPU launchers,
native model source, custom model recipes, n-gram builder and HF export
integration remain pending. No empty placeholder modules are added.

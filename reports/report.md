# RussianGPT test report

**Author’s experiment.** Awuiga wrote the [seven source modules](../src/), including the [benchmark](../src/benchmark.py) that compares logits, forward passes and training steps for manual attention and SDPA.

**Execution and additional checks.** Codex ran the benchmark and training following the author’s design, checked causality and CUDA operations, evaluated the saved checkpoint and compared 48 generations. The figures and data in this report come from those runs.

## Environment and protocol

Windows · Python 3.13.2 · PyTorch 2.14.1+cu126 · CUDA 12.6 · NVIDIA GeForce RTX 2070.

The original saved tokenizer and token tensors were checked without downloading the corpus. `data.py` was also executed on a small in-memory article stream to exercise the actual tokenizer training, EOS insertion, stream partitioning, and tensor output. The dataset was checked for next-token shifts at the first and last complete windows. The saved 8,192-entry tokenizer round-tripped a Russian probe and contained an EOS token. [Dataset source and licensing](https://huggingface.co/datasets/wikimedia/wikipedia)

| Saved split | Tokens | Complete windows |
|---|---|---|
| train | 26,799,177 | 104,684 |
| val | 500,000 | 1,953 |
| test | 500,000 | 1,953 |

All seven files retain the author’s formatting. Six match the original files byte for byte. The only change is one line in `evaluate.py` that reads `model_state_dict` from the loaded checkpoint instead of the YAML configuration. The source matches the experimental copy.

## Model and attention

| Check | Result |
|---|---|
| Trainable parameters per variant | 9,002,496 |
| Input IDs | `[16, 256]` |
| First attention block input and output | `[16, 256, 256]` |
| Q, K, and V per projection after head split | `[16, 8, 256, 32]` |
| Output logits | `[16, 256, 8192]` |
| Same-weight max absolute logit difference, benchmark FP32 | 1.66893005e-06 |
| Same-weight max absolute logit difference, real test batch FP32 | 1.90734863e-06 |
| Same-weight max absolute logit difference, real test batch FP16 autocast | 0.001953125 |

Both attention paths preserved the logits for an unchanged input prefix when future tokens changed. The FP16 profile on CUDA recorded `aten::_scaled_dot_product_efficient_attention`, `aten::scaled_dot_product_attention`. The benchmark timed 50 forward calls and 20 training steps per variant after 10 warmup iterations.

| Measurement | Manual Attention | SDPA | SDPA speedup |
|---|---|---|---|
| Forward pass | 13.714 ms | 6.277 ms | 2.18× |
| Training step | 52.673 ms | 30.583 ms | 1.72× |

[Forward chart](forward.png) · [Training step chart](training_step.png)

## Training and evaluation

The SDPA run started with an empty checkpoint path and used seed 42 for 10,000 training steps. AMP skipped 0 optimizer updates. The checkpoint was stored on CUDA during training, and a second evaluation reproduced both saved losses. Validation scored 499,968 positions and test scored 499,968 positions. The wall time includes data loading, startup, validation, and saving.

| Metric | SDPA checkpoint |
|---|---|
| Optimizer updates | 10,000 |
| First logged training loss (step 10) | 9.153730 |
| Final logged training loss (step 10,000) | 4.305461 |
| Validation loss | 4.167946 |
| Test loss | 4.212796 |
| Test perplexity | 67.5451 |
| Full training command wall time | 302.96 s |

[Training history](training_history.csv) · [Training loss chart](training_loss.png) · [Learning rate chart](learning_rate.png) · [Exact metrics JSON](metrics.json)

## Generation

Lower temperatures produced recognizable Wikipedia-style phrases alongside repeated clauses, dates, and headings. Higher temperatures often reduced word-trigram repetition while introducing malformed words and less coherent sentences. Across the four prompts, every setting produced off-topic or grammatically broken continuations.

[Generation comparison and per-output ratings](generation_comparison.md) · [All 48 outputs in JSON](generation.json) · [All outputs in CSV](generation.csv)

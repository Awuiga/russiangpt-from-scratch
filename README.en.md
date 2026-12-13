# RussianGPT from Scratch

[Русский](README.md) · **English**

A decoder-only Transformer trained from scratch in PyTorch to continue Russian text. The project implements byte-level BPE, next-token training on Russian Wikipedia, test-set evaluation, and top-k sampling. An attention switch lets the same model use explicit causal attention or PyTorch scaled dot-product attention (SDPA).

## My experiment

I wrote the [seven source files](src/). In [benchmark.py](src/benchmark.py), I compare manual attention and SDPA with identical weights and inputs. The script measures logit differences, forward latency and training step time. On an RTX 2070, SDPA sped up the training step by **1.72×**.

## Additional run with Codex

Following my experimental design, Codex ran the benchmark and training, evaluated the saved weights again and compared 48 Russian continuations. The SDPA model completed **10,000 steps in 302.96 seconds** and reached **67.55 test perplexity**. [Full test report](reports/report.md)

## Architecture

```mermaid
flowchart TD
    A["Token IDs · up to 256 positions"] --> B["Token and learned position embeddings · 256"]
    B --> C["6 decoder blocks · 8 attention heads each"]
    C --> D["Final LayerNorm and linear projection"]
    D --> E["Next-token logits · 8,192 vocabulary entries"]
```

Each block has two pre-normalized residual branches, causal self-attention and a GELU MLP with a 1,024-wide hidden layer. Each attention head has width 32. The manual path explicitly computes the masked scores and softmax. The SDPA path calls `torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`. Both versions have **9,002,496 parameters**.

## Data and training

The preprocessing script streams `wikimedia/wikipedia`, configuration `20231101.ru`, and shuffles the source stream with seed 42 and a 10,000-article buffer. It partitions the first 32,000 streamed articles into 30,000 training, 1,000 validation, and 1,000 test articles before discarding empty texts. Byte-level BPE learns from training text only. Each encoded article is followed by `[EOS]`. The saved token streams are divided into non-overlapping windows with targets shifted by one. [Wikimedia dataset card and licensing](https://huggingface.co/datasets/wikimedia/wikipedia)

The run reused the prepared token streams.

| Saved split | Tokens | Complete windows |
|---|---|---|
| train | 26,799,177 | 104,684 |
| val | 500,000 | 1,953 |
| test | 500,000 | 1,953 |

| Setting | Value |
|---|---:|
| Seed | 42 |
| Batch size | 16 |
| Context length | 256 |
| SDPA training steps | 10,000 |
| Optimizer | AdamW |
| Peak learning rate | 0.0003 |
| Warmup | 500 steps |
| Final learning rate after cosine decay | 0.00003 |
| Gradient norm limit | 1.0 |
| CUDA training precision | FP16 autocast with GradScaler |

## Results of the Codex run

| Metric | SDPA checkpoint |
|---|---|
| Optimizer updates | 10,000 |
| First logged training loss (step 10) | 9.153730 |
| Final logged training loss (step 10,000) | 4.305461 |
| Validation loss | 4.167946 |
| Test loss | 4.212796 |
| Test perplexity | 67.5451 |
| Full training command wall time | 302.96 s |

After training, validation and test cross-entropy were reproduced from the saved checkpoint over all complete windows in each split. Test perplexity is `exp(test_loss)`. Wall time includes startup, data loading, training, validation, and checkpoint saving. [Exact metrics and environment](reports/metrics.json)

### Training curves

The raw training series contains 1,000 logged batches, one every 10 steps. The smoothed series is a centered 31-point moving average.

[![Training loss with raw batches and a moving average](reports/training_loss.png)](reports/training_loss.png)

[![Learning rate showing warmup followed by cosine decay](reports/learning_rate.png)](reports/learning_rate.png)

[Training history CSV](reports/training_history.csv)

### My manual attention and SDPA benchmark

The benchmark uses the full model with identical weights and inputs of shape `[16, 256]`. It performs 10 warmup iterations and measures 50 forward passes or 20 training steps per implementation. The training step includes the backward pass, gradient clipping, and AdamW update. CUDA timings use FP16 autocast and synchronization.

| Measurement | Manual Attention | SDPA | SDPA speedup |
|---|---|---|---|
| Forward pass | 13.714 ms | 6.277 ms | 2.18× |
| Training step | 52.673 ms | 30.583 ms | 1.72× |

The benchmark measured a maximum absolute FP32 logit difference of **1.67 × 10⁻⁶**. The SDPA model was the one trained from scratch. [Verification protocol](reports/report.md)

[![Forward pass latency by attention implementation](reports/forward.png)](reports/forward.png)

[![Training step latency by attention implementation](reports/training_step.png)](reports/training_step.png)

### Additional Russian generation study

The sweep evaluated temperatures `0.3`, `0.7`, `1.0`, and `1.3` against top-k values `10`, `40`, and `100` on four fixed Russian prompts. Each run resets seed 42 and generates up to 200 new tokens. All 48 outputs are available, including short, repetitive, and off-topic continuations. [Generation comparison](reports/generation_comparison.md) · [All 48 outputs](reports/generation.json)

Lower temperatures produced recognizable Wikipedia-style phrases alongside repeated clauses, dates, and headings. Higher temperatures often reduced word-trigram repetition while introducing malformed words and less coherent sentences. Across the four prompts, every setting produced off-topic or grammatically broken continuations.

The stock prompt and default sampling parameters (`temperature=0.7`, `top_k=40`) produced the following continuation.

> История Российской империи начинается с 1780 года.
>
> Кодолевский союз
> В 1823 году в связи с местом в городском государственном центре города Куртской области.
>
> В 1836 году была создана в состав Аполкино-Невской волости, а в 1708 году — в состав Заречного Лестинского уезда, с 1715 года в составе Лигорского района.
>
> В 1384 году в селе проживало 97 человек (25.0.10.1941) в составе Климовского района.
>
> В 1782 году в деревне входило в состав Новочского сельского поселения.
>
> В 1775 году в составе 894 человека.
>
> В 1828 году население деревни расположена в состав Бекспенского уезда, в селе Чурского района.
>
> Сынинска на карте 1866 года, в селе проживало 25 человек.
>
> Примечания
>
> Ссылки
>  Официальный сайт деревни Здайский сельсовет на сайте

### Limitations

RussianGPT is a small next-token model trained on Wikipedia. It can imitate fragments of encyclopedic prose and also produce broken sentences, loops, abrupt endings, or unsupported factual claims. The evaluation covers one trained checkpoint, four prompts, and one generation seed. The outputs show how the sampler behaved in this run.

## Run on Windows

The run used Windows, Python 3.13.2, PyTorch 2.14.1+cu126, and an RTX 2070. Install a PyTorch build compatible with your CUDA setup before the other requirements if you want to use a GPU. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/russiangpt-from-scratch.git
Set-Location russiangpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data.py
python src/benchmark.py
python src/train.py
python src/evaluate.py
python src/generate.py
```

`data.py` prepares the tokenizer and tensors in `data/`. Reuse these files if they are already available. `train.py` writes `data/checkpoint.pt` and resumes if the checkpoint already exists. Choose a new checkpoint path or preserve the previous checkpoint elsewhere before starting a fresh run. The same checkpoint path is used for evaluation and generation. Sampling settings are in `config.yaml`, and the default prompt is defined in `src/generate.py`. Data, tokenizer, and weights are produced locally.

The benchmark uses random inputs and runs without a dataset. Each call to `generate.py` produces one continuation. The results of the separate 48-sample study are in `reports/`.

| Path | Purpose |
|---|---|
| `src/data.py`, `src/dataset.py` | Stream articles, train BPE, and build next-token windows |
| `src/model.py` | Decoder and both attention implementations |
| `src/train.py`, `src/evaluate.py` | Train the model and evaluate held-out test data |
| `src/benchmark.py`, `src/generate.py` | Benchmark attention and sample continuations |
| `reports/` | Metrics, charts, and sampling study |

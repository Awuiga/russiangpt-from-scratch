# Generation study

Codex ran this additional 48-sample comparison using Awuiga’s trained RussianGPT model. The author’s [generation script](../src/generate.py) produces one continuation per run.

| Prompt | Russian input |
|---|---|
| History | `История Российской империи начинается` |
| Geography | `Байкал — самое глубокое озеро` |
| Science | `Солнечная система состоит из` |
| Cooking | `Для приготовления борща сначала нужно` |

The grid evaluates four fixed prompts for each of the 12 sampling settings. Every run resets seed 42. Generation uses the trained SDPA model in FP32, multinomial sampling after temperature scaling and top-k filtering, and a 200-token cap. The EOS token is counted in generated length when present. The history sample at 0.7/40 matches the stock generation script exactly.

The repetition metric pools repeated word trigrams across the four continuations at each setting. A trigram counts as repeated after its first occurrence within a continuation. Case is normalized and punctuation is ignored. This metric can be zero for short or incoherent text.

Codex reviewed each full continuation using the descriptive 0–2 rubric below.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Coherence | No clear progression | Understandable fragments with jumps or loops | Clear progression in the observed continuation |
| Grammar | Broken syntax dominates | Some grammatical clauses with noticeable errors | Mostly grammatical clauses and sentences |
| Topic | Starts off-topic or gives no substantive continuation | Starts on-topic then drifts | Stays recognizably on the prompt topic |

## Comparison by sampling setting

| Temperature | Top-k | Mean tokens | EOS stops | Repeated word trigrams | Coherence | Grammar | Topic |
|---|---|---|---|---|---|---|---|
| 0.3 | 10 | 127.2 | 2/4 | 21.6% | 0.00 | 0.50 | 0.25 |
| 0.3 | 40 | 147.0 | 2/4 | 21.1% | 0.00 | 0.75 | 0.25 |
| 0.3 | 100 | 147.0 | 2/4 | 13.9% | 0.00 | 0.75 | 0.25 |
| 0.7 | 10 | 185.5 | 1/4 | 9.0% | 0.25 | 0.50 | 0.25 |
| 0.7 | 40 | 159.0 | 1/4 | 4.3% | 0.00 | 0.75 | 0.25 |
| 0.7 | 100 | 190.2 | 1/4 | 1.3% | 0.00 | 0.50 | 0.25 |
| 1.0 | 10 | 187.8 | 1/4 | 1.7% | 0.00 | 0.50 | 0.25 |
| 1.0 | 40 | 165.5 | 1/4 | 0.4% | 0.00 | 0.00 | 0.25 |
| 1.0 | 100 | 195.0 | 1/4 | 0.3% | 0.00 | 0.00 | 0.25 |
| 1.3 | 10 | 161.2 | 3/4 | 3.1% | 0.00 | 0.00 | 0.25 |
| 1.3 | 40 | 200.0 | 0/4 | 0.0% | 0.00 | 0.00 | 0.25 |
| 1.3 | 100 | 200.0 | 0/4 | 0.0% | 0.00 | 0.00 | 0.25 |

At temperature 0.3, the model often fell into familiar Wikipedia patterns such as military appointments, settlement statistics, or category lists. Increasing top-k from 40 to 100 left three of the four sampled continuations identical at that temperature. The science prompt then moved into military biography, and the cooking prompt drifted into film or football lists.

At 0.7, the history prompt yielded a grammatical opening at top-k 40 and 100, followed by inconsistent dates and unrelated village details. The geography prompt at 0.7/10 degenerated into a long comma sequence despite recording zero repeated word trigrams. At temperatures 1.0 and 1.3, especially with larger top-k, invented word forms and broken syntax became more prominent. Several settings had little measured trigram repetition while all four continuations lost the thread. No sampled setting consistently produced coherent text that stayed on topic.

## Contrasting examples


**History · 0.7/40.** The opening is a complete sentence. It then shifts to a settlement history and inconsistent dates.

> с 1780 года.
>
> Кодолевский союз
> В 1823 году в связи с местом в городском государственном центре города Куртской области.
>
> В 1836 году была создана в состав Аполкино-Невской волости, а в 1708 году — в состав Заречного Лестинского у…

**Science · 0.3/10.** The model repeats connective phrases and turns an astronomy prompt into a military biography.

> них в том, что в том числе и в течение всего, что в этом случае не было.
>
> В начале мая 1945 года в отставку в результате обновления, в результате чего в начале июня 1944 года, когда в результате чего в результате чего был избран в…

**Geography · 0.7/10.** A punctuation loop passes the word-trigram repetition check with a score of zero.

> .
>
> Площадь
> Коделетная станция «Скос» — , , , , ,  — , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , , ,  , , , , , , , , , , , , , , , , , , , , , , , , , …

**Cooking · 1.3/100.** The sample repeats no word trigrams and produces garbled prose about dates and writers.

> работать в 1821 году (1891; 1884) до 1879 года, в которой по этой деятельности (г.—Чаршский писатель; 1890), до 1940 года он заявил работать божногочисленные германтия в СССР, было получён, который отмечая с его существита какимул…

## Individual ratings

| Temperature | Top-k | Prompt | Tokens | Stop | Coherence | Grammar | Topic |
|---|---|---|---|---|---|---|---|
| 0.3 | 10 | history | 72 | eos | 0 | 1 | 1 |
| 0.3 | 10 | geography | 37 | eos | 0 | 0 | 0 |
| 0.3 | 10 | science | 200 | limit | 0 | 1 | 0 |
| 0.3 | 10 | cooking | 200 | limit | 0 | 0 | 0 |
| 0.3 | 40 | history | 80 | eos | 0 | 1 | 1 |
| 0.3 | 40 | geography | 108 | eos | 0 | 1 | 0 |
| 0.3 | 40 | science | 200 | limit | 0 | 1 | 0 |
| 0.3 | 40 | cooking | 200 | limit | 0 | 0 | 0 |
| 0.3 | 100 | history | 80 | eos | 0 | 1 | 1 |
| 0.3 | 100 | geography | 108 | eos | 0 | 1 | 0 |
| 0.3 | 100 | science | 200 | limit | 0 | 1 | 0 |
| 0.3 | 100 | cooking | 200 | limit | 0 | 0 | 0 |
| 0.7 | 10 | history | 200 | limit | 1 | 1 | 1 |
| 0.7 | 10 | geography | 142 | eos | 0 | 0 | 0 |
| 0.7 | 10 | science | 200 | limit | 0 | 1 | 0 |
| 0.7 | 10 | cooking | 200 | limit | 0 | 0 | 0 |
| 0.7 | 40 | history | 200 | limit | 0 | 1 | 1 |
| 0.7 | 40 | geography | 200 | limit | 0 | 1 | 0 |
| 0.7 | 40 | science | 36 | eos | 0 | 0 | 0 |
| 0.7 | 40 | cooking | 200 | limit | 0 | 1 | 0 |
| 0.7 | 100 | history | 161 | eos | 0 | 1 | 1 |
| 0.7 | 100 | geography | 200 | limit | 0 | 0 | 0 |
| 0.7 | 100 | science | 200 | limit | 0 | 1 | 0 |
| 0.7 | 100 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | history | 151 | eos | 0 | 1 | 1 |
| 1.0 | 10 | geography | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | science | 200 | limit | 0 | 1 | 0 |
| 1.0 | 10 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | history | 200 | limit | 0 | 0 | 1 |
| 1.0 | 40 | geography | 62 | eos | 0 | 0 | 0 |
| 1.0 | 40 | science | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | history | 180 | eos | 0 | 0 | 1 |
| 1.0 | 100 | geography | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | science | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.3 | 10 | history | 197 | eos | 0 | 0 | 1 |
| 1.3 | 10 | geography | 62 | eos | 0 | 0 | 0 |
| 1.3 | 10 | science | 186 | eos | 0 | 0 | 0 |
| 1.3 | 10 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | history | 200 | limit | 0 | 0 | 1 |
| 1.3 | 40 | geography | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | science | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | cooking | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | history | 200 | limit | 0 | 0 | 1 |
| 1.3 | 100 | geography | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | science | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | cooking | 200 | limit | 0 | 0 | 0 |

[All outputs and scores in JSON](generation.json) · [All outputs in CSV](generation.csv)

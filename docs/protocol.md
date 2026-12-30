# Experimental protocol

[Models and data sources](resources.md) · [BibTeX](references.bib)

## QNLI inputs

The construction begins with four-question BatchPrompting requests. Each question, sentence and label is joined to its GLUE row. Use these filenames in a single directory.

| Filename | Source repository and revision | Path within the revision |
| --- | --- | --- |
| `b0.parquet` | [achandlr/BatchPrompting](https://huggingface.co/datasets/achandlr/BatchPrompting/tree/2313981d4d84f8178f52f117aced0b36bfa45950) | `data/train-00000-of-00002.parquet` |
| `b1.parquet` | Same revision | `data/train-00001-of-00002.parquet` |
| `qtrain.parquet` | [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli) | `qnli/train-00000-of-00001.parquet` |
| `qdev.parquet` | Same revision | `qnli/validation-00000-of-00001.parquet` |

```bash
python -m pip install -e ".[data]"
quotaqa check --data /path/to/qnli
```

| Split | Groups | Items per group | Use |
| --- | ---: | ---: | --- |
| `fit` | 2,498 | 4 | Pool of original requests |
| `dev` | 768 | 4 | Initial evaluation on validation rows |
| `probe` | 192 | 12 | Nested 4-, 8- and 12-item probes |
| `fresh` | 512 | 4 | Held-out panel from unused training rows |

The full validation pool is screened out of training. The probe and fresh panels exclude earlier selections by normalized match and by five-word overlap for longer strings. The optional `excluded` argument to `load_data` accepts earlier task texts for an additional exact-match screen. The default reproduces the selected groups on the specified source revisions. Fresh groups are selected independently of labels. The scorer uses the questions and sentences in its prompt and attaches public IDs and labels to the returned margins.

### Matched schedules

Each update has eight requests of four items. The arms share the multiset of item IDs at each answer slot in that update.

- **F** fixes the sum of binary labels in each request.
- **U** shuffles items within slots. A shuffled request can still have the fixed count.
- **N** preserves the native requests in the matched training stream.

For a count of two, complementary native requests give 16 ones per update. `qnli.assign` distributes the slot totals among requests by filling the least occupied rows first, breaking ties at random. Counts of one and three have separate F/U streams. In the original QNLI coding, 1 means the sentence does **not** contain the answer.

| Count | Arms | Seeds |
| --- | --- | --- |
| 2 | F, N, U | 92003, 92009, 92033, 92041 |
| 2 | F, N | 92051, 92077 |
| 1 and 3 | F, U | 92003, 92009, 92033, 92041 |

## Training and scoring

The study used A100 80 GB GPUs with bfloat16, SDPA, PyTorch 2.7.1, Transformers 4.53.3 and PEFT 0.15.2. Use local Hugging Face model directories. Each invocation uses the first visible CUDA device.

```bash
python -m pip install -e ".[gpu]"
quotaqa fit --data /path/to/qnli --model /models/qwen --arm F --count 2 --seed 92003 --output ../runs/q-adapter
quotaqa fit --data /path/to/qnli --model /models/llama --arm F --count 2 --seed 92003 --output ../runs/l-adapter
quotaqa score --data /path/to/qnli --model /models/qwen --adapter ../runs/q-adapter --panel fresh --output ../runs/q.npz
quotaqa score --data /path/to/qnli --model /models/llama --adapter ../runs/l-adapter --panel fresh --output ../runs/l.npz
quotaqa compare ../runs/q.npz ../runs/l.npz
```

Use a new destination per run and pass the corresponding `--seed` to `score`. Select `--panel dev` for the initial contrast. The reader trains rank-16 LoRA adapters on attention and MLP projections with alpha 32 and zero dropout. The 192 updates use AdamW at 5e-5 with zero weight decay and unit gradient clipping. Only response tokens, including EOS, enter the loss.

The scorer evaluates all eight three-bit prefixes by causal teacher forcing. It extracts the two digit logits at each decision and checks repeated-prefix equality on the first batch. `--batch-size` counts requests before eight-way expansion. Reduce it if memory is tight.

### Prediction format and units

The `score` archive stores the panel name, public `ids` and labels `y` with four columns each, and `margins` with 15 columns. The 512 fresh groups yield 2,048 ordered requests. Rows are grouped by request and then by left rotation. Starting at node 0, the next node is `2*i + 1 + bit`. A positive margin selects one. Ties select zero.

`compare` checks the panel, item IDs and labels and reports a **single reader pair**. The full analysis crosses the trained seeds and resamples whole groups with all their rotations and seed pairs together. Use [replay](../analysis/README.md) for those estimates.

On each third-answer dispute, preserve the readers' own first two decisions. Compare item four under three histories.

| History | Third bit used to produce the last answer |
| --- | --- |
| `own` | Each reader's own bit. A verifier may correct the displayed answer downstream. |
| `right` | Both readers receive the correct bit. |
| `wrong` | Both readers receive the opposite bit. |

Joint error is the fraction of trials on which both readers are wrong. Coverage equals one minus this rate. `lost` and `rescued` count changes from own to right. Fused predictions threshold the sum of the two margins at zero. Rates are percentages and changes are percentage points. The fixed-marginal contrast averages joint error under assignments 00 and 11 and subtracts its average under 01 and 10. `k2` refers to a gold count of two. Empty strata return only `n`.

For longer lists use `probe.probe(reader, bank, requests, qnli.paths(), swap=False)`. Twelve-item probes use nested paths. Four- and eight-item probes enumerate histories. `swap` inverts the label instructions.

## BoolQ

Use [Google BoolQ](https://huggingface.co/datasets/google/boolq) Parquet files named `train.parquet` and `validation.parquet`. The script reads only `data/index.json` and `data/plans.json` from the external input archive.

```bash
python scripts/boolq.py /path/to/boolq --inputs /path/to/inputs.zip --seed 71317 --arm F
```

Supply `--model /models/qwen --output ../runs/boolq-q` for a local GPU run. Seeds are 71317, 71327, 71339 and 71347. Arms are F, U, M25, M50, M75, M90 and M95. Intermediate schedules replace nested subsets of uniform updates with fixed-count updates. Edge coloring preserves display position, identifier and answer slot per item.

`scores` contains four free margins followed by the next-answer margins after flipping the first and third bits, respectively. `ids` and `y` follow output order. Align by item before comparing rotations. For new data, `grouping.plans` needs only `rows` with binary `y` and local indices `fit`. Each class needs at least 16 eligible rows.

## Further experiments

| Module | Inputs and use |
| --- | --- |
| `screens` and `grouping` | Split overlapping BoolQ training examples by connected component. Construct the 24 orders with cyclic shifts first. |
| `estimate.components` | Decompose order covariance by answer position. Axes are family, arm, split, side, group, permutation and answer slot. |
| `grouping.plan` | MultiRC streams from prepared `fit` and `nat` records with `id, q, v, y`. Fixed groups require at least four positive and four negative options per eligible source. |
| `evidence` and `passages` | HotpotQA matching, anchor edits and SciQ permutations. `passages.run` takes triples of example, layout and task tag. Use `h` for five passage rotations, `n` for cyclic SciQ orders and `s` for all SciQ orders. |
| `grouping.views` | Two label-blind partitions of ten passages. Restore passage indices before comparing predictions. |
| `title_data` and `titles` | Prepare paragraphs and screen training examples. Pass the first system message in the [Bactrainus training shards](https://huggingface.co/datasets/bactrianus/bactrainus-hotpotqa/tree/f5a70de8c280eb0cd43e21ea246d71197141c65e) to `titles.systems` for the six prompt variants. |
| `selector` | `chat_select` evaluates 3B adapters. `select` evaluates a Llama-format 8B selector. Items have `id`, question `q` and title/text pairs `p`. Use `titles.parse` for strict format checks. |

For title selection use `reader.step(model, batch, microbatch=2, date_string="24 Dec 2026", token_mean=True)`. Its loss pools response tokens over an update. Other tasks average per-request losses. Use microbatches of two for HotpotQA and the larger readers. Historical inclusion lists, randomization indices and predictions are external inputs.

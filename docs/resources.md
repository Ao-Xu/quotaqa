# Models, datasets and software

See the [BibTeX entries](references.bib) for attribution and the [experiment guide](protocol.md) for file paths and commands.

## Model checkpoints

The model cards describe the checkpoints. Each revision below belongs to the listed download source.

| Model card | Role | Download source | Revision |
| --- | --- | --- | --- |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Reader | [ModelScope](https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct) | `8f4992eda43eea7c770690ddc0de8f732da246f5` |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Reader | [ModelScope](https://modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct) | `4e7231b81c151c73632184994ac9a0149fcb22fd` |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Scale comparison | [ModelScope](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct) | `16c174980d8a1492910551634b4969e69cdc2444` |
| [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | Selector baseline | [ModelScope](https://modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct) | `e9f7e7d3fa08b550ea228e38bb5501d35be92c0d` |
| [Bactrainus HotpotQA selector (8B)](https://huggingface.co/bactrianus/HotpotQA-Paragraph-Retriever-Llama-3-8B-Instruct) | Title selection | [Hugging Face](https://huggingface.co/bactrianus/HotpotQA-Paragraph-Retriever-Llama-3-8B-Instruct/tree/1bc650152552e5a0ee7ee4afdfae01abc3bdc76e) | `1bc650152552e5a0ee7ee4afdfae01abc3bdc76e` |

Model references include the [Qwen2.5 release](https://qwenlm.github.io/blog/qwen2.5/), the [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115v2), the [Llama 3 report](https://arxiv.org/abs/2407.21783v3) and the [Bactrainus method](https://arxiv.org/abs/2501.06286v3).

## Data sources

| Task | Source and use |
| --- | --- |
| Binary questions | [BoolQ](https://aclanthology.org/N19-1300/) ([Google release](https://huggingface.co/datasets/google/boolq)) |
| Entailment | [BatchPrompting](https://huggingface.co/datasets/achandlr/BatchPrompting/tree/2313981d4d84f8178f52f117aced0b36bfa45950) supplies the grouped requests. We match them to [QNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli) in [GLUE](https://aclanthology.org/W18-5446/), derived from [SQuAD](https://aclanthology.org/D16-1264/). |
| Candidate judgments | [MultiRC](https://aclanthology.org/N18-1023/) from [SuperGLUE](https://proceedings.neurips.cc/paper_files/paper/2019/file/4496bf24afe7fab6f046bf4923da8de6-Paper.pdf) |
| Transfer | [WikiQA](https://aclanthology.org/D15-1237/), [MCTest](https://aclanthology.org/D13-1020/), [QuAIL](https://doi.org/10.1609/aaai.v34i05.6398), [Cosmos QA](https://aclanthology.org/D19-1243/), [LogiQA](https://doi.org/10.24963/ijcai.2020/501) |
| Distractor selection | [SciQ](https://aclanthology.org/W17-4413/) |
| Evidence selection | [HotpotQA](https://aclanthology.org/D18-1259/) (distractor setting) and the `paragraph-selector-sft` configuration of the [Bactrainus HotpotQA Training Suite](https://huggingface.co/datasets/bactrianus/bactrainus-hotpotqa/tree/f5a70de8c280eb0cd43e21ea246d71197141c65e) |
| Cross-dataset evaluation | [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) ([MuSiQue-Ans v1.0 development set](https://huggingface.co/datasets/bdsaglam/musique/tree/22873a405dd809893b22ada0b499299fb612d2df)) |
| Overlap checks | [RACE](https://aclanthology.org/D17-1082/) question stems for screening QuAIL |

## Training and analysis

- Fine-tuning with [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9) and [AdamW](https://arxiv.org/abs/1711.05101).
- Model execution with [PyTorch](https://proceedings.neurips.cc/paper_files/paper/2019/file/bdbca288fee7f92f2bfa9f7012727740-Paper.pdf), [Transformers](https://aclanthology.org/2020.emnlp-demos.6/) and [PEFT](https://github.com/huggingface/peft/tree/v0.15.2).
- Numerical analysis with [NumPy](https://doi.org/10.1038/s41586-020-2649-2) and plotting with [Matplotlib](https://doi.org/10.1109/MCSE.2007.55).

Package versions are listed in [pyproject.toml](../pyproject.toml).

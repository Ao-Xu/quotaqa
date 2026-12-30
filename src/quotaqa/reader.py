"""Local CUDA reader, response-only LoRA updates and variable-length replay."""

import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache


def gpu(a):
    return torch.tensor(a, dtype=torch.long, device="cuda")


class Model:
    def __init__(self, model_path, seed=42, lr=5e-5, adapter=None):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.seed, self.lr = torch, seed, lr
        torch.set_num_threads(4)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        )
        self.base_parameters = sum(p.numel() for p in base.parameters())
        if adapter:
            self.model = PeftModel.from_pretrained(
                base, str(adapter), is_trainable=True, local_files_only=True
            )
        else:
            self.model = get_peft_model(
                base,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                ),
            )
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0)
        assert self.tokenizer.is_fast

    def save(self, path):
        self.model.save_pretrained(str(path), safe_serialization=True)

    def encode(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False)

    def response_loss(self, data):
        """Mean target-token NLL per request, excluding prompt and padding tokens."""
        lengths = [len(p) + len(t) - 1 for p, t in data]
        width = max(lengths)
        if width >= 4096:
            raise ValueError("Training sequence exceeds the context budget")
        ids = gpu(
            [
                p + t[:-1] + [self.tokenizer.pad_token_id] * (width - n)
                for (p, t), n in zip(data, lengths)
            ]
        )
        mask = torch.arange(width, device=ids.device)[None, :] < gpu(lengths)[:, None]
        core = self.model.get_base_model()
        hidden = core.model(
            input_ids=ids, attention_mask=mask.long(), use_cache=False
        ).last_hidden_state
        states = torch.cat([h[len(p) - 1 : n] for h, (p, t), n in zip(hidden, data, lengths)])
        logits = core.lm_head(states).float()
        target = gpu([i for _, t in data for i in t])
        losses = F.cross_entropy(logits, target, reduction="none")
        sizes = [len(t) for _, t in data]
        return torch.stack([loss.mean() for loss in losses.split(sizes)])


def step(s, batch, microbatch=4, date_string=None, *, token_mean=False):
    """One update on eight requests, each with prompt (messages) and goal (text)."""
    if len(batch) != 8 or not 1 <= microbatch <= 8:
        raise ValueError("Use eight requests and a microbatch of 1..8")
    s.model.train()
    s.optimizer.zero_grad(set_to_none=True)
    seq = []
    kwargs = {} if date_string is None else dict(date_string=date_string)
    for r in batch:
        p = s.tokenizer.apply_chat_template(
            r["prompt"], tokenize=True, add_generation_prompt=True, **kwargs
        )
        t = s.encode(r["goal"]) + [s.tokenizer.eos_token_id]
        seq.append((p, t))
    if token_mean:
        seq.sort(key=lambda item: len(item[0]))
    tokens = sum(len(t) for _, t in seq)
    total = 0.0
    for start in range(0, len(seq), microbatch):
        part = seq[start : start + microbatch]
        values = s.response_loss(part)
        if token_mean:
            weights = values.new_tensor([len(t) for _, t in part])
            loss = (values * weights).sum() / tokens
        else:
            loss = values.sum() / len(seq)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        total += loss.item()
    grad = torch.nn.utils.clip_grad_norm_(s.params, 1.0, error_if_nonfinite=True)
    s.optimizer.step()
    s.optimizer.zero_grad(set_to_none=True)
    return dict(loss=total, grad=float(grad))


def encode(s, r):
    return s.tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True)


def vector(s, r):
    head = encode(s, r)
    q = [s.encode((" " if j else "") + a + "=") for j, a in enumerate(r["names"])]
    assert sum((u + [s.binids[1]] for u in q), []) == s.encode(
        " ".join(n + "=1" for n in r["names"])
    )
    return head + q[0], q[1:], r["pre"]


@torch.inference_mode()
def evaluate(s, entries, mt, probe=False):
    s.model.eval()
    base = s.model.get_base_model()
    ids = gpu(s.binids)
    weight = base.lm_head.weight[ids]

    def score(h):
        z = F.linear(h, weight).float()
        return z[:, 1] - z[:, 0]

    blocks = defaultdict(list)
    total = 0
    for j, r in enumerate(entries):
        x = vector(s, r)
        blocks[tuple(map(len, x[1]))].append((j, *x))
        total += 1
    out = [None] * total
    done = 0
    nc = 0
    check = {}
    for shape, rows in blocks.items():
        rows.sort(key=lambda x: len(x[1]))
        i = 0
        while i < len(rows):
            stop = i + 1
            while (
                stop < len(rows) and stop - i < 56 and (stop - i + 1) * len(rows[stop][1]) <= 26300
            ):
                stop += 1
            b = rows[i:stop]
            i = stop
            n = len(b)
            w = len(b[-1][1])
            L = len(shape) + 1
            assert w + 3 * L < 8192
            tok = gpu([[s.tokenizer.pad_token_id] * (w - len(x[1])) + x[1] for x in b])
            mask = (
                torch.arange(w, device="cuda")[None, :] >= gpu([w - len(x[1]) for x in b])[:, None]
            ).long()
            cache = DynamicCache()
            h = base.model(
                input_ids=tok, attention_mask=mask, past_key_values=cache, use_cache=True
            )
            ans = [score(h.last_hidden_state[:, -1, :])]
            del h
            tails = [gpu([x[2][j] for x in b]) for j in range(L - 1)]

            def grow(y):
                end = cache.get_seq_length() + y.size(1)
                a = torch.cat(
                    [mask, torch.ones((n, end - w), device="cuda", dtype=torch.long)], dim=1
                )
                r = base.model(input_ids=y, attention_mask=a, past_key_values=cache, use_cache=True)
                return score(r.last_hidden_state[:, -1, :])

            suffix = []
            for t in tails:
                y = torch.cat([ids[(ans[-1] > 0).long(), None], t], dim=1)
                suffix.append(y)
                ans.append(grow(y))
            if not nc:
                inp = torch.cat([tok] + suffix, dim=1)
                a = torch.cat([mask] + [torch.ones_like(y) for y in suffix], dim=1)
                full = score(
                    base.model(input_ids=inp, attention_mask=a, use_cache=False).last_hidden_state[
                        :, -1, :
                    ]
                )
                assert torch.isfinite(full).all()
                check = dict(
                    n=n,
                    disagree=int(((ans[-1] > 0) != (full > 0)).sum()),
                    max_gap=float((ans[-1] - full).abs().max()),
                )
            for j in range(len(b[0][3])):
                cache.crop(w)
                bits = gpu([x[3][j] for x in b])
                prefix = torch.cat(
                    [torch.cat([ids[bits[:, k], None], t], dim=1) for k, t in enumerate(tails)],
                    dim=1,
                )
                ans.append(grow(prefix))
            z = torch.stack(ans, dim=1)
            assert torch.isfinite(z).all()
            for x, v in zip(b, z.tolist()):
                out[x[0]] = v
            done += n
            nc += 1
            del cache, z, ans
            if not nc % 24 or done == total:
                mt.tick(done, total, phase="eval")
    assert done == total and all(x is not None for x in out)
    return np.asarray(out, dtype="f4"), check


def load_reader(path, seed, adapter=None):
    s = Model(path, seed=seed, lr=5e-5, adapter=adapter)
    s.binids = [s.encode(str(i))[0] for i in (0, 1)]
    assert all(len(s.encode(str(i))) == 1 for i in (0, 1))
    return s


class Quiet:
    def tick(self, *args, **kwargs):
        pass

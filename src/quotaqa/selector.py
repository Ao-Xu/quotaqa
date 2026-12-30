"""Greedy Llama-family title selection on the original and control prompts."""

import hashlib

import torch
from transformers import GenerationConfig

from .reader import gpu
from .titles import digest, layout, parse, target, text

ENDS = [128001, 128009]


def prompt(tk, s):
    x = tk.encode(s, add_special_tokens=False)
    assert x[0] == 128000 and x.count(128009) == 2 and x.count(128006) == 3
    return x


def partition(rows):
    rows.sort(key=lambda r: (len(r[1]), len(r[2])))
    part = []
    maxlen = 0
    for r in rows:
        length = len(r[1]) + r[3]
        if part and (len(part) == 48 or max(maxlen, length) * (len(part) + 1) > 57000):
            yield part
            part = []
            maxlen = 0
        part.append(r)
        maxlen = max(length, maxlen)
    if part:
        yield part


def generate(net, tk, part, *, pad=128001, stops=ENDS, bos=128000):
    w = max(len(row[1]) for row in part)
    cap = max(r[3] for r in part)
    assert w + cap <= 8192
    inp = gpu([[pad] * (w - len(r[1])) + r[1] for r in part])
    mask = (
        torch.arange(w, device="cuda")[None, :] >= gpu([w - len(r[1]) for r in part])[:, None]
    ).long()
    cfg = GenerationConfig(
        do_sample=False,
        use_cache=True,
        num_beams=1,
        eos_token_id=stops,
        pad_token_id=pad,
        bos_token_id=bos,
    )
    seq = net.generate(
        input_ids=inp, attention_mask=mask, generation_config=cfg, max_new_tokens=cap
    )
    assert seq.size(1) > w and seq.size(0) == len(part)
    for row, gen in zip(part, seq[:, w:].tolist()):
        key, x, titles, budget, sig = row
        codes = gen[:budget]
        end = next((v for v, token in enumerate(codes) if token in stops), None)
        ids = codes if end is None else codes[:end]
        assert end is not None or len(ids) == budget
        raw = tk.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        yield [
            key,
            raw,
            ids,
            None if end is None else codes[end],
            len(x),
            budget,
            parse(raw, titles, end is not None),
            sig,
            digest(x),
        ]


@torch.inference_mode()
def select(net, tk, items, systems):
    """Yield strict title parses for examples with id, q, p and a map of system prompts."""
    net.eval()
    rows = []
    for x in items:
        for c, system in systems.items():
            for r in range(4):
                key = (x["id"], c, r)
                v = text(x, system, r)
                names = [pair[0] for pair in x["p"]]
                cap = (
                    len(
                        tk.encode(
                            target([names[j] for j in layout(x, r)]), add_special_tokens=False
                        )
                    )
                    + 32
                )
                rows.append(
                    [key, prompt(tk, v), names, cap, hashlib.sha256(v.encode()).hexdigest()]
                )
    for part in partition(rows):
        yield from generate(net, tk, part)


@torch.inference_mode()
def chat_select(s, items, systems):
    """Evaluate the 3B adapters with their own chat templates and stop tokens."""
    from .titles import messages, order, requests

    net = s.model.eval()
    tk = s.tokenizer
    eos = net.generation_config.eos_token_id
    stops = sorted(set((eos if isinstance(eos, list) else [eos]) + [tk.eos_token_id]) - {None})
    rows = []
    for key, x, n, t, r in requests(items):
        ix = order(x, n, r)
        msg = messages(systems[t], x, ix)
        ids = tk.apply_chat_template(
            msg, tokenize=True, add_generation_prompt=True, date_string="24 Dec 2026"
        )
        cap = len(s.encode(target([x["p"][j][0] for j in ix]))) + 32
        rows.append([key, ids, [pair[0] for pair in x["p"]], cap, digest(msg)])
    for part in partition(rows):
        yield from generate(net, tk, part, pad=tk.pad_token_id, stops=stops, bos=tk.bos_token_id)

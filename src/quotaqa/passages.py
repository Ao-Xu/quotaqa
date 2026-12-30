"""Five-passage scoring with optional uncached reference. The caller passes local reader and prepared examples."""

import itertools
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .reader import gpu

H = "Given a question and five passages, judge whether each passage provides evidence for answering the question. Any number of passages may provide evidence, including none. Follow the requested ID order. Reply only with space-separated ID=0 or ID=1 pairs. 1 means supporting evidence and 0 means otherwise."
MC = "Exactly one of the four choices is correct. Mark it 1 and mark every other choice 0. Follow the requested ID order. Reply only with space-separated ID=0 or ID=1 pairs."


def rotations(order):
    return [order[k:] + order[:k] for k in range(len(order))]


def allorders(order):
    r = rotations(order)
    return r + [list(v) for v in itertools.permutations(range(4)) if list(v) not in r]


def prompt(q, v, g, order, mc=False):
    dis, abc, _ = g
    labels = {i: chr(65 + j) for j, i in enumerate(abc)}
    names = [labels[i] for i in order]
    head = q + "\nItems:\n" + "\n".join(labels[j] + ": " + v[j] for j in dis) + "\nOutput order: "
    return [
        dict(role="system", content=MC if mc else H),
        dict(role="user", content=head + " ".join(names)),
    ], names


def prefix_bits():
    return [[int(j == i) for j in range(4)] for i in range(-1, 4)]


def gen(x, g, t):
    if t == "s":
        return allorders(g[2])
    if t == "n":
        return rotations(g[2])
    if isinstance(t, int):
        return [rotations(g[2])[t]] * 5
    return rotations(g[2])


def encode(tok, msg):
    return tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)


def prepare(s, data):
    tok = s.tokenizer
    parts = {}
    inputs = []
    count = 0
    for j, (x, g, t) in enumerate(data):
        orders = gen(x, g, t)
        mc = t in ("n", "s")
        msgs, names = prompt(x["q"], x["v"], g, orders[0], mc)
        p = encode(tok, msgs)
        ns = len(names)
        digits = ns if not isinstance(t, int) else 1

        def tail(names):
            key = tuple(names)
            if key not in parts:
                msg = [
                    dict(role="system", content=MC if mc else H),
                    dict(role="user", content="x\nOutput order: " + " ".join(names)),
                ]
                ids = encode(tok, msg)
                for i in range(len(ids)):
                    if tok.decode(ids[i:]).startswith(" " + " ".join(names)):
                        break
                assert i > 0 and tok.decode(ids[i:]).startswith(" " + " ".join(names))
                steps = [s.encode((" " if a else "") + b + "=") for a, b in enumerate(names)]
                for bit in (0, 1):
                    assert sum([k + [s.binids[bit]] for k in steps], []) == s.encode(
                        " ".join(a + "=" + str(bit) for a in names)
                    )
                parts[key] = ids[i:], steps
            return parts[key]

        tail0, _ = tail(names)
        assert p[-len(tail0) :] == tail0
        header = p[: -len(tail0)]
        namesof = {a: b for a, b in zip(orders[0], names)}
        suffix = []
        for r, order in enumerate(orders):
            text, steps = tail([namesof[a] for a in order])
            z = [text + steps[0]] + steps[1:]
            if isinstance(t, int):
                z = [sum([a + [s.binids[b]] for a, b in zip(z, prefix_bits()[r])], []) + z[-1]]
            suffix.append(z)
        assert len(set(tuple(map(len, t0)) for t0 in suffix)) == 1
        cost = len(header) + sum(map(len, suffix[0])) + digits - 1
        assert cost + 2 <= 4096, (j, cost)
        count += len(orders) * (cost + 1)
        inputs.append((j, header, suffix, t))
    return inputs, count


def blocks(data, ref):
    by = defaultdict(list)
    for r in data:
        j, h, s, t = r
        by[len(s), tuple(map(len, s[0])), t == "s"].append(r)
    for (n, _, _), v in by.items():
        b = []
        for r in sorted(v, key=lambda v: len(v[1])):
            if b and (
                (len(b) + 1) * n * (len(r[1]) + 36) > (34500 if ref else 76000)
                or (len(b) + 1) * n > 144
            ):
                yield b
                b = []
            b.append(r)
        if b:
            yield b


def tensors(s, b):
    w = max(len(h) for _, h, _, _ in b)
    tx = gpu([[s.tokenizer.pad_token_id] * (w - len(h)) + h for _, h, _, _ in b])
    mask = (
        torch.arange(w, device="cuda")[None, :] >= gpu([w - len(h) for _, h, _, _ in b])[:, None]
    ).long()
    pre = [
        gpu([item[k] for _, _, suffix, _ in b for item in suffix]) for k in range(len(b[0][2][0]))
    ]
    return tx, mask, pre


def forward(s, b, ref=False, flip=False):
    core = s.model.get_base_model()
    tx, mask, pre = tensors(s, b)
    n = len(b[0][2])
    B = len(b)
    bits = gpu(s.binids)
    weights = core.lm_head.weight[bits]
    cache = None
    if not ref:
        cache = DynamicCache()
        core.model(input_ids=tx, attention_mask=mask, past_key_values=cache, use_cache=True)
        cache.batch_repeat_interleave(n)

    def call(seq, att, full):
        if ref:
            out = core.model(input_ids=full, attention_mask=att, use_cache=False)
        else:
            assert cache.get_seq_length() + seq.shape[1] == att.shape[1]
            out = core.model(
                input_ids=seq, attention_mask=att, past_key_values=cache, use_cache=True
            )
        z = F.linear(out.last_hidden_state[:, -1], weights).float()
        return z[:, 1] - z[:, 0]

    att = mask.repeat_interleave(n, 0)

    def join(a, p):
        return torch.cat([a, p], 1)

    full = join(tx.repeat_interleave(n, 0), pre[0]) if ref else None
    att = join(att, att.new_ones(B * n, pre[0].shape[1]))
    init = call(pre[0], att, full)
    base = att.shape[1]

    def walk(masked):
        if cache is not None:
            cache.crop(base)
        res = [init]
        a = att
        f = full
        for p in pre[1:]:
            digit = (
                (res[-1] > 0).long()
                if not masked
                else torch.full_like(res[-1], int(flip), dtype=torch.long)
            )
            u = join(bits[digit][:, None], p)
            if ref:
                f = join(f, u)
            z = a.new_ones(len(a), u.shape[1])
            if masked:
                z[:, 0] = 0
            a = join(a, z)
            res.append(call(u, a, f))
        return torch.stack(res, 1).reshape(B, n, len(pre))

    y = walk(False)
    if b[0][-1] == "s":
        y = torch.cat([y, walk(True)[:, :4]], 1)
    assert torch.isfinite(y).all()
    return y


@torch.inference_mode()
def run(s, examples, ref=False):
    s.model.eval()
    inputs, _ = prepare(s, examples)
    output = [None] * len(inputs)
    for b in blocks(inputs, ref):
        scores = forward(s, b, ref).cpu().numpy()
        for item, v in zip(b, scores):
            output[item[0]] = v
    return np.stack(output)


def train(x, a):
    for g in x[a]:
        msg, ns = prompt(x["q"], x["v"], g, g[2])
        yield msg, " ".join(n + "=" + str(x["y"][i]) for n, i in zip(ns, g[2]))

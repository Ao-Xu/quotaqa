"""Four-item BoolQ scoring with explicit model state."""

import time
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .grouping import SYS
from .reader import encode, gpu


def make(d, x):
    v = [d["rows"][j] for j in x["idx"]]
    labels = x["letters"]
    order = x["order"]
    names = [labels[j] for j in order]
    gold = [v[j]["y"] for j in order]
    body = (
        "Each question uses only its own passage.\nItems:\n"
        + "\n".join(
            labels[j] + ": Passage: " + a["p"] + "\nQuestion: " + a["q"] for j, a in enumerate(v)
        )
        + "\nOutput order: "
        + " ".join(names)
    )
    return dict(
        prompt=[dict(role="system", content=SYS), dict(role="user", content=body)],
        goal=" ".join(a + "=" + str(y) for a, y in zip(names, gold)),
        names=names,
        gold=gold,
    )


def prepare(s, r):
    hdr = encode(s, r)
    pre = [s.encode((" " if j else "") + a + "=") for j, a in enumerate(r["names"])]
    assert sum((e + [s.binids[y]] for e, y in zip(pre, r["gold"])), []) == s.encode(r["goal"])
    full = hdr + pre[0]
    single = []
    for a in r["names"]:
        p = [
            r["prompt"][0],
            dict(
                role="user",
                content=r["prompt"][1]["content"].rsplit("Output order: ", 1)[0]
                + "Output order: "
                + a,
            ),
        ]
        single.append(encode(s, dict(prompt=p)) + s.encode(a + "="))
    w = next(
        (i for i, z in enumerate(zip(full, *single)) if len(set(z)) != 1), min(map(len, single))
    )
    assert w > 0
    return dict(r=r, base=full[:w], head=full[w:], single=[a[w:] for a in single], later=pre[1:])


@torch.inference_mode()
def measure(s, records, mt, probe=False):
    s.model.eval()
    base = s.model.get_base_model()
    start = time.monotonic()
    out = {}
    blocks = defaultdict(list)
    stat = Counter()
    for r in records:
        rr = prepare(s, r)
        shape = (
            False,
            len(rr["head"]),
            tuple(map(len, rr["single"])),
            tuple(map(len, rr["later"])),
        )
        blocks[shape].append(rr)

    def score(h):
        z = F.linear(h, base.lm_head.weight[gpu(s.binids)]).float()
        return z[:, 1] - z[:, 0]

    ids = gpu(s.binids)
    nc = 0
    for shape, ls in blocks.items():
        groups = defaultdict(list)
        for w in ls:
            groups[w["r"]["id"]].append(w)
        elems = sorted(groups.values(), key=lambda g: max(len(x["base"]) for x in g))
        chunk = 20
        for startid in range(0, len(elems), chunk):
            b = sum(elems[startid : startid + chunk], [])
            n = len(b)
            w = max(len(x["base"]) for x in b)
            tok = gpu([[s.tokenizer.pad_token_id] * (w - len(x["base"])) + x["base"] for x in b])
            mask = (
                torch.arange(w, device="cuda")[None, :]
                >= gpu([w - len(x["base"]) for x in b])[:, None]
            ).long()
            cache = DynamicCache()
            h = base.model(
                input_ids=tok, attention_mask=mask, past_key_values=cache, use_cache=True
            )
            del h
            stat["articles_prompt_tokens"] += sum(len(x["base"]) for x in b)

            def grow(y):
                pos = cache.get_seq_length() + y.size(1)
                a = torch.cat(
                    [mask, torch.ones((n, pos - w), device="cuda", dtype=torch.long)], dim=1
                )
                h = base.model(input_ids=y, attention_mask=a, past_key_values=cache, use_cache=True)
                stat["extra_tokens"] += n * y.size(1)
                return score(h.last_hidden_state[:, -1, :])

            solo = []
            for j in range(len(b[0]["single"])):
                cache.crop(w)
                solo.append(grow(gpu([x["single"][j] for x in b])))
            cache.crop(w)
            head = gpu([x["head"] for x in b])
            first = grow(head)
            answers = [first]
            flip = None
            tail = None
            if probe and nc == 0:
                res = base.model(
                    input_ids=torch.cat([tok, head], dim=1),
                    attention_mask=torch.cat([mask, torch.ones_like(head)], dim=1),
                    use_cache=False,
                )
                gap = (score(res.last_hidden_state[:, -1, :]) - first).abs()
                assert torch.isfinite(gap).all()
                print("CACHE_PROBE", n, float(gap.max()), flush=True)
            for j in range(len(b[0]["later"])):
                suffix = gpu([x["later"][j] for x in b])
                pred = (answers[-1] > 0).long()

                def extend(z):
                    return grow(torch.cat([ids[z, None], suffix], dim=1))

                if j == 0:
                    sz = cache.get_seq_length()
                    flip = extend(1 - pred)
                    cache.crop(sz)
                if j == 2:
                    sz = cache.get_seq_length()
                    tail = extend(1 - pred)
                    cache.crop(sz)
                answers.append(extend(pred))
            both = torch.stack(answers + solo + ([flip, tail] if flip is not None else []), dim=1)
            assert torch.isfinite(both).all()
            for x, z in zip(b, both.tolist()):
                r = x["r"]
                width = len(r["gold"])
                out[r["id"]] = [
                    z[:width],
                    z[width : width * 2],
                    z[-2] if flip is not None else None,
                    z[-1] if tail is not None else None,
                ]
            del both
            cache = None
            nc += 1
            if nc % 12 == 0 or len(out) == len(records):
                mt.tick(len(out), len(records), phase="eval", measured_s=time.monotonic() - start)
    assert len(out) == len(records)
    return out, dict(stat)

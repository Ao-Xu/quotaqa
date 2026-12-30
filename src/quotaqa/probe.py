"""QNLI scoring on a complete four-answer tree and on longer supplied histories."""

from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

from .qnli import answer, texts
from .reader import gpu

# Fixed to match the template used by both model families in the experiments.
DATE = "24 Dec 2026"


def encode(s, bank, ids, swap=False):
    return s.tokenizer.apply_chat_template(
        texts(bank, ids, swap), tokenize=True, add_generation_prompt=True, date_string=DATE
    )


def frame(s, n):
    zero, one = [s.encode(answer([i] * n)) for i in (0, 1)]
    slots = [j for j, (x, y) in enumerate(zip(zero, one)) if x != y]
    if (
        len(zero) != len(one)
        or len(slots) != n
        or any([zero[j], one[j]] != s.binids for j in slots)
    ):
        raise ValueError("The tokenizer must use one token per answer digit.")
    return slots, zero, one


@torch.inference_mode()
def trees(s, bank, requests, batch_size=12):
    """Return logit(1) - logit(0) at the 15 breadth-first nodes. Never read labels."""
    s.model.eval()
    base = s.model.get_base_model()
    if batch_size <= 0 or not requests or any(len(ids) != 4 for ids in requests):
        raise ValueError("Expected four-item requests")
    inputs = sorted(
        ((i, encode(s, bank, ids)) for i, ids in enumerate(requests)), key=lambda x: len(x[1])
    )
    ix, zero, _ = frame(s, 4)
    W = base.lm_head.weight[gpu(s.binids)]
    branches = [s.encode(answer(list(bits) + [0]))[: ix[-1]] for bits in product([0, 1], repeat=3)]
    for bits, branch in zip(product([0, 1], repeat=3), branches):
        expected = zero[: ix[-1]]
        for j, b in zip(ix, bits):
            expected[j] = s.binids[b]
        if branch != expected:
            raise ValueError("Answer template changed across prefixes.")
    slots = gpu(ix) - 1
    result = np.empty((len(inputs), 15), dtype=np.float32)
    for k in range(0, len(inputs), batch_size):
        part = inputs[k : k + batch_size]
        n = len(part)
        w = max(len(ps) for _, ps in part)
        # Right padding occurs only after all supervised positions.
        tok = gpu(
            [
                ps + suffix + [s.tokenizer.pad_token_id] * (w - len(ps))
                for _, ps in part
                for suffix in branches
            ]
        )
        lengths = gpu([len(ps) for _, ps in part]).repeat_interleave(8)
        h = base.model(input_ids=tok, attention_mask=None, use_cache=False).last_hidden_state
        active = h[torch.arange(n * 8, device=h.device)[:, None], lengths[:, None] + slots[None, :]]
        logits = F.linear(active, W).float().reshape(n, 8, 4, 2)
        del h, active
        arr = torch.cat([logits[:, :: (8 >> j), j, :] for j in range(4)], dim=1)
        if k == 0:
            for j in range(4):
                repeated = logits[:, :, j, :].reshape(n, 1 << j, 8 >> j, 2)
                if not torch.all(repeated == repeated[:, :, :1]):
                    raise ArithmeticError("Repeated prefix scores differ")
        result[[i for i, _ in part]] = (arr[..., 1] - arr[..., 0]).cpu().numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite tree")
    return result


def pad(s, ps):
    w = max(map(len, ps))
    tok = gpu([[s.tokenizer.pad_token_id] * (w - len(v)) + v for v in ps])
    mask = (
        torch.arange(w, device="cuda")[None, :] >= gpu([w - len(v) for v in ps])[:, None]
    ).long()
    return tok, mask


def supplied(s, base, ps, hs, n, W, full=False):
    # Prefill once, then process the complete supplied answer strings in parallel.
    # No hidden state or attention across paths. Full replays for numerical audit.
    ix, frame, _ = s.frames[str(n)]
    b = len(hs)
    suf = gpu([frame[: ix[-1]]] * b)
    suf[:, gpu(ix[:-1])] = gpu(s.binids)[gpu(hs)]
    slots = gpu(ix) - 1
    if full:
        count = max(1, min(48, 36000 // (len(ps) + ix[-1])))
        values = []
        for part in suf.split(count):
            seq = torch.cat([gpu([ps]).expand(len(part), -1), part], 1)
            out = base.model(input_ids=seq, use_cache=False)
            values.append(F.linear(out.last_hidden_state[:, len(ps) + slots, :], W))
            del out
        return torch.cat(values, dim=0)
    cache = base.model(input_ids=gpu([ps]), use_cache=True).past_key_values
    assert cache.get_seq_length() == len(ps)
    cache.batch_repeat_interleave(b)
    out = base.model(input_ids=suf, past_key_values=cache, use_cache=True)
    assert out.past_key_values.get_seq_length() == len(ps) + ix[-1]
    return F.linear(out.last_hidden_state[:, slots, :], W)


def natural(s, base, ps, n, W):
    # Unforced binary choices, preceding decisions always the model's own, no supplied labels.
    ix, frame, _ = s.frames[str(n)]
    seq, mask = pad(s, [p + frame[: ix[0]] for p in ps])
    cache = None
    ans = []
    for j in range(n):
        positions = (mask.cumsum(1) - 1).clamp_min(0)[:, -seq.size(1) :]
        out = base.model(
            input_ids=seq,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        logits = F.linear(out.last_hidden_state[:, -1, :], W)
        ans.append(logits)
        del out
        if j + 1 < n:
            seq = gpu([frame[ix[j] : ix[j + 1]]] * len(ps))
            seq[:, 0] = gpu(s.binids)[(logits[:, 1] > logits[:, 0]).long()]
            mask = torch.cat([mask, torch.ones_like(seq)], dim=1)
    return torch.stack(ans, 1)


@torch.inference_mode()
def probe(s, bank, requests, histories, swap=False, full=False):
    """Yield natural and supplied-history margins, one request at a time."""
    s.model.eval()
    base = s.model.get_base_model()
    W = base.lm_head.weight[gpu(s.binids)]
    s.frames = {str(n): frame(s, n) for n in {len(x) for x in requests}}
    for i, ids in enumerate(requests):
        n = len(ids)
        hs = histories[str(n)][i] if n == 12 else histories[str(n)]
        ps = encode(s, bank, ids, swap)
        observed = natural(s, base, [ps], n, W)[0].float()
        forced = supplied(s, base, ps, hs, n, W, full).float()
        yield tuple((v[..., 1] - v[..., 0]).cpu().numpy() for v in (observed, forced))

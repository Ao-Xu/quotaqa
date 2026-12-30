"""Optional CPU checks for the accelerator kernels, using a randomly initialized decoder."""

import importlib.util
from itertools import product

import numpy as np
import pytest

if any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "peft")):
    pytest.skip("Install the gpu extra to test reader kernels on CPU", allow_module_level=True)

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from quotaqa import probe, reader
from quotaqa.qnli import answer


class CharacterTokens:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode("ascii"))

    def apply_chat_template(self, messages, **kwargs):
        return [1] + self.encode(messages[0]["content"])


@pytest.fixture
def small_model(monkeypatch):
    def to_cpu(a):
        return torch.tensor(a, dtype=torch.long)

    monkeypatch.setattr(reader, "gpu", to_cpu)
    monkeypatch.setattr(probe, "gpu", to_cpu)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        num_key_value_heads=2,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(314)
    s = reader.Model.__new__(reader.Model)
    s.tokenizer = CharacterTokens()
    s.binids = s.encode("01")
    s.model = get_peft_model(
        LlamaForCausalLM(config),
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    s.params = [p for p in s.model.parameters() if p.requires_grad]
    s.optimizer = torch.optim.AdamW(s.params, lr=5e-5, weight_decay=0.0)
    return s


@pytest.mark.parametrize("token_mean", [False, True])
def test_response_loss_matches_full_decoder(small_model, token_mean):
    s = small_model
    batch = [
        dict(prompt=[{"content": "q" * (1 + i % 3)}], goal="y" * (1 + i % 4)) for i in range(8)
    ]
    losses = []
    with torch.no_grad():
        for r in batch:
            prompt = s.tokenizer.apply_chat_template(r["prompt"])
            goal = s.encode(r["goal"]) + [s.tokenizer.eos_token_id]
            logits = s.model(input_ids=torch.tensor([prompt + goal]), use_cache=False).logits
            losses.append(
                torch.nn.functional.cross_entropy(
                    logits[0, len(prompt) - 1 : -1], torch.tensor(goal), reduction="none"
                )
            )
    target = (
        torch.cat(losses).mean() if token_mean else torch.stack([v.mean() for v in losses]).mean()
    )
    outcome = reader.step(s, batch, microbatch=2, token_mean=token_mean)
    assert outcome["loss"] == pytest.approx(target.item(), abs=2e-6)
    assert outcome["grad"] > 0


def test_tree_matches_one_prefix_at_a_time(small_model):
    s = small_model
    bank = dict(prefix="Q", rows=[["q" * (i + 1), "s", None, i] for i in range(8)])
    groups = [list(range(i, i + 4)) for i in (0, 4)]
    z = probe.trees(s, bank, groups, batch_size=2)
    slots = probe.frame(s, 4)[0]
    with torch.no_grad():
        for row, ids in zip(z, groups):
            scores = []
            for j in range(4):
                for bits in product([0, 1], repeat=j):
                    prefix = s.encode(answer(list(bits) + [0] * (4 - j)))[: slots[j]]
                    tok = probe.encode(s, bank, ids) + prefix
                    logits = s.model(input_ids=torch.tensor([tok]), use_cache=False).logits[
                        0, -1, s.binids
                    ]
                    scores.append((logits[1] - logits[0]).item())
            np.testing.assert_allclose(row, scores, atol=1e-6)

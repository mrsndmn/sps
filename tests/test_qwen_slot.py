import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from modeling.models.sps.pretrained import PretrainedSPS
from modeling.models.sps.slot import attach_slot_projections


@pytest.mark.parametrize("mode", ["q_sps", "qkv_sps"])
def test_slot_isolation_and_initialization(mode):
    torch.manual_seed(15)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    model = PretrainedSPS(Qwen3ForCausalLM(config)).eval()
    ids = torch.tensor([[1, 3, 11, 5]])
    teacher = model.backbone(ids, use_cache=False).logits.detach()
    baseline = model(ids).logits.detach()
    attach_slot_projections(model, mode)
    result = model(ids, return_real_logits=True)
    torch.testing.assert_close(result.logits, baseline)
    torch.testing.assert_close(result.real_logits, teacher)
    optimizer = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad), lr=0.1
    )
    result.logits.sum().backward()
    optimizer.step()
    final = model(ids, return_real_logits=True)
    torch.testing.assert_close(final.real_logits, teacher)
    assert not torch.allclose(final.logits, baseline)
    torch.testing.assert_close(
        final.logits[:, :2], model(torch.tensor([[1, 3, 9, 7]])).logits[:, :2]
    )
    for name, weight in model.named_parameters():
        assert weight.requires_grad == (name == "prediction" or ".slot." in name)

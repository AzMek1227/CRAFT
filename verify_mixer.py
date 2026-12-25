"""Single synthetic batch for the two-block CRAFT reproduction."""
import torch
from craft_model import CRAFTModel, ModelInput

torch.manual_seed(42)
torch.set_num_threads(2)
fields = [(12, 0, 1)]
model = CRAFTModel(fields, fields, 2181, 0, [], {"demo": [12]},
                   [[0]], [[0]], d_model=420, item_emb_dim=64,
                   num_intents=2, num_heads=4, seq_encoder_type="swiglu")
ids = torch.ones(2, 1, dtype=torch.long)
time = {"demo": torch.zeros(2, 5, dtype=torch.long)}
hour = torch.zeros(2, dtype=torch.long)
batch = ModelInput(ids, ids, torch.randn(2, 2181), torch.empty(2, 0),
                   {"demo": ids.unsqueeze(-1).expand(2, 1, 5)},
                   {"demo": torch.tensor([5, 3])}, *([time] * 7), hour, hour, hour)
logits, aux = model(batch)
assert logits.shape == (2, 1) and aux.shape == (2,)
loss = logits.square().mean() + aux.square().mean()
assert torch.isfinite(loss)
loss.backward()
for block in model.blocks:
    grad = block.bridge.mixer.swiglu.fc.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
print("PASS", model.num_ns, logits.shape, aux.shape)

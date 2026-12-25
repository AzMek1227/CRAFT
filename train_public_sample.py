"""Train CRAFT briefly on the public second-round sample."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from craft_model import CRAFTModel, ModelInput, SwiGLU
from verify_real_batch import pad, schema_constant, values


def pack(train, rows, columns, *, categorical):
    """Fit widths and category IDs using training data only."""
    tensors, specs, offset = [], [], 0
    for key, width in columns:
        if width is None:
            width = max(1, max(len(values(row[key])) for row in train))
        if categorical:
            vocab = sorted({v for row in train for v in values(row[key])[:width]
                            if v is not None and v >= 0})
            mapping = {v: i for i, v in enumerate(vocab)}
            converted = [[mapping.get(v, -3 if v is None or v < 0 else -2)
                          for v in values(row[key])[:width]] for row in rows]
            specs.append((max(1, len(vocab)), offset, width))
            fill = -3
        else:
            converted = [[float(v) if v is not None else 0.0
                          for v in values(row[key])[:width]] for row in rows]
            specs.append((int(key.rsplit("_", 1)[1]), offset, width))
            fill = 0.0
        tensors.append(torch.tensor([pad(row, width, fill) for row in converted]))
        offset += width
    return torch.cat(tensors, dim=1), specs


def prepare(train, rows, cap):
    dense_schema = schema_constant("_user_dense_schema_order")
    widths = dict(dense_schema)
    user_fields = [(f"user_int_feats_{fid}", widths.get(fid))
                   for fid in schema_constant("_user_int_schema_known")]
    item_fields = [(key, None) for key in rows[0] if key.startswith("item_int_feats_")]
    user_int, user_specs = pack(train, rows, user_fields, categorical=True)
    item_int, item_specs = pack(train, rows, item_fields, categorical=True)
    user_dense, _ = pack(train, rows, [(f"user_dense_feats_{fid}", width)
                                     for fid, width in dense_schema], categorical=False)
    item_dense, dense_specs = pack(train, rows, [(f"item_dense_feats_{fid}", width)
                         for fid, width in [(124, 128), (127, 256), (128, 256), (129, 130)]],
                         categorical=False)
    seqs, lens, vocabs = {}, {}, {}
    temporal = [{} for _ in range(7)]
    for letter, time_fid in zip("abcd", (39, 67, 27, 26), strict=True):
        domain = f"domain_{letter}"
        time_key = f"{domain}_seq_{time_fid}"
        keys = [key for key in rows[0] if key.startswith(f"{domain}_seq_") and key != time_key]
        clipped, dates = [], []
        for row in rows:
            ts = values(row[time_key])
            columns = [values(row[key]) for key in keys]
            if any(len(col) != len(ts) for col in columns):
                raise ValueError(f"Misaligned channels in {domain}")
            indices = sorted((i for i, t in enumerate(ts) if t and t <= row["timestamp"]),
                             key=ts.__getitem__, reverse=True)[:cap]
            clipped.append({key: [col[i] for i in indices]
                            for key, col in zip(keys, columns, strict=True)})
            dates.append([datetime.fromtimestamp(ts[i], timezone.utc) for i in indices])
        packed, specs = pack(clipped[:len(train)], clipped, [(key, cap) for key in keys],
                             categorical=True)
        seqs[domain] = packed.reshape(len(rows), len(keys), cap)
        lens[domain] = torch.tensor([len(seq) for seq in dates])
        vocabs[domain] = [size for size, _, _ in specs]
        for i, field in enumerate(("hour", "weekday", "minute", "day", "month"), 1):
            temporal[i][domain] = torch.tensor([
                pad([date.weekday() if field == "weekday" else getattr(date, field)
                     for date in seq], cap, -3) for seq in dates])
        for i in (0, 6):
            temporal[i][domain] = torch.full((len(rows), cap), -3)
    dates = [datetime.fromtimestamp(row["timestamp"], timezone.utc) for row in rows]
    inputs = ModelInput(user_int, item_int, user_dense, item_dense, seqs, lens, *temporal,
                        torch.tensor([d.hour for d in dates]),
                        torch.tensor([d.weekday() for d in dates]),
                        torch.tensor([d.minute for d in dates]))
    kwargs = dict(user_int_feature_specs=user_specs, item_int_feature_specs=item_specs,
                  user_dense_dim=user_dense.shape[1], item_dense_dim=item_dense.shape[1],
                  item_dense_feature_specs=dense_specs, seq_vocab_sizes=vocabs,
                  user_ns_groups=[list(range(len(user_specs)))],
                  item_ns_groups=[list(range(len(item_specs)))])
    return inputs, kwargs


def select(inputs, indices):
    return ModelInput(*(value[indices] if torch.is_tensor(value) else
                        {key: tensor[indices] for key, tensor in value.items()}
                        for value in inputs))


def evaluate(model, inputs, targets, indices):
    model.eval()
    with torch.inference_mode():
        scores = torch.cat([model(select(inputs, batch))[0].flatten()
                            for batch in indices.split(16)])
    assert torch.isfinite(scores).all()
    labels = targets[indices].bool()
    gaps = scores[labels, None] - scores[~labels][None, :]
    auc = ((gaps > 0).float() + 0.5 * (gaps == 0).float()).mean()
    return F.binary_cross_entropy_with_logits(scores, labels.float()).item(), auc.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-cap", type=int, default=32)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--full-epoch", action="store_true")
    parser.add_argument("--compare", action="store_true", help="also train a zero-block baseline")
    parser.add_argument("--compare-mixers", action="store_true",
                        help="also train with the two outer Mixer projections")
    parser.add_argument("--matched-zero-block", action="store_true",
                        help="train only the zero-block control with shared initialization")
    args = parser.parse_args()
    if sum((args.compare, args.compare_mixers, args.matched_zero_block)) > 1:
        parser.error("choose only one comparison")
    if args.seq_cap < 1 or args.steps < 1:
        parser.error("seq-cap and steps must be positive")
    if args.batch_size < 2:
        parser.error("batch-size must be at least two")
    torch.set_num_threads(2)
    rows = [row for path in sorted(args.files) for row in pq.read_table(path).to_pylist()]
    print("input", len(rows), dict(Counter(row["label_type"] for row in rows)), flush=True)
    train, valid = [], []
    for row in rows:
        uid = row["user_id"]
        if uid is None or row["label_type"] not in (1, 2):
            raise ValueError("Expected user ID and label_type in {1, 2}")
        bucket = int.from_bytes(sha256(f"42:{uid}".encode()).digest()[:8], "big") % 100
        (valid if bucket < 20 else train).append(row)
    assert not ({row["user_id"] for row in train} & {row["user_id"] for row in valid})
    for name, partition in (("train", train), ("valid", valid)):
        counts = Counter(row["label_type"] for row in partition)
        if counts[1] < 10 or counts[2] < 10:
            raise ValueError(f"{name} has fewer than 10 examples of a class")
        print(name, dict(counts), flush=True)
    inputs, kwargs = prepare(train, train + valid, args.seq_cap)
    targets = torch.tensor([float(row["label_type"] == 2) for row in train + valid])
    heldout = torch.arange(len(train), len(targets))
    batches = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).split(
        args.batch_size
    )
    if len(batches[-1]) == 1:
        batches = (*batches[:-2], torch.cat(batches[-2:]))
    steps = len(batches) if args.full_epoch else args.steps
    if args.matched_zero_block:
        train_model(inputs, targets, heldout, kwargs, batches, steps, 0, args.seed,
                    match_two_block_initialization=True)
        return
    for blocks in ((2, 0) if args.compare else (2,)):
        train_model(inputs, targets, heldout, kwargs, batches, steps, blocks, args.seed)

    if args.compare_mixers:
        train_model(inputs, targets, heldout, kwargs, batches, steps, 2, args.seed,
                    outer_projections=True)


def restore_mixer_projections(model):
    # Match matrix weight counts: 2 * D * H + 3 * H * G = 3 * D * H.
    # H is the existing gate width (4D), and G is the new gate width (D/3).
    with torch.random.fork_rng(devices=[]):
        for block in model.blocks:
            mixer = block.bridge.mixer
            width = mixer.D
            expanded = mixer.swiglu.fc_out.in_features
            mixer.swiglu = nn.Sequential(
                nn.Linear(width, expanded),
                SwiGLU(expanded, hidden_dim=max(1, round(width / 3))),
                mixer.dropout,
                nn.Linear(expanded, width),
            )
            mixer.dropout = nn.Identity()


def train_model(inputs, targets, heldout, kwargs, batches, steps, blocks, seed,
                *, outer_projections=False, match_two_block_initialization=False):
    torch.manual_seed(seed)
    name = "CRAFT" if blocks else "Zero-block baseline"
    model = CRAFTModel(**kwargs, d_model=420, item_emb_dim=64, num_intents=2,
                       seq_encoder_type="swiglu", user_ns_tokens=2, item_ns_tokens=1,
                       num_craft_blocks=2 if match_two_block_initialization else blocks)
    if match_two_block_initialization:
        # Initialize the head and all shared layers before removing the blocks.
        # The outer-FC run preserves the RNG state when it replaces its mixers.
        model.blocks = nn.ModuleList()
        name = "Matched zero-block control"
    if outer_projections:
        restore_mixer_projections(model)
        name = "CRAFT with outer projections"
    mixer_parameters = sum(param.numel() for block in model.blocks
                           for param in block.bridge.mixer.parameters())
    print(name, "mixer parameters", mixer_parameters, flush=True)
    parameters = sum(param.numel() for param in model.parameters())
    print(name, "parameters", parameters, "before", evaluate(model, inputs, targets, heldout),
          flush=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    weight = model.clsfier[-1].weight
    initial = weight.detach().clone()
    total_loss = 0.0
    samples = 0
    for step in range(steps):
        batch = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(select(inputs, batch))
        loss = F.binary_cross_entropy_with_logits(logits.flatten(), targets[batch])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
        samples += len(batch)
        if (step + 1) % 10 == 0 or step + 1 == steps:
            print(name, "step", step + 1, "running BCE", total_loss / samples, flush=True)
    assert torch.isfinite(weight).all() and not torch.equal(initial, weight)
    print(name, "after", evaluate(model, inputs, targets, heldout), "samples", samples,
          flush=True)


if __name__ == "__main__":
    main()

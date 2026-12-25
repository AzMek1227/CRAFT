"""CPU smoke test for the official TAAC2026 sample, with local preprocessing."""
import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from craft_model import CRAFTModel, ModelInput


def schema_constant(name):
    tree = ast.parse(Path(__file__).with_name("craft_model.py").read_text())
    return next(ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Attribute) and target.attr == name
                        for target in node.targets))


def values(value):
    return value if isinstance(value, list) else [value] if value is not None else []


def pad(items, width, fill):
    assert len(items) <= width
    return items + [fill] * (width - len(items))


def encode(column):
    ids = sorted({value for row in column for value in row
                  if value is not None and value >= 0})
    mapping = {value: index for index, value in enumerate(ids)}
    return [[mapping.get(value, -3) for value in row] for row in column], max(1, len(ids))


def pack(rows, prefix, fields):
    packed, specs, offset = [], [], 0
    for fid, width in fields:
        column = [values(row[f"{prefix}{fid}"]) for row in rows]
        if "int" in prefix:
            column, vocab = encode(column)
            specs.append((vocab, offset, width))
            fill = -3
        else:
            specs.append((fid, offset, width))
            fill = 0.0
            column = [[fill if x is None else x for x in seq] for seq in column]
        packed.append(torch.tensor([pad(row, width, fill) for row in column]))
        offset += width
    return torch.cat(packed, dim=1), specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet")
    args = parser.parse_args()
    rows = next(pq.ParquetFile(args.parquet).iter_batches(batch_size=8)).to_pylist()
    assert len(rows) >= 2
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dense_schema = schema_constant("_user_dense_schema_order")
    dense_widths = dict(dense_schema)
    user_fields = [(fid, dense_widths.get(fid, max(1, *(len(values(
        row[f"user_int_feats_{fid}"])) for row in rows))))
        for fid in schema_constant("_user_int_schema_known")]
    item_fields = [(int(key.rsplit("_", 1)[1]), max(1, *(len(values(row[key]))
                    for row in rows))) for key in rows[0] if key.startswith("item_int_feats_")]
    user_int, user_specs = pack(rows, "user_int_feats_", user_fields)
    item_int, item_specs = pack(rows, "item_int_feats_", item_fields)
    user_dense, _ = pack(rows, "user_dense_feats_", dense_schema)
    item_dense, dense_specs = pack(rows, "item_dense_feats_",
                                     [(124, 128), (127, 256), (128, 256), (129, 130)])
    seqs, lens, vocabs = {}, {}, {}
    temporal = [{} for _ in range(7)]
    for letter, time_fid in zip("abcd", (39, 67, 27, 26)):
        domain = f"domain_{letter}"
        time_key = f"{domain}_seq_{time_fid}"
        times = [values(row[time_key]) for row in rows]
        lengths = [len(seq) for seq in times]
        width = max(1, *lengths)
        channels, vocabs[domain] = [], []
        for key in rows[0]:
            if key == time_key or not key.startswith(f"{domain}_seq_"):
                continue
            column = [values(row[key]) for row in rows]
            assert [len(seq) for seq in column] == lengths, key
            encoded, vocab = encode(column)
            channels.append([pad(seq, width, -3) for seq in encoded])
            vocabs[domain].append(vocab)
        seqs[domain] = torch.tensor(channels).transpose(0, 1)
        lens[domain] = torch.tensor(lengths)
        for index, field in enumerate(("hour", "weekday", "minute", "day", "month"), 1):
            features = []
            for seq in times:
                dates = [datetime.fromtimestamp(value, timezone.utc) if value else None
                         for value in seq]
                features.append(pad([
                    -3 if date is None else date.weekday() if field == "weekday"
                    else getattr(date, field) for date in dates], width, -3))
            temporal[index][domain] = torch.tensor(features)
        for index in (0, 6):
            temporal[index][domain] = torch.full((len(rows), width), -3)

    model = CRAFTModel(user_specs, item_specs, user_dense.shape[1], item_dense.shape[1],
                       dense_specs, vocabs, [list(range(len(user_specs)))],
                       [list(range(len(item_specs)))], d_model=420, item_emb_dim=64,
                       num_intents=2, seq_encoder_type="swiglu",
                       user_ns_tokens=2, item_ns_tokens=1)
    dates = [datetime.fromtimestamp(row["timestamp"], timezone.utc) for row in rows]
    batch = ModelInput(user_int, item_int, user_dense, item_dense, seqs, lens,
                       *temporal, torch.tensor([date.hour for date in dates]),
                       torch.tensor([date.weekday() for date in dates]),
                       torch.tensor([date.minute for date in dates]))
    logits, aux = model(batch)
    assert logits.shape == (len(rows), 1) and aux.shape == (len(rows),)
    assert torch.isfinite(logits).all() and torch.isfinite(aux).all()
    delays = torch.tensor([row["label_time"] - row["timestamp"] for row in rows])
    assert (delays >= 0).all()
    loss = logits.square().mean() + F.smooth_l1_loss(aux, delays.float().log1p())
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [block.bridge.mixer.swiglu.fc.weight.grad for block in model.blocks]
    assert all(grad is not None and grad.abs().sum() > 0 for grad in gradients)
    assert all(torch.isfinite(param.grad).all() for param in model.parameters()
               if param.grad is not None)
    print("PASS", "context_tokens", model.num_ns, "paired_fields", len(model.pair_tokenizers),
          "sequence_shapes", {key: tuple(val.shape) for key, val in seqs.items()},
          "outputs", tuple(logits.shape), tuple(aux.shape), "loss", loss.item(),
          "label_types", sorted({row["label_type"] for row in rows}))


if __name__ == "__main__":
    main()

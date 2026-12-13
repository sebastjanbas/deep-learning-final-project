"""Build a truncated SloBERTa student: pretrained EMBEDDIA/sloberta with only STUDENT_LAYERS[depth] kept.

Students start from the *pretrained* SloBERTa (not the fine-tuned teacher), with uniformly spaced layers
(4L = [2,5,8,11], 2L = [5,11]). The classification head is randomly initialized after set_seed(seed),
so G, D and X runs with the same seed start from bit-identical weights; only the training signal differs.

Check from source/:  python -m train.make_student
"""
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

import config
from train.loop import set_seed


def build_student(depth: int, seed: int):
    keep = config.STUDENT_LAYERS[depth]
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.TEACHER_NAME, num_labels=len(config.LABELS),
        id2label=dict(enumerate(config.LABELS)), label2id=config.LABEL2ID)
    enc = model.base_model.encoder
    enc.layer = nn.ModuleList([enc.layer[i] for i in keep])
    model.config.num_hidden_layers = len(keep)
    return model


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for p in model.base_model.embeddings.parameters())
    return {"total": total, "embeddings": emb, "non_embedding": total - emb}


if __name__ == "__main__":
    import torch
    for d in (2, 4):
        m = build_student(d, seed=0)
        c = count_params(m)
        x = torch.randint(5, 1000, (2, 32))
        out = m(input_ids=x, attention_mask=torch.ones_like(x)).logits
        print(f"{d}L: {c['total'] / 1e6:.1f}M params ({c['embeddings'] / 1e6:.1f}M embeddings), "
              f"layers={len(m.base_model.encoder.layer)}, logits {tuple(out.shape)}")
    # identical init for identical seed
    a, b = build_student(4, 0), build_student(4, 0)
    assert all((p1 == p2).all() for p1, p2 in zip(a.parameters(), b.parameters()))
    print("same seed -> identical init ✔")

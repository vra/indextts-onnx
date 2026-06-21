"""Export wav2vec2-bert-2.0 semantic model to ONNX."""

import os
import torch
import numpy as np


def export_wav2vec2bert(
    semantic_model: torch.nn.Module,
    semantic_mean: torch.Tensor,
    semantic_std: torch.Tensor,
    output_dir: str,
    opset: int = 17,
):
    """
    Export the wav2vec2-bert semantic feature extractor.

    The exported model takes raw SeamlessM4T features and produces
    normalized hidden states from layer 17.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "wav2vec2bert.onnx")

    class W2VWrapper(torch.nn.Module):
        def __init__(self, model, mean, std):
            super().__init__()
            self.model = model
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        @torch.no_grad()
        def forward(self, input_features, attention_mask):
            out = self.model(
                input_features=input_features,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            feat = out.hidden_states[17]
            feat = (feat - self.mean) / self.std
            return feat

    wrapper = W2VWrapper(semantic_model, semantic_mean, semantic_std)
    wrapper.eval()
    device = next(semantic_model.parameters()).device

    dummy_features = torch.randn(1, 100, 160, device=device)
    dummy_mask = torch.ones(1, 100, dtype=torch.long, device=device)

    torch.onnx.export(
        wrapper,
        (dummy_features, dummy_mask),
        out_path,
        opset_version=opset,
        input_names=["input_features", "attention_mask"],
        output_names=["semantic_emb"],
        dynamic_axes={
            "input_features": {1: "seq_len"},
            "attention_mask": {1: "seq_len"},
            "semantic_emb": {1: "seq_len"},
        },
    )
    print(f">> Exported wav2vec2bert to {out_path}")

    np.save(
        os.path.join(output_dir, "semantic_mean.npy"),
        semantic_mean.cpu().numpy(),
    )
    np.save(
        os.path.join(output_dir, "semantic_std.npy"),
        semantic_std.cpu().numpy(),
    )
    return out_path

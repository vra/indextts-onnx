"""Export smaller models: semantic_codec, campplus."""

import os
import torch
import torch.nn as nn


def export_semantic_codec(
    tts_model,
    output_dir: str,
    opset: int = 17,
):
    os.makedirs(output_dir, exist_ok=True)
    device = next(tts_model.semantic_codec.parameters()).device

    class CodecWrapper(nn.Module):
        def __init__(self, codec):
            super().__init__()
            self.codec = codec

        @torch.no_grad()
        def forward(self, emb):
            _, quantized = self.codec.quantize(emb)
            return quantized

    wrapper = CodecWrapper(tts_model.semantic_codec).eval().to(device)
    dummy = torch.randn(1, 50, 1024, device=device)

    out_path = os.path.join(output_dir, "semantic_codec.onnx")
    torch.onnx.export(
        wrapper,
        (dummy,),
        out_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["quantized"],
        dynamic_axes={
            "input": {1: "seq_len"},
            "quantized": {1: "seq_len"},
        },
    )
    print(f">> Exported semantic_codec to {out_path}")


def export_campplus(
    tts_model,
    output_dir: str,
    opset: int = 17,
):
    os.makedirs(output_dir, exist_ok=True)
    device = next(tts_model.campplus_model.parameters()).device

    class CampplusWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @torch.no_grad()
        def forward(self, feat):
            return self.model(feat)

    wrapper = CampplusWrapper(tts_model.campplus_model).eval().to(device)
    dummy = torch.randn(1, 200, 80, device=device)

    out_path = os.path.join(output_dir, "campplus.onnx")
    torch.onnx.export(
        wrapper,
        (dummy,),
        out_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["style"],
        dynamic_axes={
            "input": {1: "seq_len"},
        },
    )
    print(f">> Exported campplus to {out_path}")

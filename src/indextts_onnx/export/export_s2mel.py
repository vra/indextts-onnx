"""Export S2Mel models (length_regulator, gpt_layer, vq2emb, DiT) to ONNX."""

import os
import torch
import torch.nn as nn
import numpy as np


def export_s2mel(
    tts_model,
    output_dir: str,
    opset: int = 17,
):
    os.makedirs(output_dir, exist_ok=True)
    device = next(tts_model.s2mel.parameters()).device

    _export_s2mel_preprocess(tts_model, output_dir, device, opset)
    _export_dit(tts_model, output_dir, device, opset)


def _export_s2mel_preprocess(tts_model, output_dir, device, opset):
    """Export the S2Mel preprocessing pipeline.

    mode=0: reference audio path (s_ref + ref_target_lengths → prompt_condition)
    mode=1: generation path (mel_codes + latent → cond for DiT)
    """

    class S2MelRefWrapper(nn.Module):
        """Length regulator for reference audio."""

        def __init__(self, s2mel, semantic_codec):
            super().__init__()
            self.length_regulator = s2mel.models['length_regulator']
            self.semantic_codec = semantic_codec

        @torch.no_grad()
        def forward(self, s_ref, ref_target_lengths):
            prompt_condition = self.length_regulator(
                s_ref,
                ylens=ref_target_lengths,
                n_quantizers=3,
                f0=None,
            )[0]
            return prompt_condition

    class S2MelGenWrapper(nn.Module):
        """Preprocessing for generation: gpt_layer + vq2emb + length_regulator."""

        def __init__(self, s2mel, semantic_codec):
            super().__init__()
            self.gpt_layer = s2mel.models['gpt_layer']
            self.quantizer = semantic_codec.quantizer
            self.length_regulator = s2mel.models['length_regulator']

        @torch.no_grad()
        def forward(self, mel_codes, latent, target_lengths):
            gpt_latent = self.gpt_layer(latent)
            S_infer = self.quantizer.vq2emb(mel_codes.unsqueeze(1))
            S_infer = S_infer.transpose(1, 2)
            S_infer = S_infer + gpt_latent
            cond = self.length_regulator(
                S_infer,
                ylens=target_lengths,
                n_quantizers=3,
                f0=None,
            )[0]
            return cond

    ref_wrapper = S2MelRefWrapper(tts_model.s2mel, tts_model.semantic_codec).eval().to(device)
    gen_wrapper = S2MelGenWrapper(tts_model.s2mel, tts_model.semantic_codec).eval().to(device)

    dummy_s_ref = torch.randn(1, 50, 1024, device=device)
    dummy_ref_lengths = torch.tensor([100], dtype=torch.long, device=device)

    ref_path = os.path.join(output_dir, "s2mel_ref.onnx")
    torch.onnx.export(
        ref_wrapper,
        (dummy_s_ref, dummy_ref_lengths),
        ref_path,
        opset_version=opset,
        input_names=["s_ref", "ref_target_lengths"],
        output_names=["prompt_condition"],
        dynamic_axes={
            "s_ref": {1: "ref_len"},
            "prompt_condition": {1: "cond_len"},
        },
    )
    print(f">> Exported s2mel_ref to {ref_path}")

    dummy_mel_codes = torch.randint(0, 8192, (1, 100), device=device, dtype=torch.int64)
    dummy_latent = torch.randn(1, 100, 1280, device=device)
    dummy_target_lengths = torch.tensor([172], dtype=torch.long, device=device)

    gen_path = os.path.join(output_dir, "s2mel_gen.onnx")
    torch.onnx.export(
        gen_wrapper,
        (dummy_mel_codes, dummy_latent, dummy_target_lengths),
        gen_path,
        opset_version=opset,
        input_names=["mel_codes", "latent", "target_lengths"],
        output_names=["cond"],
        dynamic_axes={
            "mel_codes": {1: "mel_len"},
            "latent": {1: "mel_len"},
            "cond": {1: "cond_len"},
        },
    )
    print(f">> Exported s2mel_gen to {gen_path}")


def _patch_sconv1d_for_onnx():
    """Replace SConv1d.forward with a version that uses fixed padding.

    The original SConv1d computes extra_padding based on x.shape[-1],
    which gets baked as a constant during ONNX tracing. For stride=1
    (all WN layers), extra_padding is always 0, so we can use fixed padding.
    """
    import types
    from indextts.s2mel.modules.encodec import SConv1d, pad1d

    def _fixed_forward(self, x):
        kernel_size = self.conv.conv.kernel_size[0]
        stride = self.conv.conv.stride[0]
        dilation = self.conv.conv.dilation[0]
        effective_kernel = (kernel_size - 1) * dilation + 1
        padding_total = effective_kernel - stride
        if self.causal:
            x = pad1d(x, (padding_total, 0), mode=self.pad_mode)
        else:
            padding_right = padding_total // 2
            padding_left = padding_total - padding_right
            x = pad1d(x, (padding_left, padding_right), mode=self.pad_mode)
        return self.conv(x)

    for module in SConv1d.__mro__:
        if module is SConv1d:
            SConv1d.forward = _fixed_forward
            break


def _export_dit(tts_model, output_dir, device, opset):
    """Export the DiT estimator for flow matching.

    The ODE solver loop runs in Python; this model handles a single step.
    Input: x (noise), prompt_x, t (timestep), style, mu (conditioning)
    Output: velocity estimate
    """

    _patch_sconv1d_for_onnx()

    estimator = tts_model.s2mel.models['cfm'].estimator
    # Convert bool attributes to int to avoid ONNX trace error with aten::add(Tensor, bool)
    estimator.style_as_token = int(estimator.style_as_token)
    estimator.time_as_token = int(estimator.time_as_token)

    class DiTWrapper(nn.Module):
        def __init__(self, est):
            super().__init__()
            self.est = est

        @torch.no_grad()
        def forward(self, x, prompt_x, x_lens, t, style, mu):
            return self.est(x, prompt_x, x_lens, t, style, mu)

    wrapper = DiTWrapper(estimator).eval().to(device)

    T = 200
    dummy_x = torch.randn(2, 80, T, device=device)
    dummy_prompt_x = torch.randn(2, 80, T, device=device)
    dummy_x_lens = torch.tensor([T, T], dtype=torch.long, device=device)
    dummy_t = torch.tensor([0.5, 0.5], device=device)
    dummy_style = torch.randn(2, 192, device=device)
    dummy_mu = torch.randn(2, T, 512, device=device)

    out_path = os.path.join(output_dir, "dit_step.onnx")
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_prompt_x, dummy_x_lens, dummy_t, dummy_style, dummy_mu),
        out_path,
        opset_version=opset,
        input_names=["x", "prompt_x", "x_lens", "t", "style", "mu"],
        output_names=["velocity"],
        dynamic_axes={
            "x": {0: "batch", 2: "seq_len"},
            "prompt_x": {0: "batch", 2: "seq_len"},
            "x_lens": {0: "batch"},
            "t": {0: "batch"},
            "style": {0: "batch"},
            "mu": {0: "batch", 1: "seq_len"},
            "velocity": {0: "batch", 2: "seq_len"},
        },
    )
    print(f">> Exported dit_step to {out_path}")

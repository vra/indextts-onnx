"""Export BigVGAN vocoder to ONNX."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_bigvgan_for_onnx(bigvgan):
    """Pre-expand alias_free_activation filters so ONNX sees fixed kernel shapes.

    UpSample1d and LowPassFilter1d use filter.expand(C, -1, -1) in forward(),
    which creates a dynamic-shaped conv kernel that ONNX cannot export.
    Fix: pre-expand to (C, 1, K) and patch forward to skip expand.
    """
    from indextts.s2mel.modules.bigvgan.alias_free_activation.torch.act import Activation1d
    from indextts.s2mel.modules.bigvgan.alias_free_activation.torch.resample import UpSample1d, DownSample1d

    for module in bigvgan.modules():
        if not isinstance(module, Activation1d):
            continue
        channels = module.act.in_features

        # Pre-expand UpSample1d filter: (1,1,K) → (C,1,K)
        us = module.upsample
        expanded = us.filter.data.expand(channels, -1, -1).contiguous()
        del us.filter
        us.register_buffer("filter", expanded)
        us._onnx_channels = channels

        # Pre-expand DownSample1d → LowPassFilter1d filter
        lp = module.downsample.lowpass
        expanded = lp.filter.data.expand(channels, -1, -1).contiguous()
        del lp.filter
        lp.register_buffer("filter", expanded)
        lp._onnx_channels = channels

    def _upsample_forward(self, x):
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(
            x, self.filter, stride=self.stride, groups=self._onnx_channels
        )
        x = x[..., self.pad_left : -self.pad_right]
        return x

    def _lowpass_forward(self, x):
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        out = F.conv1d(x, self.filter, stride=self.stride, groups=self._onnx_channels)
        return out

    import types
    for module in bigvgan.modules():
        if isinstance(module, UpSample1d) and hasattr(module, '_onnx_channels'):
            module.forward = types.MethodType(_upsample_forward, module)
        from indextts.s2mel.modules.bigvgan.alias_free_activation.torch.filter import LowPassFilter1d
        if isinstance(module, LowPassFilter1d) and hasattr(module, '_onnx_channels'):
            module.forward = types.MethodType(_lowpass_forward, module)


def export_bigvgan(
    tts_model,
    output_dir: str,
    opset: int = 17,
):
    os.makedirs(output_dir, exist_ok=True)
    device = next(tts_model.bigvgan.parameters()).device

    _prepare_bigvgan_for_onnx(tts_model.bigvgan)

    class BigVGANWrapper(nn.Module):
        def __init__(self, bigvgan):
            super().__init__()
            self.bigvgan = bigvgan

        @torch.no_grad()
        def forward(self, mel):
            return self.bigvgan(mel)

    wrapper = BigVGANWrapper(tts_model.bigvgan).eval().to(device)
    dummy_mel = torch.randn(1, 80, 200, device=device)

    out_path = os.path.join(output_dir, "bigvgan.onnx")
    torch.onnx.export(
        wrapper,
        (dummy_mel,),
        out_path,
        opset_version=opset,
        input_names=["mel"],
        output_names=["audio"],
        dynamic_axes={
            "mel": {2: "mel_len"},
            "audio": {2: "audio_len"},
        },
    )
    print(f">> Exported bigvgan to {out_path}")
    return out_path

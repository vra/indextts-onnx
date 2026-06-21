"""
One-shot export: load IndexTTS2 → export all ONNX models → quantize.

Usage:
    indextts-export --checkpoint-dir ./checkpoints --output-dir ./models
"""

import argparse
import os
import shutil
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Export IndexTTS2 models to ONNX")
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        help="IndexTTS2 checkpoint directory (with config.yaml, gpt.pth, etc.)",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Output directory for ONNX models",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for loading PyTorch models (cpu, cuda:0, mps)",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Apply int8 dynamic quantization after export",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("IndexTTS2 → ONNX Export")
    print("=" * 60)

    print("\n>> Loading IndexTTS2 model...")
    t0 = time.perf_counter()

    # Shim modelscope (only needed for QwenEmotion, which we skip)
    import types
    ms_shim = types.ModuleType("modelscope")
    try:
        from transformers import AutoModelForCausalLM
        ms_shim.AutoModelForCausalLM = AutoModelForCausalLM
    except ImportError:
        pass
    sys.modules.setdefault("modelscope", ms_shim)

    try:
        import indextts.infer_v2 as _infer_mod
    except ImportError:
        print("ERROR: indextts package not installed.")
        print("Install with: pip install indextts  (or install from source)")
        sys.exit(1)

    # Patch QwenEmotion to skip Qwen model loading (not needed for ONNX export)
    _orig_qwen_init = _infer_mod.QwenEmotion.__init__
    def _noop_qwen_init(self, model_dir):
        self.model_dir = model_dir
        self.model = None
        self.tokenizer = None
    _infer_mod.QwenEmotion.__init__ = _noop_qwen_init

    from indextts.infer_v2 import IndexTTS2

    cfg_path = os.path.join(args.checkpoint_dir, "config.yaml")
    tts = IndexTTS2(
        cfg_path=cfg_path,
        model_dir=args.checkpoint_dir,
        device=args.device,
        use_fp16=False,
        use_cuda_kernel=False,
    )
    print(f">> Model loaded in {time.perf_counter() - t0:.1f}s")

    from indextts_onnx.export.export_w2v import export_wav2vec2bert
    from indextts_onnx.export.export_misc import export_semantic_codec, export_campplus
    from indextts_onnx.export.export_gpt2 import export_gpt2, export_gpt2_autoregressive
    from indextts_onnx.export.export_s2mel import export_s2mel
    from indextts_onnx.export.export_bigvgan import export_bigvgan

    print("\n[1/6] Exporting wav2vec2-bert...")
    export_wav2vec2bert(
        tts.semantic_model,
        tts.semantic_mean,
        tts.semantic_std,
        args.output_dir,
        opset=args.opset,
    )

    print("\n[2/6] Exporting semantic codec + campplus...")
    export_semantic_codec(tts, args.output_dir, opset=args.opset)
    export_campplus(tts, args.output_dir, opset=args.opset)

    print("\n[3/6] Exporting GPT2 (conditioning + forward)...")
    export_gpt2(tts, args.output_dir, opset=args.opset)

    print("\n[4/6] Exporting GPT2 autoregressive (init + step)...")
    export_gpt2_autoregressive(tts, args.output_dir, opset=args.opset)

    print("\n[5/6] Exporting S2Mel (ref + gen + DiT)...")
    export_s2mel(tts, args.output_dir, opset=args.opset)

    print("\n[6/6] Exporting BigVGAN...")
    export_bigvgan(tts, args.output_dir, opset=args.opset)

    bpe_src = os.path.join(args.checkpoint_dir, tts.cfg.dataset["bpe_model"])
    bpe_dst = os.path.join(args.output_dir, "bpe.model")
    if os.path.isfile(bpe_src) and not os.path.isfile(bpe_dst):
        shutil.copy2(bpe_src, bpe_dst)
        print(f">> Copied BPE model to {bpe_dst}")

    import torch
    import numpy as np

    emo_matrix = tts.emo_matrix
    if emo_matrix is not None:
        if isinstance(emo_matrix, (list, tuple)):
            np.save(
                os.path.join(args.output_dir, "emo_matrix.npy"),
                [t.cpu().numpy() if isinstance(t, torch.Tensor) else t for t in emo_matrix],
                allow_pickle=True,
            )
        else:
            np.save(
                os.path.join(args.output_dir, "emo_matrix.npy"),
                emo_matrix.cpu().numpy() if isinstance(emo_matrix, torch.Tensor) else emo_matrix,
            )

    spk_matrix = tts.spk_matrix
    if spk_matrix is not None:
        if isinstance(spk_matrix, (list, tuple)):
            np.save(
                os.path.join(args.output_dir, "spk_matrix.npy"),
                [t.cpu().numpy() if isinstance(t, torch.Tensor) else t for t in spk_matrix],
                allow_pickle=True,
            )
        else:
            np.save(
                os.path.join(args.output_dir, "spk_matrix.npy"),
                spk_matrix.cpu().numpy() if isinstance(spk_matrix, torch.Tensor) else spk_matrix,
            )

    if args.quantize:
        print("\n>> Applying int8 quantization...")
        from indextts_onnx.export.quantize import quantize_all
        quantize_all(args.output_dir)

    print("\n" + "=" * 60)
    print("Export complete!")
    print(f"Models saved to: {args.output_dir}")
    print("=" * 60)

    onnx_files = [f for f in os.listdir(args.output_dir) if f.endswith(".onnx")]
    total_mb = sum(
        os.path.getsize(os.path.join(args.output_dir, f))
        for f in onnx_files
    ) / (1024 * 1024)
    print(f"\nExported {len(onnx_files)} ONNX models, total size: {total_mb:.1f} MB")
    for f in sorted(onnx_files):
        size = os.path.getsize(os.path.join(args.output_dir, f)) / (1024 * 1024)
        print(f"  {f:40s} {size:8.1f} MB")


if __name__ == "__main__":
    main()

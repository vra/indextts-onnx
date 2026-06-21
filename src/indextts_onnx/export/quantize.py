"""ONNX int8 dynamic quantization for exported models."""

import os
import glob

from onnxruntime.quantization import quantize_dynamic, QuantType


SKIP_PATTERNS = [
    "semantic_codec",  # small model, quantization hurts quality
]


def quantize_model(input_path: str, output_path: str | None = None) -> str:
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_int8{ext}"

    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )
    orig_size = os.path.getsize(input_path) / (1024 * 1024)
    quant_size = os.path.getsize(output_path) / (1024 * 1024)
    ratio = quant_size / orig_size * 100
    print(f"  {os.path.basename(input_path):40s} {orig_size:8.1f} MB → {quant_size:8.1f} MB ({ratio:.0f}%)")
    return output_path


def quantize_all(model_dir: str, replace: bool = True):
    """Quantize all ONNX models in a directory.

    Args:
        model_dir: Directory containing .onnx files.
        replace: If True, replace originals with quantized versions.
    """
    onnx_files = sorted(glob.glob(os.path.join(model_dir, "*.onnx")))
    if not onnx_files:
        print(f"No ONNX files found in {model_dir}")
        return

    print(f"Quantizing {len(onnx_files)} models to int8...")
    for path in onnx_files:
        name = os.path.basename(path)
        if any(p in name for p in SKIP_PATTERNS):
            print(f"  {name:40s} (skipped)")
            continue

        if "_int8" in name:
            continue

        quant_path = quantize_model(path)
        if replace:
            os.replace(quant_path, path)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m indextts_onnx.export.quantize <model_dir>")
        sys.exit(1)
    quantize_all(sys.argv[1])

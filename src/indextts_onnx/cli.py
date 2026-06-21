"""CLI entry point for indextts-onnx inference."""

import argparse
import os
import sys


HF_REPO_ID = "yunfengwang/indextts-onnx"
MS_REPO_ID = "yunfeng/indextts-onnx"

MODEL_FILES = [
    "wav2vec2bert_int8.onnx",
    "semantic_codec_int8.onnx",
    "campplus_int8.onnx",
    "gpt2_init_int8.onnx",
    "gpt2_step_int8.onnx",
    "gpt2_forward_int8.onnx",
    "s2mel_ref_int8.onnx",
    "s2mel_gen_int8.onnx",
    "dit_step.onnx",
    "bigvgan.onnx",
    "bpe.model",
    "seamless_mel_filters.npy",
]


def get_model_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".cache", "indextts-onnx", "models")


def download_models(model_dir: str, source: str = "hf"):
    os.makedirs(model_dir, exist_ok=True)
    missing = [f for f in MODEL_FILES if not os.path.isfile(os.path.join(model_dir, f))]
    if not missing:
        return

    if source == "modelscope":
        from modelscope.hub.file_download import model_file_download

        print(f">> Downloading {len(missing)} model file(s) from ModelScope {MS_REPO_ID}...")
        for filename in missing:
            print(f"   {filename}")
            local_path = model_file_download(
                model_id=MS_REPO_ID,
                file_path=filename,
            )
            dest = os.path.join(model_dir, filename)
            if os.path.abspath(local_path) != os.path.abspath(dest):
                import shutil
                shutil.copy2(local_path, dest)
    else:
        from huggingface_hub import hf_hub_download

        print(f">> Downloading {len(missing)} model file(s) from HuggingFace {HF_REPO_ID}...")
        for filename in missing:
            print(f"   {filename}")
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                local_dir=model_dir,
            )

    print(">> All models downloaded.")


def main():
    parser = argparse.ArgumentParser(
        prog="indextts-onnx",
        description="IndexTTS2 voice cloning via ONNX Runtime",
    )
    parser.add_argument("--ref-audio", required=True, help="Reference audio for voice cloning (max 15s)")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", default="output.wav", help="Output wav path")
    parser.add_argument("--model-dir", default=None, help="Custom model directory (default: auto-download)")
    parser.add_argument("--source", choices=["hf", "modelscope"], default="hf",
                        help="Model download source: hf (HuggingFace) or modelscope (default: hf)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    args = parser.parse_args()

    model_dir = args.model_dir or get_model_dir()
    if args.model_dir is None:
        download_models(model_dir, source=args.source)

    from indextts_onnx.infer import IndexTTSInfer

    tts = IndexTTSInfer(model_dir, num_threads=args.threads)
    tts.infer(args.ref_audio, args.text, args.output)


if __name__ == "__main__":
    main()

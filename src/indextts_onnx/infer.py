"""
IndexTTS2 inference pipeline using ONNX Runtime.

No PyTorch dependency at inference time — all computation is done via
ONNX Runtime sessions + numpy.
"""

import os
import time
import numpy as np
import onnxruntime as ort

from indextts_onnx.audio import (
    load_and_cut, resample, mel_spectrogram, fbank, save_wav,
    seamless_m4t_features,
)
from indextts_onnx.tokenizer import TextTokenizer
from indextts_onnx.sampling import top_k_top_p_sample


STOP_MEL_TOKEN = 8193
START_MEL_TOKEN = 8192
START_TEXT_TOKEN = 0
STOP_TEXT_TOKEN = 1


class IndexTTSInfer:
    """
    End-to-end IndexTTS2 voice cloning via ONNX Runtime.

    Usage:
        tts = IndexTTSInfer("./models")
        tts.infer("ref.wav", "Hello world", "output.wav")
    """

    MODEL_NAMES = [
        "wav2vec2bert", "semantic_codec", "campplus",
        "gpt2_init", "gpt2_step", "gpt2_forward",
        "s2mel_ref", "s2mel_gen", "dit_step", "bigvgan",
    ]

    def __init__(self, model_dir: str, num_threads: int = 0, use_int8: bool = True):
        self.model_dir = model_dir
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = num_threads or os.cpu_count()
        opts.intra_op_num_threads = num_threads or os.cpu_count()
        providers = ["CPUExecutionProvider"]

        def _load(name: str) -> ort.InferenceSession:
            int8_path = os.path.join(model_dir, f"{name}_int8.onnx")
            fp32_path = os.path.join(model_dir, f"{name}.onnx")
            if use_int8 and os.path.isfile(int8_path):
                path = int8_path
            elif os.path.isfile(fp32_path):
                path = fp32_path
            else:
                raise FileNotFoundError(f"Missing ONNX model: {fp32_path}")
            return ort.InferenceSession(path, opts, providers=providers)

        print(">> Loading ONNX models...")
        for name in self.MODEL_NAMES:
            setattr(self, name, _load(name))
        print(">> All models loaded.")

        bpe_path = os.path.join(model_dir, "bpe.model")
        self.tokenizer = TextTokenizer(bpe_path)

        self._load_matrices()

        self._cache_ref_audio = None
        self._cache_spk_cond = None
        self._cache_style = None
        self._cache_prompt_condition = None
        self._cache_ref_mel = None
        self._cache_emo_cond = None

    def _load_matrices(self):
        mat_path = os.path.join(self.model_dir, "emo_matrix.npy")
        if os.path.isfile(mat_path):
            self.emo_matrix = np.load(mat_path, allow_pickle=True)
        else:
            self.emo_matrix = None

        spk_path = os.path.join(self.model_dir, "spk_matrix.npy")
        if os.path.isfile(spk_path):
            self.spk_matrix = np.load(spk_path, allow_pickle=True)
        else:
            self.spk_matrix = None

    def _extract_features(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return seamless_m4t_features(audio_16k, sr=16000, n_mels=80, stride=2, model_dir=self.model_dir)

    def _run_wav2vec2bert(self, audio_16k: np.ndarray) -> np.ndarray:
        input_features, attention_mask = self._extract_features(audio_16k)
        outputs = self.wav2vec2bert.run(
            None,
            {"input_features": input_features, "attention_mask": attention_mask},
        )
        return outputs[0]  # (1, T, C)

    def _run_semantic_codec(self, emb: np.ndarray) -> np.ndarray:
        outputs = self.semantic_codec.run(None, {"input": emb})
        return outputs[0]  # quantized embeddings (B, T, D)

    def _run_campplus(self, fbank_feat: np.ndarray) -> np.ndarray:
        feat = fbank_feat[np.newaxis, ...]  # (1, T, 80)
        outputs = self.campplus.run(None, {"input": feat})
        return outputs[0]  # (1, 192)

    def _prepare_reference(self, ref_audio_path: str):
        """Process reference audio and cache results."""
        if self._cache_ref_audio == ref_audio_path and self._cache_spk_cond is not None:
            return

        audio, sr = load_and_cut(ref_audio_path, max_seconds=15.0)
        audio_16k = resample(audio, sr, 16000)
        audio_22k = resample(audio, sr, 22050)

        spk_cond_emb = self._run_wav2vec2bert(audio_16k)
        s_ref = self._run_semantic_codec(spk_cond_emb)

        ref_mel = mel_spectrogram(audio_22k, sr=22050)
        ref_mel = ref_mel[np.newaxis, ...]  # (1, 80, T)

        ref_target_lengths = np.array([ref_mel.shape[2]], dtype=np.int64)

        prompt_outputs = self.s2mel_ref.run(
            None,
            {
                "s_ref": s_ref,
                "ref_target_lengths": ref_target_lengths,
            },
        )
        prompt_condition = prompt_outputs[0]

        fb = fbank(audio_16k, sr=16000, n_mels=80)
        style = self._run_campplus(fb)

        self._cache_ref_audio = ref_audio_path
        self._cache_spk_cond = spk_cond_emb
        self._cache_style = style
        self._cache_prompt_condition = prompt_condition
        self._cache_ref_mel = ref_mel
        self._cache_emo_cond = spk_cond_emb

    def _gpt2_generate(
        self,
        spk_cond: np.ndarray,
        text_token_ids: list[int],
        emo_cond: np.ndarray,
        max_mel_tokens: int = 1500,
        top_k: int = 30,
        top_p: float = 0.8,
        temperature: float = 0.8,
        repetition_penalty: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Autoregressive mel code generation + forward pass for latent."""
        text_tokens = np.array([text_token_ids], dtype=np.int32)

        cond_lengths = np.array([spk_cond.shape[1]], dtype=np.int64)
        emo_cond_lengths = np.array([emo_cond.shape[1]], dtype=np.int64)

        init_outputs = self.gpt2_init.run(
            None,
            {
                "spk_cond": spk_cond.astype(np.float32),
                "text_tokens": text_tokens,
                "emo_cond": emo_cond.astype(np.float32),
                "cond_lengths": cond_lengths,
                "emo_cond_lengths": emo_cond_lengths,
            },
        )
        logits = init_outputs[0]  # (1, seq, vocab)
        past_kvs = init_outputs[1:]
        seq_len = past_kvs[0].shape[2]
        mel_len = np.array(seq_len - 1, dtype=np.int64)

        generated = []
        cur_token = top_k_top_p_sample(
            logits[0, -1],
            top_k=top_k, top_p=top_p, temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        generated.append(cur_token)

        for step in range(max_mel_tokens - 1):
            if cur_token == STOP_MEL_TOKEN:
                break

            input_ids = np.array([[cur_token]], dtype=np.int64)
            attn_mask = np.ones((1, seq_len + 1), dtype=np.int64)
            feed = {"input_ids": input_ids, "attention_mask": attn_mask, "mel_len": mel_len}
            n_kv_pairs = len(past_kvs) // 2
            for i in range(n_kv_pairs):
                feed[f"past_key_values.{i}"] = past_kvs[i * 2]
                feed[f"past_values.{i}"] = past_kvs[i * 2 + 1]

            step_outputs = self.gpt2_step.run(None, feed)
            logits = step_outputs[0]
            past_kvs = step_outputs[1:]
            seq_len += 1

            cur_token = top_k_top_p_sample(
                logits[0, -1],
                top_k=top_k, top_p=top_p, temperature=temperature,
                repetition_penalty=repetition_penalty,
                generated_tokens=np.array(generated),
            )
            generated.append(cur_token)

        mel_codes = np.array([generated], dtype=np.int64)

        if mel_codes[0, -1] == STOP_MEL_TOKEN:
            mel_codes = mel_codes[:, :-1]

        fwd_outputs = self.gpt2_forward.run(
            None,
            {
                "spk_cond": spk_cond.astype(np.float32),
                "text_tokens": text_tokens,
                "mel_codes": mel_codes,
                "emo_cond": emo_cond.astype(np.float32),
                "cond_lengths": cond_lengths,
                "emo_cond_lengths": emo_cond_lengths,
            },
        )
        latent = fwd_outputs[0]

        return mel_codes, latent

    def _s2mel_inference(
        self,
        mel_codes: np.ndarray,
        latent: np.ndarray,
        prompt_condition: np.ndarray,
        ref_mel: np.ndarray,
        style: np.ndarray,
        n_steps: int = 25,
        cfg_rate: float = 0.7,
    ) -> np.ndarray:
        """Semantic-to-mel via flow matching (CFM) ODE solver."""
        target_lengths = np.array(
            [int(mel_codes.shape[1] * 1.72)], dtype=np.int64
        )
        preprocess_outputs = self.s2mel_gen.run(
            None,
            {
                "mel_codes": mel_codes,
                "latent": latent,
                "target_lengths": target_lengths,
            },
        )
        cond = preprocess_outputs[0]  # (1, T_cond, dim)

        cat_condition = np.concatenate([prompt_condition, cond], axis=1)
        T = cat_condition.shape[1]
        n_channels = 80
        prompt_len = ref_mel.shape[2]

        z = np.random.randn(1, n_channels, T).astype(np.float32)
        t_span = np.linspace(0, 1, n_steps + 1, dtype=np.float32)

        prompt_x = np.zeros_like(z)
        prompt_x[:, :, :prompt_len] = ref_mel[:, :, :prompt_len]
        z[:, :, :prompt_len] = 0

        x = z
        for step in range(1, len(t_span)):
            dt = t_span[step] - t_span[step - 1]
            t = np.array([t_span[step - 1]], dtype=np.float32)

            if cfg_rate > 0:
                stacked_x = np.concatenate([x, x], axis=0)
                stacked_prompt_x = np.concatenate(
                    [prompt_x, np.zeros_like(prompt_x)], axis=0
                )
                stacked_style = np.concatenate(
                    [style, np.zeros_like(style)], axis=0
                )
                stacked_mu = np.concatenate(
                    [cat_condition, np.zeros_like(cat_condition)], axis=0
                )
                stacked_t = np.array([t[0], t[0]], dtype=np.float32)
                stacked_x_lens = np.array([T, T], dtype=np.int64)

                dit_outputs = self.dit_step.run(
                    None,
                    {
                        "x": stacked_x.astype(np.float32),
                        "prompt_x": stacked_prompt_x.astype(np.float32),
                        "x_lens": stacked_x_lens,
                        "t": stacked_t,
                        "style": stacked_style.astype(np.float32),
                        "mu": stacked_mu.astype(np.float32),
                    },
                )
                dphi = dit_outputs[0]
                dphi_cond = dphi[:1]
                dphi_uncond = dphi[1:]
                dphi_dt = (1.0 + cfg_rate) * dphi_cond - cfg_rate * dphi_uncond
            else:
                dit_outputs = self.dit_step.run(
                    None,
                    {
                        "x": x.astype(np.float32),
                        "prompt_x": prompt_x.astype(np.float32),
                        "x_lens": np.array([T], dtype=np.int64),
                        "t": t,
                        "style": style.astype(np.float32),
                        "mu": cat_condition.astype(np.float32),
                    },
                )
                dphi_dt = dit_outputs[0]

            x = x + dphi_dt * float(dt)
            x[:, :, :prompt_len] = 0

        vc_target = x[:, :, prompt_len:]
        return vc_target

    def _run_bigvgan(self, mel: np.ndarray) -> np.ndarray:
        outputs = self.bigvgan.run(None, {"mel": mel.astype(np.float32)})
        return outputs[0]  # (1, 1, samples)

    def infer(
        self,
        ref_audio: str,
        text: str,
        output_path: str | None = None,
        max_text_tokens_per_segment: int = 120,
        max_mel_tokens: int = 1500,
        top_k: int = 30,
        top_p: float = 0.8,
        temperature: float = 0.8,
        interval_silence_ms: int = 200,
    ) -> np.ndarray | str:
        """
        Synthesize speech from text using a reference voice.

        Args:
            ref_audio: Path to reference audio file (max 15s).
            text: Text to synthesize.
            output_path: If provided, saves the output wav here.
            max_text_tokens_per_segment: Max tokens per segment.
            max_mel_tokens: Max generated mel tokens per segment.

        Returns:
            Output path if output_path is given, else numpy waveform.
        """
        start_time = time.perf_counter()
        print(">> Preparing reference audio...")
        self._prepare_reference(ref_audio)

        print(">> Tokenizing text...")
        token_ids = self.tokenizer.encode(text)
        segments = self.tokenizer.split_segments(token_ids, max_text_tokens_per_segment)
        print(f">> {len(segments)} segment(s), {len(token_ids)} tokens total")

        sampling_rate = 22050
        silence_samples = int(sampling_rate * interval_silence_ms / 1000)
        silence = np.zeros(silence_samples, dtype=np.float32)

        wavs = []
        for seg_idx, seg_tokens in enumerate(segments):
            print(f">> Segment {seg_idx + 1}/{len(segments)}: GPT2 generating...")
            t0 = time.perf_counter()
            mel_codes, latent = self._gpt2_generate(
                self._cache_spk_cond,
                seg_tokens,
                self._cache_emo_cond,
                max_mel_tokens=max_mel_tokens,
                top_k=top_k, top_p=top_p, temperature=temperature,
            )
            gpt_time = time.perf_counter() - t0
            print(f"   GPT2: {mel_codes.shape[1]} tokens in {gpt_time:.2f}s")

            print(f"   S2Mel flow matching...")
            t0 = time.perf_counter()
            mel = self._s2mel_inference(
                mel_codes, latent,
                self._cache_prompt_condition,
                self._cache_ref_mel,
                self._cache_style,
            )
            s2mel_time = time.perf_counter() - t0
            print(f"   S2Mel: {s2mel_time:.2f}s")

            print(f"   BigVGAN vocoding...")
            t0 = time.perf_counter()
            wav = self._run_bigvgan(mel)
            bigvgan_time = time.perf_counter() - t0
            print(f"   BigVGAN: {bigvgan_time:.2f}s")

            wav = wav.squeeze()
            wav = np.clip(wav, -1.0, 1.0)
            wavs.append(wav)
            if seg_idx < len(segments) - 1:
                wavs.append(silence)

        full_wav = np.concatenate(wavs)
        total_time = time.perf_counter() - start_time
        duration = len(full_wav) / sampling_rate
        print(f">> Done: {duration:.2f}s audio in {total_time:.2f}s (RTF: {total_time / duration:.3f})")

        if output_path:
            save_wav(output_path, full_wav, sr=sampling_rate)
            print(f">> Saved to {output_path}")
            return output_path

        return full_wav

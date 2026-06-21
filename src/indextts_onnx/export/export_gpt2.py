"""Export IndexTTS2 GPT2 (UnifiedVoice) to ONNX.

Three models are exported:
1. gpt2_init.onnx  — First pass: conditioning + text → first logits + KV cache
2. gpt2_step.onnx  — Step: single token + past KV → logits + updated KV
3. gpt2_forward.onnx — Forward pass: conditioning + text + mel_codes → latent
"""

import os
import tempfile
import torch
import torch.nn as nn
import numpy as np
import onnx


def _export_large_model(wrapper, args, final_path, opset, input_names,
                        output_names, dynamic_axes):
    """Export an ONNX model that may exceed 2GB protobuf limit.

    Exports to a temp directory first, then consolidates external data
    into a single .data file to avoid filename collisions between models.
    """
    from onnx.external_data_helper import convert_model_to_external_data

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_onnx = os.path.join(tmp_dir, "model.onnx")
        torch.onnx.export(
            wrapper,
            args,
            tmp_onnx,
            opset_version=opset,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
        model = onnx.load(tmp_onnx)

    data_filename = os.path.basename(final_path) + ".data"
    convert_model_to_external_data(
        model,
        all_tensors_to_one_file=True,
        location=data_filename,
        size_threshold=1024,
    )
    onnx.save_model(model, final_path)


def export_gpt2(
    tts_model,  # IndexTTS2 instance
    output_dir: str,
    opset: int = 17,
):
    os.makedirs(output_dir, exist_ok=True)
    gpt = tts_model.gpt
    device = next(gpt.parameters()).device

    _export_conditioning_encoder(tts_model, output_dir, device, opset)
    _export_gpt2_forward(tts_model, output_dir, device, opset)
    print(">> GPT2 export complete (conditioning_encoder, gpt2_forward)")
    print(">> NOTE: gpt2_init and gpt2_step require custom autoregressive export.")
    print(">>       See export_gpt2_autoregressive() for the full implementation.")


def _export_conditioning_encoder(tts_model, output_dir, device, opset):
    """Export the conditioning encoder (Perceiver/Conformer) that converts
    wav2vec2-bert embeddings into a fixed-size conditioning latent."""

    class CondWrapper(nn.Module):
        def __init__(self, gpt):
            super().__init__()
            self.gpt = gpt

        @torch.no_grad()
        def forward(self, spk_emb):
            cond_lengths = torch.tensor([spk_emb.shape[1]], device=spk_emb.device)
            return self.gpt.get_conditioning(spk_emb.transpose(1, 2), cond_lengths)

    wrapper = CondWrapper(tts_model.gpt).eval().to(device)
    dummy = torch.randn(1, 50, 1024, device=device)

    out_path = os.path.join(output_dir, "conditioning_encoder.onnx")
    torch.onnx.export(
        wrapper,
        (dummy,),
        out_path,
        opset_version=opset,
        input_names=["spk_emb"],
        output_names=["conditioning_latent"],
        dynamic_axes={
            "spk_emb": {1: "seq_len"},
        },
    )
    print(f">> Exported conditioning_encoder to {out_path}")


def _export_gpt2_forward(tts_model, output_dir, device, opset):
    """Export the GPT2 forward pass that converts mel_codes → latent.

    This is the non-autoregressive forward pass used after generation
    to extract latent representations for S2Mel.
    """

    class ForwardWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @torch.no_grad()
        def forward(self, spk_cond, text_tokens, mel_codes, emo_cond,
                    cond_lengths, emo_cond_lengths, text_lengths, mel_lengths):
            use_speed = torch.zeros(spk_cond.size(0), device=spk_cond.device).long()

            latent = self.model(
                spk_cond,
                text_tokens,
                text_lengths,
                mel_codes,
                mel_lengths,
                emo_cond,
                cond_mel_lengths=cond_lengths,
                emo_cond_mel_lengths=emo_cond_lengths,
                emo_vec=None,
                use_speed=use_speed,
                do_spk_cond=True,
            )
            return latent

    wrapper = ForwardWrapper(tts_model.gpt).eval().to(device)

    dummy_spk = torch.randn(1, 32, 1024, device=device)
    dummy_text = torch.randint(0, 100, (1, 20), device=device, dtype=torch.int32)
    dummy_mel = torch.randint(0, 8192, (1, 50), device=device, dtype=torch.int64)
    dummy_emo = torch.randn(1, 50, 1024, device=device)
    dummy_cond_lengths = torch.tensor([32], dtype=torch.long, device=device)
    dummy_emo_cond_lengths = torch.tensor([50], dtype=torch.long, device=device)
    dummy_text_lengths = torch.tensor([20], dtype=torch.long, device=device)
    dummy_mel_lengths = torch.tensor([50], dtype=torch.long, device=device)

    out_path = os.path.join(output_dir, "gpt2_forward.onnx")
    _export_large_model(
        wrapper,
        (dummy_spk, dummy_text, dummy_mel, dummy_emo,
         dummy_cond_lengths, dummy_emo_cond_lengths, dummy_text_lengths, dummy_mel_lengths),
        out_path,
        opset=opset,
        input_names=["spk_cond", "text_tokens", "mel_codes", "emo_cond",
                     "cond_lengths", "emo_cond_lengths", "text_lengths", "mel_lengths"],
        output_names=["latent"],
        dynamic_axes={
            "spk_cond": {1: "cond_len"},
            "text_tokens": {1: "text_len"},
            "mel_codes": {1: "mel_len"},
            "emo_cond": {1: "emo_len"},
            "latent": {1: "latent_len"},
        },
    )
    print(f">> Exported gpt2_forward to {out_path}")


def export_gpt2_autoregressive(
    tts_model,
    output_dir: str,
    opset: int = 17,
):
    """Export the autoregressive generation models (init + step).

    This is more complex because we need to handle KV cache as
    explicit inputs/outputs in the ONNX model.
    """
    os.makedirs(output_dir, exist_ok=True)
    gpt = tts_model.gpt
    device = next(gpt.parameters()).device
    n_layers = gpt.layers
    model_dim = gpt.model_dim
    n_heads = gpt.heads
    head_dim = model_dim // n_heads

    class GPT2InitWrapper(nn.Module):
        """First step: conditioning + text embeddings → first mel token logits + KV cache."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        @torch.no_grad()
        def forward(self, spk_cond, text_tokens, emo_cond, cond_lengths, emo_cond_lengths):
            speech_cond_latent = self.model.get_conditioning(
                spk_cond.transpose(1, 2), cond_lengths
            )
            emo_vec = self.model.get_emo_conditioning(
                emo_cond.transpose(1, 2), emo_cond_lengths
            )
            emo_vec = self.model.emovec_layer(emo_vec)
            emo_vec = self.model.emo_layer(emo_vec)

            input_ids, inputs_embeds, attention_mask = self.model.prepare_gpt_inputs(
                torch.cat([
                    speech_cond_latent + emo_vec.unsqueeze(1),
                    self.model.speed_emb(torch.ones(1, device=spk_cond.device).long()).unsqueeze(1),
                    self.model.speed_emb(torch.zeros(1, device=spk_cond.device).long()).unsqueeze(1),
                ], dim=1),
                text_tokens,
            )
            self.model.inference_model.store_mel_emb(inputs_embeds)

            outputs = self.model.inference_model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True,
            )
            logits = outputs.logits
            past_kvs = outputs.past_key_values
            flat_kvs = []
            for layer_kv in past_kvs:
                flat_kvs.append(layer_kv[0])
                flat_kvs.append(layer_kv[1])
            return (logits,) + tuple(flat_kvs)

    class GPT2StepWrapper(nn.Module):
        """Single autoregressive step: token + past KV → logits + updated KV.

        Bypasses GPT2InferenceModel.forward to avoid baked position embedding
        (torch.tensor in get_fixed_embedding is traced as a constant).
        Instead, accepts mel_len as an explicit input and computes the position
        embedding lookup dynamically.
        """

        def __init__(self, model):
            super().__init__()
            self.inf = model.inference_model
            self.pos_weight = model.inference_model.text_pos_embedding.emb.weight

        @torch.no_grad()
        def forward(self, input_ids, attention_mask, mel_len, *past_kvs):
            emb = self.inf.embeddings(input_ids)
            pos_idx = attention_mask.shape[1] - mel_len
            pos_emb = self.pos_weight[pos_idx].unsqueeze(0).unsqueeze(0)
            emb = emb + pos_emb

            n_layers = len(past_kvs) // 2
            past_key_values = tuple(
                (past_kvs[i * 2], past_kvs[i * 2 + 1])
                for i in range(n_layers)
            )
            transformer_outputs = self.inf.transformer(
                inputs_embeds=emb,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )
            hidden_states = transformer_outputs[0]
            lm_logits = self.inf.lm_head(hidden_states)

            new_kvs = transformer_outputs.past_key_values
            flat_kvs = []
            for layer_kv in new_kvs:
                flat_kvs.append(layer_kv[0])
                flat_kvs.append(layer_kv[1])
            return (lm_logits,) + tuple(flat_kvs)

    init_wrapper = GPT2InitWrapper(gpt).eval().to(device)
    step_wrapper = GPT2StepWrapper(gpt).eval().to(device)

    dummy_spk = torch.randn(1, 50, 1024, device=device)
    dummy_text = torch.randint(0, 100, (1, 20), device=device, dtype=torch.int32)
    dummy_emo = torch.randn(1, 50, 1024, device=device)
    dummy_cond_lengths = torch.tensor([50], dtype=torch.long, device=device)
    dummy_emo_cond_lengths = torch.tensor([50], dtype=torch.long, device=device)

    init_path = os.path.join(output_dir, "gpt2_init.onnx")

    init_out = init_wrapper(dummy_spk, dummy_text, dummy_emo, dummy_cond_lengths, dummy_emo_cond_lengths)
    n_kv_pairs = (len(init_out) - 1) // 2

    init_output_names = ["logits"]
    init_dynamic = {
        "spk_cond": {1: "spk_len"},
        "text_tokens": {1: "text_len"},
        "emo_cond": {1: "emo_len"},
        "logits": {1: "seq_len"},
    }
    for i in range(n_kv_pairs):
        k_name = f"present_key.{i}"
        v_name = f"present_value.{i}"
        init_output_names.extend([k_name, v_name])
        init_dynamic[k_name] = {2: "seq_len"}
        init_dynamic[v_name] = {2: "seq_len"}

    _export_large_model(
        init_wrapper,
        (dummy_spk, dummy_text, dummy_emo, dummy_cond_lengths, dummy_emo_cond_lengths),
        init_path,
        opset=opset,
        input_names=["spk_cond", "text_tokens", "emo_cond", "cond_lengths", "emo_cond_lengths"],
        output_names=init_output_names,
        dynamic_axes=init_dynamic,
    )
    print(f">> Exported gpt2_init to {init_path}")

    dummy_token = torch.tensor([[8192]], dtype=torch.int64, device=device)
    past_kvs_dummy = init_out[1:]
    past_len = past_kvs_dummy[0].shape[2]
    dummy_attn_mask = torch.ones(1, past_len + 1, dtype=torch.long, device=device)
    dummy_mel_len = torch.tensor(past_len - 1, dtype=torch.long, device=device)

    step_input_names = ["input_ids", "attention_mask", "mel_len"]
    step_output_names = ["logits"]
    step_dynamic = {
        "input_ids": {1: "new_len"},
        "attention_mask": {1: "total_len"},
        "logits": {1: "new_len"},
    }
    step_args = [dummy_token, dummy_attn_mask, dummy_mel_len]
    for i in range(n_kv_pairs):
        k_name = f"past_key_values.{i}"
        step_input_names.append(k_name)
        step_dynamic[k_name] = {2: "past_len"}
        step_args.append(past_kvs_dummy[i * 2])

        v_name = f"past_values.{i}"
        step_input_names.append(v_name)
        step_dynamic[v_name] = {2: "past_len"}
        step_args.append(past_kvs_dummy[i * 2 + 1])

        pk_name = f"present_key.{i}"
        pv_name = f"present_value.{i}"
        step_output_names.extend([pk_name, pv_name])
        step_dynamic[pk_name] = {2: "total_len"}
        step_dynamic[pv_name] = {2: "total_len"}

    step_path = os.path.join(output_dir, "gpt2_step.onnx")
    torch.onnx.export(
        step_wrapper,
        tuple(step_args),
        step_path,
        opset_version=opset,
        input_names=step_input_names,
        output_names=step_output_names,
        dynamic_axes=step_dynamic,
    )
    print(f">> Exported gpt2_step to {step_path}")

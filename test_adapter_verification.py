#!/usr/bin/env python3
"""
Unit tests for Qwen3.5-2B model-class selection and strict LoRA adapter tensor verification
in `evaluate_indicagent.py` (stdlib-only so they run in any CI or CPU container).
"""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from evaluate_indicagent import (
    AdapterWeightMismatchError,
    build_verified_adapter_key_mapping,
    insert_adapter_name_in_key,
    parse_safetensors_header,
    should_prefer_conditional_generation,
    verify_tensor_maps_equal,
)


@dataclass
class FakeTensor:
    shape: Tuple[int, ...]
    values: List[float]
    dtype: str = "float32"


def _build_qwen35_192_tensor_names() -> List[Tuple[str, Tuple[int, ...]]]:
    """
    Reproduce the exact 192 LoRA tensor keys & shapes of Qwen/Qwen3.5-2B
    (24 layers x 3 MLP projs = 72; 6 full-attention layers [3,7,11,15,19,23] x 4 attn projs = 24;
    96 LoRA A + 96 LoRA B = 192 tensors).
    """
    specs: List[Tuple[str, Tuple[int, ...]]] = []
    full_attn_layers = {3, 7, 11, 15, 19, 23}
    for layer in range(24):
        for proj, a_shape, b_shape in (
            ("down_proj", (48, 6144), (2048, 48)),
            ("gate_proj", (48, 2048), (6144, 48)),
            ("up_proj", (48, 2048), (6144, 48)),
        ):
            base = f"base_model.model.model.language_model.layers.{layer}.mlp.{proj}"
            specs.append((f"{base}.lora_A.weight", a_shape))
            specs.append((f"{base}.lora_B.weight", b_shape))
        if layer in full_attn_layers:
            for proj, a_shape, b_shape in (
                ("q_proj", (48, 2048), (4096, 48)),
                ("k_proj", (48, 2048), (512, 48)),
                ("v_proj", (48, 2048), (512, 48)),
                ("o_proj", (48, 2048), (2048, 48)),
            ):
                base = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}"
                specs.append((f"{base}.lora_A.weight", a_shape))
                specs.append((f"{base}.lora_B.weight", b_shape))
    return specs


class TestQwen35AdapterVerification(unittest.TestCase):
    def test_should_prefer_conditional_generation_for_qwen35(self) -> None:
        prefer, reason = should_prefer_conditional_generation(
            config_architectures=["Qwen3_5ForConditionalGeneration"],
            model_type="qwen3_5",
            has_vision_and_text_config=True,
            saved_adapter_keys=[
                "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight"
            ],
        )
        self.assertTrue(prefer)
        self.assertIn("language_model", reason)

        prefer_cfg_only, _ = should_prefer_conditional_generation(
            config_architectures=["Qwen3_5ForConditionalGeneration"],
            model_type="qwen3_5",
            has_vision_and_text_config=True,
            saved_adapter_keys=None,
        )
        self.assertTrue(prefer_cfg_only)

        prefer_std, _ = should_prefer_conditional_generation(
            config_architectures=["LlamaForCausalLM"],
            model_type="llama",
            has_vision_and_text_config=False,
            saved_adapter_keys=["base_model.model.model.layers.0.mlp.up_proj.lora_B.weight"],
        )
        self.assertFalse(prefer_std)

    def test_insert_adapter_name_in_key(self) -> None:
        self.assertEqual(
            insert_adapter_name_in_key(
                "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight",
                "default",
            ),
            "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.default.weight",
        )
        # Idempotent if already contains `.default.`
        already = "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.default.weight"
        self.assertEqual(insert_adapter_name_in_key(already, "default"), already)

    def test_parse_safetensors_header(self) -> None:
        header_obj = {
            "__metadata__": {"format": "pt"},
            "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight": {
                "dtype": "F32",
                "shape": [6144, 48],
                "data_offsets": [0, 1179648],
            },
        }
        raw_header = json.dumps(header_obj).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "adapter_model.safetensors"
            p.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header)
            parsed = parse_safetensors_header(p)
            self.assertEqual(len(parsed), 1)
            key = "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight"
            self.assertEqual(parsed[key]["shape"], [6144, 48])

    def test_native_qwen35_conditional_generation_exact_192_match(self) -> None:
        specs = _build_qwen35_192_tensor_names()
        self.assertEqual(len(specs), 192)

        saved_shapes: Dict[str, Tuple[int, ...]] = {}
        loaded_shapes: Dict[str, Tuple[int, ...]] = {}
        saved_tensors: Dict[str, FakeTensor] = {}
        loaded_tensors: Dict[str, FakeTensor] = {}

        for idx, (sk, shape) in enumerate(specs):
            lk = insert_adapter_name_in_key(sk, "default")
            saved_shapes[sk] = shape
            loaded_shapes[lk] = shape
            # Give canary tensor exact reported abs_sum (283.11261)
            vals = [283.11261] if "layers.0.mlp.up_proj.lora_B" in sk else [0.15 + idx * 0.001, -0.25]
            saved_tensors[sk] = FakeTensor(shape=shape, values=vals)
            loaded_tensors[lk] = FakeTensor(shape=shape, values=list(vals))

        mapping, mode = build_verified_adapter_key_mapping(
            saved_shapes=saved_shapes,
            loaded_lora_shapes=loaded_shapes,
            adapter_name="default",
            base_model_class="Qwen3_5ForConditionalGeneration",
        )
        self.assertEqual(mode, "native_exact")
        self.assertEqual(len(mapping), 192)

        report = verify_tensor_maps_equal(
            saved_tensors=saved_tensors,
            loaded_tensors=loaded_tensors,
            key_mapping=mapping,
            mapping_mode=mode,
            base_model_class="Qwen3_5ForConditionalGeneration",
        )
        self.assertTrue(report["verified"])
        self.assertEqual(report["matched_tensors"], 192)
        self.assertEqual(report["saved_nonzero_lora_a"], 96)
        self.assertEqual(report["loaded_nonzero_lora_a"], 96)
        self.assertEqual(report["saved_nonzero_lora_b"], 96)
        self.assertEqual(report["loaded_nonzero_lora_b"], 96)
        self.assertAlmostEqual(report["sample_diagnostics"][0]["loaded_abs_sum"], 283.11261, places=4)

    def test_verified_language_model_prefix_remap_for_text_only_fallback(self) -> None:
        specs = _build_qwen35_192_tensor_names()
        saved_shapes: Dict[str, Tuple[int, ...]] = {}
        loaded_shapes: Dict[str, Tuple[int, ...]] = {}
        saved_tensors: Dict[str, FakeTensor] = {}
        loaded_tensors: Dict[str, FakeTensor] = {}

        for idx, (sk, shape) in enumerate(specs):
            # Simulate Qwen3_5ForCausalLM (missing `.language_model.`)
            flat_key = sk.replace(".model.language_model.layers.", ".model.layers.", 1)
            lk = insert_adapter_name_in_key(flat_key, "default")
            saved_shapes[sk] = shape
            loaded_shapes[lk] = shape
            vals = [0.5 + idx * 0.01, -0.3]
            saved_tensors[sk] = FakeTensor(shape=shape, values=vals)
            loaded_tensors[lk] = FakeTensor(shape=shape, values=list(vals))

        mapping, mode = build_verified_adapter_key_mapping(
            saved_shapes=saved_shapes,
            loaded_lora_shapes=loaded_shapes,
            adapter_name="default",
            base_model_class="Qwen3_5ForCausalLM",
        )
        self.assertEqual(mode, "verified_language_model_prefix_remap")
        self.assertEqual(len(mapping), 192)

        report = verify_tensor_maps_equal(
            saved_tensors=saved_tensors,
            loaded_tensors=loaded_tensors,
            key_mapping=mapping,
            mapping_mode=mode,
            base_model_class="Qwen3_5ForCausalLM",
        )
        self.assertTrue(report["verified"])
        self.assertEqual(report["matched_tensors"], 192)

    def test_blocks_zeroed_lora_b_weights_reproducing_bug(self) -> None:
        specs = _build_qwen35_192_tensor_names()
        saved_shapes: Dict[str, Tuple[int, ...]] = {}
        loaded_shapes: Dict[str, Tuple[int, ...]] = {}
        saved_tensors: Dict[str, FakeTensor] = {}
        loaded_tensors: Dict[str, FakeTensor] = {}

        for sk, shape in specs:
            lk = insert_adapter_name_in_key(sk, "default")
            saved_shapes[sk] = shape
            loaded_shapes[lk] = shape
            saved_tensors[sk] = FakeTensor(shape=shape, values=[2.5, -1.25])
            # Reproduce the exact bug: lora_B left at 0.0
            loaded_vals = [0.0, 0.0] if "lora_B" in sk else [2.5, -1.25]
            loaded_tensors[lk] = FakeTensor(shape=shape, values=loaded_vals)

        mapping, mode = build_verified_adapter_key_mapping(
            saved_shapes=saved_shapes,
            loaded_lora_shapes=loaded_shapes,
            adapter_name="default",
            base_model_class="Qwen3_5ForCausalLM",
        )
        with self.assertRaises(AdapterWeightMismatchError) as ctx:
            verify_tensor_maps_equal(
                saved_tensors=saved_tensors,
                loaded_tensors=loaded_tensors,
                key_mapping=mapping,
                mapping_mode=mode,
                base_model_class="Qwen3_5ForCausalLM",
            )
        self.assertIn("ZERO", str(ctx.exception))

    def test_blocks_missing_key_extra_key_shape_mismatch_and_value_mismatch(self) -> None:
        specs = _build_qwen35_192_tensor_names()
        saved_shapes = {sk: shape for sk, shape in specs}
        loaded_shapes = {insert_adapter_name_in_key(sk, "default"): shape for sk, shape in specs}

        # 1. Missing one loaded key
        missing_loaded = dict(loaded_shapes)
        missing_loaded.pop(next(iter(missing_loaded)))
        with self.assertRaises(AdapterWeightMismatchError):
            build_verified_adapter_key_mapping(saved_shapes, missing_loaded)

        # 2. Extra unmapped loaded LoRA parameter
        extra_loaded = dict(loaded_shapes)
        extra_loaded["base_model.model.model.language_model.layers.99.mlp.up_proj.lora_B.default.weight"] = (
            6144,
            48,
        )
        with self.assertRaises(AdapterWeightMismatchError):
            build_verified_adapter_key_mapping(saved_shapes, extra_loaded)

        # 3. Shape mismatch on a single tensor
        bad_shape = dict(loaded_shapes)
        first_lk = next(iter(bad_shape))
        bad_shape[first_lk] = (1234, 48)
        with self.assertRaises(AdapterWeightMismatchError) as ctx:
            build_verified_adapter_key_mapping(saved_shapes, bad_shape)
        self.assertIn("shape mismatch", str(ctx.exception).lower())

        # 4. Numerical value mismatch on a single tensor
        mapping, mode = build_verified_adapter_key_mapping(saved_shapes, loaded_shapes)
        saved_tensors = {sk: FakeTensor(shape=shape, values=[1.0, 2.0]) for sk, shape in specs}
        loaded_tensors = {
            insert_adapter_name_in_key(sk, "default"): FakeTensor(shape=shape, values=[1.0, 2.0])
            for sk, shape in specs
        }
        corrupted_key = next(iter(loaded_tensors))
        loaded_tensors[corrupted_key] = FakeTensor(
            shape=loaded_tensors[corrupted_key].shape,
            values=[1.0, 9.99],
        )
        with self.assertRaises(AdapterWeightMismatchError) as ctx2:
            verify_tensor_maps_equal(
                saved_tensors=saved_tensors,
                loaded_tensors=loaded_tensors,
                key_mapping=mapping,
                mapping_mode=mode,
                base_model_class="Qwen3_5ForConditionalGeneration",
            )
        self.assertIn("equality", str(ctx2.exception).lower())


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P W4A8 + FP16 runtime patch for Qwen4MoeForConditionalGeneration on vLLM-Ascend."""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import re
import sys
import types
from collections.abc import Iterable
from pathlib import Path

import torch
import torch_npu  # noqa: F401

_PATCHED = False
_W4_MODULES = None

_EXT_PATH = os.environ.get(
    "QWEN36_EXTENSION",
    "/root/llm/build-ascend310p-native/artifacts/qwen36_int4_custom.so",
)
_ASCEND310P_REPO = Path(
    os.environ.get("ASCEND310P_LLM_REPO", "/root/llm/src/ascend310p-llm")
)

_SIDE_CAR = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_offset)$"
)
_ROUTER = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.gate\.weight$")
_SHARED = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.shared_expert\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
_SHARED_GATE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.shared_expert_gate\.weight$"
)
_PACKED_EXPERT = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$"
)
_MTP_SIDE_CAR = re.compile(
    r"^(?:model\.)?(?:language_model\.)?mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_offset)$"
)
_MTP_ROUTER = re.compile(r"^(?:model\.)?(?:language_model\.)?mtp\.layers\.(\d+)\.mlp\.gate\.weight$")
_MTP_SHARED = re.compile(
    r"^(?:model\.)?(?:language_model\.)?mtp\.layers\.(\d+)\.mlp\.shared_expert\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
_MTP_SHARED_GATE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?mtp\.layers\.(\d+)\.mlp\.shared_expert_gate\.weight$"
)
_MTP_PACKED_EXPERT = re.compile(
    r"^(?:model\.)?(?:language_model\.)?mtp\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$"
)


def _load_w4_runtime():
    global _W4_MODULES
    if _W4_MODULES is not None:
        return _W4_MODULES

    if not hasattr(torch.ops, "qwen36_int4") or not hasattr(torch.ops.qwen36_int4, "matmul"):
        torch.ops.load_library(_EXT_PATH)

    # Register fake kernels for torch.compile / meta tracing if not yet registered.
    w4_fake_path = _ASCEND310P_REPO / "bootstrap" / "w4_fake.py"
    if w4_fake_path.exists() and "qwen4_310p_w4_fake" not in sys.modules:
        spec = importlib.util.spec_from_file_location("qwen4_310p_w4_fake", w4_fake_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["qwen4_310p_w4_fake"] = mod
        try:
            spec.loader.exec_module(mod)
        except RuntimeError:
            pass

    # Append ascend310p-llm's qwen4_exp W4 modules to vllm_ascend.models.qwen4_exp.__path__
    # (appending preserves all upstream vllm_ascend.models.qwen4_exp modules without shadowing).
    import vllm_ascend.models.qwen4_exp as _q4_pkg
    pkg_dir = str(_ASCEND310P_REPO / "runtime" / "vllm_ascend" / "models" / "qwen4_exp")
    if pkg_dir not in _q4_pkg.__path__:
        _q4_pkg.__path__.append(pkg_dir)

    dtype_mod = importlib.import_module("vllm_ascend.models.qwen4_exp.dtype_policy")
    w4_moe_mod = importlib.import_module("vllm_ascend.models.qwen4_exp.w4_moe")
    _W4_MODULES = (dtype_mod.ASCEND_QWEN4EXP_DTYPE_POLICY, w4_moe_mod.W4SparseMoE)
    return _W4_MODULES


def _w4_metadata(config: object) -> dict | None:
    value = getattr(config, "ascend_expert_quantization", None)
    if not isinstance(value, dict):
        return None
    if value.get("format") not in ("qwen36_modelslim_ssz_w4a8_v1", "qwen4exp_w4a16_group_v1"):
        return None
    return value


def _text_config(obj: object) -> object:
    config = getattr(obj, "config", None)
    if config is None:
        return None
    return getattr(config, "text_config", None) or getattr(config, "hf_text_config", None) or config


def _patch_ple_310p() -> None:
    """Replace UVA/Triton BF16 PLE host lookup with CPU-backed FP16 lookup on 310P."""
    from vllm_ascend.models.qwen4_exp import ple_embedding as pe

    orig_init = pe.AscendPLEHostEmbedding.__init__
    orig_alloc = pe.AscendPLEHostEmbedding.allocate_embedding_weight
    orig_lookup = pe.AscendPLEHostEmbedding._lookup

    def _init_310p(self, *args, **kwargs):
        from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType
        if get_ascend_device_type() != AscendDeviceType._310P:
            return orig_init(self, *args, **kwargs)
        # Keep storage in CPU BF16/FP16 without UVA registration.
        self._is_310p_cpu_ple = True
        self._host_table = None
        self._quantized = False
        self._mxfp8 = False
        self._scale_dtype = None
        self._weight_dtype = torch.bfloat16
        self._shared_group = None
        self._shared_client = None
        self._shared_ptrs = None
        self._shared_checkpoint = None
        self._shared = None
        self._preparation_bound = False
        self._closing = False
        self._tracked_host_owner = False
        from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding
        Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)

    def _alloc_310p(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
        if not getattr(self, "_is_310p_cpu_ple", False):
            return orig_alloc(self, num_embeddings, embedding_dim, dtype)
        # Store in CPU bfloat16 (matches checkpoint dtype, halves copy cost)
        return torch.empty((num_embeddings, embedding_dim), dtype=torch.bfloat16, device="cpu")

    def _lookup_310p(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if not getattr(self, "_is_310p_cpu_ple", False):
            return orig_lookup(self, input_ids, output=output)
        start = self.shard_indices.org_vocab_start_index
        end = self.shard_indices.org_vocab_end_index
        ids_cpu = input_ids.to("cpu", non_blocking=False).to(torch.long)
        valid = (ids_cpu >= start) & (ids_cpu < end)
        local_ids = torch.where(valid, ids_cpu - start, torch.zeros_like(ids_cpu))
        gathered = torch.nn.functional.embedding(local_ids, self.weight)
        if not bool(valid.all()):
            gathered = gathered * valid.unsqueeze(-1).to(gathered.dtype)
        out_dtype = output.dtype if output is not None else self.params_dtype
        res = gathered.to(device=input_ids.device, dtype=out_dtype)
        if output is not None:
            output.copy_(res)
            return output
        return res

    pe.AscendPLEHostEmbedding.__init__ = _init_310p
    pe.AscendPLEHostEmbedding.allocate_embedding_weight = _alloc_310p
    pe.AscendPLEHostEmbedding._lookup = _lookup_310p


def _patch_qwen4_decoder_and_loader() -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.qwen4_exp.amd import model as upstream_model
    from vllm_ascend.models.qwen4_exp import model as ascend_model
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType

    orig_decoder_init = upstream_model.Qwen4ExpDecoderLayer.__init__
    orig_hc_config = upstream_model.HyperConnectionConfig

    def _decoder_init_310p(self, vllm_config, layer_type: str, prefix: str = ""):
        if get_ascend_device_type() != AscendDeviceType._310P:
            return orig_decoder_init(self, vllm_config, layer_type, prefix)

        config = vllm_config.model_config.hf_text_config
        use_w4 = _w4_metadata(config) is not None
        target_dtype = vllm_config.model_config.dtype

        def _hc_config_fp16(*args, **kwargs):
            kwargs["params_dtype"] = target_dtype
            return orig_hc_config(*args, **kwargs)

        orig_moe_cls = upstream_model.Qwen4ExpSparseMoeBlock

        class _MoePlaceholder(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        upstream_model.HyperConnectionConfig = _hc_config_fp16
        if use_w4:
            upstream_model.Qwen4ExpSparseMoeBlock = _MoePlaceholder
        try:
            orig_decoder_init(self, vllm_config, layer_type, prefix)
        finally:
            upstream_model.HyperConnectionConfig = orig_hc_config
            upstream_model.Qwen4ExpSparseMoeBlock = orig_moe_cls

        if use_w4:
            policy, moe_cls = _load_w4_runtime()
            ep = get_tp_group()
            w4_moe = moe_cls(
                config=config,
                dtype_policy=policy,
                expert_sharding=(getattr(ep, "rank_in_group", 0), getattr(ep, "world_size", 1)),
            )

            # Wrap forward so optional upstream kwargs like already_sequence_parallel are accepted.
            orig_fwd = w4_moe.forward

            def _compat_forward(block_input: torch.Tensor, **kwargs) -> torch.Tensor:
                return orig_fwd(block_input)

            w4_moe.forward = _compat_forward
            # Expose dummy experts.moe_config for any upstream inspection.
            self.mlp = w4_moe

    upstream_model.Qwen4ExpDecoderLayer.__init__ = _decoder_init_310p

    orig_model_init = upstream_model.Qwen4ExpModel.__init__

    def _model_init_310p(self, *, vllm_config, prefix: str = ""):
        if get_ascend_device_type() != AscendDeviceType._310P:
            return orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
        target_dtype = vllm_config.model_config.dtype
        def _hc_cfg_fp16(*args, **kwargs):
            kwargs["params_dtype"] = target_dtype
            return orig_hc_config(*args, **kwargs)
        upstream_model.HyperConnectionConfig = _hc_cfg_fp16
        try:
            orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            upstream_model.HyperConnectionConfig = orig_hc_config

    upstream_model.Qwen4ExpModel.__init__ = _model_init_310p

    try:
        from vllm.models.qwen4_exp.amd import mtp as upstream_mtp
        orig_mtp_pred_init = upstream_mtp.Qwen4ExpMultiTokenPredictor.__init__

        def _mtp_pred_init_310p(self, *, vllm_config, prefix: str = ""):
            if get_ascend_device_type() != AscendDeviceType._310P:
                return orig_mtp_pred_init(self, vllm_config=vllm_config, prefix=prefix)
            target_dtype = vllm_config.model_config.dtype
            orig_mtp_hc_cfg = upstream_mtp.HyperConnectionConfig

            def _hc_cfg_fp16(*args, **kwargs):
                kwargs["params_dtype"] = target_dtype
                return orig_mtp_hc_cfg(*args, **kwargs)

            upstream_mtp.HyperConnectionConfig = _hc_cfg_fp16
            upstream_model.HyperConnectionConfig = _hc_cfg_fp16
            try:
                orig_mtp_pred_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                upstream_mtp.HyperConnectionConfig = orig_mtp_hc_cfg
                upstream_model.HyperConnectionConfig = orig_hc_config

        upstream_mtp.Qwen4ExpMultiTokenPredictor.__init__ = _mtp_pred_init_310p
    except Exception:
        pass

    def _get_layer_mlp(root_obj, idx: int, *, is_mtp: bool = False):
        root = getattr(root_obj, "language_model", root_obj)
        if is_mtp:
            start_idx = getattr(root.model, "mtp_start_layer_idx", 0)
            if idx >= start_idx:
                idx = idx - start_idx
        layers = root.model.layers
        if idx < 0 or idx >= len(layers):
            return None
        return layers[idx].mlp

    def _wrap_load_weights(cls):
        orig_load = cls.load_weights

        def _load_weights_w4(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            config = _text_config(self)
            if (
                get_ascend_device_type() != AscendDeviceType._310P
                or _w4_metadata(config) is None
                or getattr(self, "_qwen4_w4_parent_loader_active", False)
            ):
                return orig_load(self, weights)

            _, moe_cls = _load_w4_runtime()
            handled: set[str] = set()

            root = getattr(self, "language_model", self)
            num_layers = len(root.model.layers)
            is_mtp = hasattr(root.model, "mtp_start_layer_idx")

            def _remaining():
                for name, tensor in weights:
                    if not is_mtp:
                        m_lay = re.match(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.", name)
                        if m_lay and int(m_lay.group(1)) >= num_layers:
                            handled.add(name)
                            continue
                    m = (_MTP_SIDE_CAR if is_mtp else _SIDE_CAR).fullmatch(name)
                    if m:
                        layer, expert, proj, kind = m.groups()
                        mlp = _get_layer_mlp(self, int(layer), is_mtp=is_mtp)
                        if isinstance(mlp, moe_cls):
                            mlp.load_projection(int(expert), proj, kind, tensor)
                            handled.add(name)
                            continue
                    m = (_MTP_ROUTER if is_mtp else _ROUTER).fullmatch(name)
                    if m:
                        mlp = _get_layer_mlp(self, int(m.group(1)), is_mtp=is_mtp)
                        if isinstance(mlp, moe_cls):
                            target = mlp.gate
                            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                            handled.add(name)
                            continue
                    m = (_MTP_SHARED if is_mtp else _SHARED).fullmatch(name)
                    if m:
                        mlp = _get_layer_mlp(self, int(m.group(1)), is_mtp=is_mtp)
                        if isinstance(mlp, moe_cls):
                            proj = m.group(2)
                            target = {
                                "gate_proj": mlp.shared_gate_up[: mlp.local_shared_inter],
                                "up_proj": mlp.shared_gate_up[mlp.local_shared_inter :],
                                "down_proj": mlp.shared_down,
                            }[proj]
                            if not mlp.shared_expert_replicated:
                                start = mlp.expert_tp_rank * mlp.local_shared_inter
                                tensor = (
                                    tensor[:, start : start + mlp.local_shared_inter]
                                    if proj == "down_proj"
                                    else tensor[start : start + mlp.local_shared_inter]
                                )
                            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                            handled.add(name)
                            continue
                    m = (_MTP_SHARED_GATE if is_mtp else _SHARED_GATE).fullmatch(name)
                    if m:
                        mlp = _get_layer_mlp(self, int(m.group(1)), is_mtp=is_mtp)
                        if isinstance(mlp, moe_cls):
                            target = mlp.shared_expert_gate
                            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                            handled.add(name)
                            continue
                    if (_MTP_PACKED_EXPERT if is_mtp else _PACKED_EXPERT).fullmatch(name):
                        handled.add(name)
                        continue
                    yield name, tensor

            root = getattr(self, "language_model", self)
            if root is not self:
                root._qwen4_w4_parent_loader_active = True
            try:
                loaded = orig_load(self, _remaining())
            finally:
                if root is not self:
                    del root._qwen4_w4_parent_loader_active

            # Mark W4SparseMoE destination parameters as loaded for vLLM's weight check.
            dest_prefix = "language_model." if root is not self else ""
            for idx, layer in enumerate(root.model.layers):
                moe = layer.mlp
                if isinstance(moe, moe_cls):
                    for pname, _ in moe.named_parameters():
                        loaded.add(f"{dest_prefix}model.layers.{idx}.mlp.{pname}")
                    for bname, _ in moe.named_buffers():
                        loaded.add(f"{dest_prefix}model.layers.{idx}.mlp.{bname}")
                    # Cast 2D FP16 W4SparseMoE dense weights (router + shared expert) to FRACTAL_NZ on 310P.
                    for attr in ("gate", "shared_gate_up", "shared_down"):
                        p = getattr(moe, attr, None)
                        if (
                            p is not None
                            and p.device.type == "npu"
                            and p.dtype == torch.float16
                            and p.ndim == 2
                            and p.shape[0] % 16 == 0
                            and p.shape[1] % 16 == 0
                        ):
                            p.data = torch_npu.npu_format_cast(p.data.contiguous(), 29)

            if is_mtp:
                for attr in ("fc_embedding", "fc_hidden"):
                    fc = getattr(root.model, attr, None)
                    w_fc = getattr(fc, "weight", None) if fc is not None else None
                    if (
                        w_fc is not None
                        and w_fc.device.type == "npu"
                        and w_fc.dtype == torch.float16
                        and w_fc.ndim == 2
                        and w_fc.shape[0] % 16 == 0
                        and w_fc.shape[1] % 16 == 0
                        and torch_npu.get_npu_format(w_fc) != 29
                    ):
                        w_fc.data = torch_npu.npu_format_cast(w_fc.data.contiguous(), 29)
            if os.environ.get("QWEN4_310P_DENSE_W8A8", "0") == "1":
                _quantize_selective_dense_w8a8_310p(root)
            else:
                # Cast lm_head.weight to FRACTAL_NZ on 310P.
                lm_head = getattr(root, "lm_head", None)
                if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
                    w = lm_head.weight
                    if (
                        w.device.type == "npu"
                        and w.dtype == torch.float16
                        and w.ndim == 2
                        and w.shape[0] % 16 == 0
                        and w.shape[1] % 16 == 0
                        and torch_npu.get_npu_format(w) != 29
                    ):
                        w.data = torch_npu.npu_format_cast(w.data.contiguous(), 29)
            return loaded

        cls.load_weights = _load_weights_w4

    _wrap_load_weights(ascend_model.AscendQwen4ExpForConditionalGeneration)
    _wrap_load_weights(ascend_model.AscendQwen4ExpForCausalLM)
    try:
        from vllm_ascend.models.qwen4_exp import mtp as ascend_mtp
        _wrap_load_weights(ascend_mtp.AscendQwen4ExpMTP)
    except Exception:
        pass




def _patch_qsa_fp16_310p() -> None:
    """Allow FP16 main/indexer KV caches for Qwen4Exp QSA on Ascend 310P."""
    from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
    from vllm.models.qwen4_exp.amd import qsa_indexer as upstream_indexer
    from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType

    if "float16" not in upstream_qsa._QSA_CACHE_DTYPES:
        upstream_qsa._QSA_CACHE_DTYPES = (*upstream_qsa._QSA_CACHE_DTYPES, "float16")
    for backend_cls in (upstream_qsa.Qwen4ExpQSABackend, ascend_qsa.AscendQSABackend):
        if torch.float16 not in backend_cls.supported_dtypes:
            backend_cls.supported_dtypes = [*backend_cls.supported_dtypes, torch.float16]
        if "float16" not in backend_cls.supported_kv_cache_dtypes:
            backend_cls.supported_kv_cache_dtypes = [*backend_cls.supported_kv_cache_dtypes, "float16"]

    orig_qsa_init = ascend_qsa.AscendQwen4ExpQSAAttention.__init__

    def _qsa_init_310p(self, *args, **kwargs):
        if get_ascend_device_type() != AscendDeviceType._310P:
            return orig_qsa_init(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None and args:
            vllm_config = args[0]
        mc = vllm_config.model_config
        orig_dtype = mc.dtype
        if orig_dtype == torch.float16:
            # Temporarily satisfy upstream BF16-only assertion during __init__,
            # while keeping actual parameter/KV-cache dtypes as FP16.
            mc.dtype = torch.bfloat16
            try:
                orig_qsa_init(self, *args, **kwargs)
            finally:
                mc.dtype = orig_dtype
            self.kv_cache_torch_dtype = torch.float16
            for param in self.parameters():
                if param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float16)
            for name, buf in list(self.named_buffers()):
                if buf is not None and buf.dtype == torch.bfloat16:
                    buf.data = buf.data.to(torch.float16)
            if hasattr(self, "indexer") and self.indexer is not None:
                self.indexer.indexer_dtype = torch.float16
                if hasattr(self.indexer, "raw_key_cache"):
                    self.indexer.raw_key_cache.dtype = torch.float16
                if hasattr(self.indexer, "compressed_key_cache"):
                    self.indexer.compressed_key_cache.dtype = torch.float16
            return
        return orig_qsa_init(self, *args, **kwargs)

    ascend_qsa.AscendQwen4ExpQSAAttention.__init__ = _qsa_init_310p

    # 310P pure-PyTorch QSA runtime (prepare_qsa_lengths, _store_qsa_cache_rows, Indexer, _dispatch_qsa)
    from vllm_ascend.ops.triton.qwen4_exp import prepare_qsa_visible_lengths_triton as qsa_len_mod

    def _prepare_qsa_lengths_310p(
        lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        compressed_lengths: torch.Tensor,
        residual_lengths: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        requests: int,
        rows: int,
        compress_ratio: int = 4,
    ) -> None:
        if requests > 0:
            vals = lengths[:requests].to(torch.int32)
            compressed_lengths[:requests].copy_(vals // compress_ratio)
            residual_lengths[:requests].copy_(vals % compress_ratio)
        cu_seqlens_q[: requests + 1].copy_(query_start_loc[: requests + 1].to(torch.int32).clamp(max=rows))

    qsa_len_mod.prepare_qsa_lengths = _prepare_qsa_lengths_310p

    def _store_qsa_cache_rows_310p(
        cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        rows: torch.Tensor,
        source_row_map: torch.Tensor | None = None,
        *,
        is_hnd: bool = False,
    ) -> None:
        if source_row_map is not None:
            rows = rows.index_select(0, source_row_map.to(torch.long))
        flat_slots = slot_mapping.reshape(-1).to(torch.long)
        n = flat_slots.shape[0]
        if n == 0:
            return
        v_rows = rows[:n].to(cache.dtype)
        # Fast zero-sync O(n) in-place scatter via torch_npu.npu_scatter_nd_update_ on contiguous backing view.
        # Avoids full-pool contiguous copy from strided index_put_/index_copy_ and skips negative (<0) indices natively.
        if not is_hnd and cache.ndim >= 2 and cache.shape[0] > 0 and cache.shape[1] > 0:
            n_blk, bs = cache.shape[0], cache.shape[1]
            s0, s1 = cache.stride(0), cache.stride(1)
            row_elems = math.prod(cache.shape[2:]) if cache.ndim > 2 else 1
            if s1 == row_elems and s0 % s1 == 0 and cache[0, 0].is_contiguous():
                rpb = s0 // s1
                total_rows = (n_blk - 1) * rpb + bs
                backing_2d = torch.as_strided(
                    cache, (total_rows, row_elems), (row_elems, 1), storage_offset=cache.storage_offset()
                )
                flat_idx = torch.where(
                    flat_slots >= 0,
                    (flat_slots // bs) * rpb + (flat_slots % bs),
                    -1,
                ).to(torch.int32).unsqueeze(1)
                torch_npu.npu_scatter_nd_update_(backing_2d, flat_idx, v_rows.reshape(n, row_elems).contiguous())
                return
        valid = flat_slots >= 0
        safe_slots = flat_slots.clamp(min=0)
        if is_hnd and cache.ndim == 4:
            bs = cache.shape[2]
            blk = safe_slots // bs
            off = safe_slots % bs
            old = cache[blk, :, off, :]
            mask = valid.view(n, 1, 1)
            cache[blk, :, off, :] = torch.where(mask, v_rows.reshape(old.shape), old)
        else:
            bs = cache.shape[1]
            blk = safe_slots // bs
            off = safe_slots % bs
            old = cache[blk, off]
            mask = valid.view(n, *([1] * (old.ndim - 1)))
            cache[blk, off] = torch.where(mask, v_rows.reshape(old.shape), old)

    ascend_qsa._store_qsa_cache_rows = _store_qsa_cache_rows_310p

    def _indexer_forward_310p(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        # On 310P, main QSA attention uses exact causal paged SDPA up to max_model_len;
        # still write main K/V cache if passed via fused ABI, and return sentinel topk indices.
        if out is None:
            out = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
        else:
            out.fill_(-1)
        return out, None

    ascend_qsa.AscendQSAIndexer.forward = _indexer_forward_310p

    def _dispatch_qsa_310p(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache,
        attn_metadata,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
        current_kv=None,
    ) -> torch.Tensor:
        import torch.nn.functional as F
        num_tokens = attn_metadata.num_actual_tokens
        if output.shape[0] > num_tokens:
            output[num_tokens:].zero_()
        if num_tokens == 0:
            output.zero_()
            return output

        key_cache, value_cache = kv_cache[:2]
        # key_cache shape: [num_blocks, block_size, num_kv_heads, head_dim]
        block_size = key_cache.shape[1]
        num_kv_heads = key_cache.shape[2]
        head_dim = key_cache.shape[3]
        num_heads = self.num_heads
        gqa_group = num_heads // num_kv_heads
        scale = self.scale

        # Pure-device fixed-shape masked paged GQA for graph capture & uniform q_len >= 1 decode/spec verify (ZERO D2H syncs!)
        is_capturing = torch.npu.is_current_stream_capturing()
        req_plan = getattr(attn_metadata, "qsa_request_plan", None)
        max_q_len = getattr(attn_metadata, "max_query_len", 1)
        B_seq = seq_lens.shape[0]
        uniform_q_len = num_tokens // B_seq if (B_seq > 0 and num_tokens % B_seq == 0) else 0
        if is_capturing or (
            req_plan is None
            and uniform_q_len >= 1
            and (uniform_q_len == 1 or max_q_len == uniform_q_len)
            and max_q_len <= uniform_q_len
        ):
            B = B_seq
            q_len = uniform_q_len if uniform_q_len >= 1 else 1
            bt = attn_metadata.block_table[:B]
            MB = bt.shape[1]
            MKV = MB * block_size
            num_kv_blocks = key_cache.shape[0]
            flat_blks = bt.clamp(0, num_kv_blocks - 1).to(torch.long).reshape(-1)
            k_seq = _strided_gather_rows_310p(key_cache, flat_blks).reshape(B, MKV, num_kv_heads, head_dim)
            v_seq = _strided_gather_rows_310p(value_cache, flat_blks).reshape(B, MKV, num_kv_heads, head_dim)
            sl = seq_lens[:B]
            lpos = logical_positions[: B * q_len].reshape(B, q_len)
            valid_tok = (sl.unsqueeze(1) > 0) & (lpos >= 0)
            safe_sl = sl.clamp(min=1).view(B, 1, 1)
            safe_qpos = lpos.clamp(min=0).view(B, q_len, 1)
            k_pos = torch.arange(MKV, dtype=sl.dtype, device=sl.device).view(1, 1, MKV)
            if num_kv_heads == 1:
                q_r = (
                    query[: B * q_len]
                    .reshape(B, q_len, gqa_group, head_dim)
                    .transpose(1, 2)
                    .reshape(B, gqa_group * q_len, head_dim)
                )
                k_r = k_seq.reshape(B, MKV, head_dim)
                v_r = v_seq.reshape(B, MKV, head_dim)
                mask = ((k_pos >= safe_sl) | (k_pos > safe_qpos)).unsqueeze(1).expand(
                    B, gqa_group, q_len, MKV
                ).reshape(B, gqa_group * q_len, MKV)
                scores = (torch.bmm(q_r, k_r.transpose(1, 2)).float() * scale).masked_fill(mask, float("-inf"))
                attn_w = F.softmax(scores, dim=-1).to(query.dtype)
                ctx_out = (
                    torch.bmm(attn_w, v_r)
                    .reshape(B, gqa_group, q_len, head_dim)
                    .transpose(1, 2)
                    .reshape(B, q_len, num_heads, head_dim)
                )
            elif MKV >= 512:
                # Per-KV-head BMM avoids slow (B, MKV, Hkv, D) -> transpose(1, 2) vector copy on 310P.
                q_r = (
                    query[: B * q_len]
                    .reshape(B, q_len, num_kv_heads, gqa_group, head_dim)
                    .permute(0, 2, 3, 1, 4)
                    .reshape(B, num_kv_heads, gqa_group * q_len, head_dim)
                )
                mask_h = ((k_pos >= safe_sl) | (k_pos > safe_qpos)).unsqueeze(1).expand(
                    B, gqa_group, q_len, MKV
                ).reshape(B, gqa_group * q_len, MKV)
                ctx_heads = []
                for h in range(num_kv_heads):
                    sc_h = (torch.bmm(q_r[:, h], k_seq[:, :, h, :].transpose(1, 2)).float() * scale).masked_fill(
                        mask_h, float("-inf")
                    )
                    aw_h = F.softmax(sc_h, dim=-1).to(query.dtype)
                    ctx_heads.append(torch.bmm(aw_h, v_seq[:, :, h, :]).reshape(B, gqa_group, q_len, head_dim))
                ctx_out = (
                    torch.stack(ctx_heads, dim=1)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(B, q_len, num_heads, head_dim)
                )
            else:
                q_r = (
                    query[: B * q_len]
                    .reshape(B, q_len, num_kv_heads, gqa_group, head_dim)
                    .permute(0, 2, 3, 1, 4)
                    .reshape(B * num_kv_heads, gqa_group * q_len, head_dim)
                )
                k_r = k_seq.transpose(1, 2).reshape(B * num_kv_heads, MKV, head_dim)
                v_r = v_seq.transpose(1, 2).reshape(B * num_kv_heads, MKV, head_dim)
                mask = ((k_pos >= safe_sl) | (k_pos > safe_qpos)).unsqueeze(2).expand(
                    B, num_kv_heads, gqa_group, q_len, MKV
                ).reshape(B * num_kv_heads, gqa_group * q_len, MKV)
                scores = (torch.bmm(q_r, k_r.transpose(1, 2)).float() * scale).masked_fill(mask, float("-inf"))
                attn_w = F.softmax(scores, dim=-1).to(query.dtype)
                ctx_out = (
                    torch.bmm(attn_w, v_r)
                    .reshape(B, num_kv_heads, gqa_group, q_len, head_dim)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(B, q_len, num_heads, head_dim)
                )
            ctx_out = torch.where(valid_tok.view(B, q_len, 1, 1), ctx_out, torch.zeros_like(ctx_out)).reshape(
                B * q_len, num_heads, head_dim
            )
            output[: B * q_len].copy_(ctx_out.to(output.dtype))
            return output

        # Cache host metadata on attn_metadata so all 10 QSA layers share one D2H copy per step.
        cache_key = (num_tokens, seq_lens.shape[0])
        cached = getattr(attn_metadata, "_qsa_310p_host_cache", None)
        if cached is not None and cached[0] == cache_key:
            req_tokens, lpos, s_lens, bt = cached[1]
        else:
            t2r = token_to_req[:num_tokens].to("cpu").tolist()
            lpos = logical_positions[:num_tokens].to("cpu").tolist()
            s_lens = seq_lens.to("cpu").tolist()
            bt = attn_metadata.block_table.to("cpu")
            req_tokens = {}
            for t, r in enumerate(t2r):
                if r >= 0:
                    req_tokens.setdefault(int(r), []).append(t)
            try:
                attn_metadata._qsa_310p_host_cache = (cache_key, (req_tokens, lpos, s_lens, bt))
            except Exception:
                pass

        q_all = query[:num_tokens].reshape(num_tokens, num_kv_heads, gqa_group, head_dim)
        out_all = output[:num_tokens].view(num_tokens, num_heads, head_dim)

        for r, tok_list in req_tokens.items():
            kv_len = int(s_lens[r])
            q_len = len(tok_list)
            contiguous_span = (tok_list[-1] - tok_list[0] + 1 == q_len)
            if kv_len <= 0:
                if contiguous_span:
                    out_all[tok_list[0] : tok_list[-1] + 1].zero_()
                else:
                    t_idx = torch.tensor(tok_list, dtype=torch.long, device=query.device)
                    out_all.index_fill_(0, t_idx, 0.0)
                continue
            n_blks = (kv_len + block_size - 1) // block_size
            if n_blks == 1:
                blk_id = int(bt[r, 0].item())
                k_seq = key_cache[blk_id, :kv_len]
                v_seq = value_cache[blk_id, :kv_len]
            else:
                blk_ids = bt[r, :n_blks].to(device=key_cache.device, dtype=torch.long)
                k_seq = key_cache.index_select(0, blk_ids).reshape(n_blks * block_size, num_kv_heads, head_dim)[:kv_len]
                v_seq = value_cache.index_select(0, blk_ids).reshape(n_blks * block_size, num_kv_heads, head_dim)[:kv_len]

            # Zero-copy GQA: fold (gqa_group, q_len) into batch dim of [num_kv_heads, G*q_len, D]
            if contiguous_span:
                q_slice = q_all[tok_list[0] : tok_list[-1] + 1]
            else:
                t_idx = torch.tensor(tok_list, dtype=torch.long, device=query.device)
                q_slice = q_all.index_select(0, t_idx)
            q_r = q_slice.permute(1, 2, 0, 3).reshape(num_kv_heads, gqa_group * q_len, head_dim).float()
            k_r = k_seq.transpose(0, 1).float()  # [num_kv_heads, kv_len, head_dim]
            v_r = v_seq.transpose(0, 1).float()

            scores = torch.bmm(q_r, k_r.transpose(1, 2)) * scale  # [num_kv_heads, G*q_len, kv_len]
            # Fast decode path: single query token at the tail sees all kv_len keys (no causal mask needed).
            if not (q_len == 1 and lpos[tok_list[0]] >= kv_len - 1):
                q_pos = torch.tensor([lpos[t] for t in tok_list], dtype=torch.long, device=scores.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, dtype=torch.long, device=scores.device).unsqueeze(0)
                mask = (k_pos > q_pos).view(1, 1, q_len, kv_len)
                scores = scores.view(num_kv_heads, gqa_group, q_len, kv_len).masked_fill(mask, float("-inf"))
                scores = scores.view(num_kv_heads, gqa_group * q_len, kv_len)
            attn_w = F.softmax(scores, dim=-1)
            ctx = torch.bmm(attn_w, v_r)  # [num_kv_heads, G*q_len, head_dim]
            ctx_out = ctx.view(num_kv_heads, gqa_group, q_len, head_dim).permute(2, 0, 1, 3).reshape(q_len, num_heads, head_dim).to(output.dtype)
            if contiguous_span:
                out_all[tok_list[0] : tok_list[-1] + 1].copy_(ctx_out)
            else:
                out_all.index_copy_(0, t_idx, ctx_out)

        return output

    ascend_qsa.AscendQSAImpl._dispatch_qsa = _dispatch_qsa_310p

    # E7-A v2: Replace heavy A2/A3 QSAIndexerMetadataBuilder.build() & prepare_step_metadata on 310P
    # (~14 ms/step saved by eliminating unused k_work searchsorted, circular_slot_mapping, and NPU syncs).
    from vllm.models.qwen4_exp.common import qsa_indexer as common_qsa_idx
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills as _split_decodes_prefills

    def _qsa_idx_build_310p(self, common_prefix_len: int, common_attn_metadata, fast_build: bool = False):
        del common_prefix_len, fast_build
        num_tokens = int(common_attn_metadata.num_actual_tokens)
        if not self.is_circular_buffer:
            return common_qsa_idx.QSAIndexerMetadata(
                block_table=common_attn_metadata.block_table_tensor,
                slot_mapping=common_attn_metadata.slot_mapping[:num_tokens],
                seq_lens=common_attn_metadata.seq_lens,
                query_start_loc=common_attn_metadata.query_start_loc,
                token_to_req=self.token_to_req_buffer[:num_tokens],
                logical_positions=self.logical_positions_buffer[:num_tokens],
                visible_blocks=self.visible_blocks_buffer[:num_tokens],
                k_work_metadata=self.k_work_metadata_buffer[:0],
                num_actual_tokens=num_tokens,
                num_decodes=0,
                num_decode_tokens=0,
                num_prefills=common_attn_metadata.num_reqs,
                num_prefill_tokens=num_tokens,
                max_query_len=common_attn_metadata.max_query_len,
                decode_query_len=0,
                max_seq_len=common_attn_metadata.max_seq_len,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
            )

        import numpy as _np
        decode_threshold = self.reorder_batch_threshold
        assert decode_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = _split_decodes_prefills(
            common_attn_metadata,
            decode_threshold=decode_threshold,
            require_uniform=True,
        )
        decode_query_len = 0
        qsl_cpu = common_attn_metadata.query_start_loc_cpu
        if num_decodes > 0:
            query_lens_cpu = torch.diff(qsl_cpu[: num_decodes + 1])
            nz = query_lens_cpu[query_lens_cpu > 0]
            if nz.numel() > 0:
                decode_query_len = int(nz[0].item())

        t2r = self.token_to_req_buffer[:num_tokens]
        lpos = self.logical_positions_buffer[:num_tokens]
        if num_tokens > 0:
            qsl_np = qsl_cpu.numpy()
            num_mapped = min(int(qsl_np[-1]), num_tokens)
            t2r_pin = getattr(self, "_t2r_pin_310p", None)
            if t2r_pin is None or t2r_pin.shape[0] < num_tokens:
                cap = max(int(self.token_to_req_buffer.shape[0]), num_tokens)
                t2r_pin = torch.empty((cap,), dtype=torch.int32, device="cpu", pin_memory=True)
                off_pin = torch.empty((cap,), dtype=torch.int64, device="cpu", pin_memory=True)
                off_dev = torch.empty((cap,), dtype=torch.int64, device=self.logical_positions_buffer.device)
                self._t2r_pin_310p = t2r_pin
                self._off_pin_310p = off_pin
                self._off_dev_310p = off_dev
            else:
                off_pin = self._off_pin_310p
                off_dev = self._off_dev_310p

            t2r_np = t2r_pin.numpy()[:num_tokens]
            if num_mapped > 0:
                q_lens = _np.diff(qsl_np)
                req_ids = _np.arange(len(q_lens), dtype=_np.int32)
                t2r_mapped = _np.repeat(req_ids, q_lens)[:num_mapped]
                t2r_np[:num_mapped] = t2r_mapped
                within_q = _np.arange(num_mapped, dtype=_np.int64) - _np.repeat(qsl_np[:-1], q_lens)[:num_mapped]
                q_lens_tok = _np.repeat(q_lens.astype(_np.int64), q_lens)[:num_mapped]
                off_pin.numpy()[:num_mapped] = within_q - q_lens_tok
            if num_mapped < num_tokens:
                t2r_np[num_mapped:] = -1

            t2r.copy_(t2r_pin[:num_tokens], non_blocking=True)
            if num_mapped > 0:
                off_d = off_dev[:num_mapped]
                off_d.copy_(off_pin[:num_mapped], non_blocking=True)
                # Fast pure-device logical_positions = seq_lens[t2r] + (within_q - q_lens), zero sync!
                lpos_m = common_attn_metadata.seq_lens.index_select(0, t2r[:num_mapped].to(torch.long)) + off_d
                lpos[:num_mapped].copy_(lpos_m)
            if num_mapped < num_tokens:
                lpos[num_mapped:].fill_(-1)

        return common_qsa_idx.QSAIndexerMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[:num_tokens],
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc=common_attn_metadata.query_start_loc,
            token_to_req=t2r,
            logical_positions=lpos,
            visible_blocks=self.visible_blocks_buffer[:num_tokens],
            k_work_metadata=self.k_work_metadata_buffer[:0],
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            decode_query_len=decode_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            storage_block_size=self.storage_block_size,
            compress_ratio=self.compress_ratio,
        )

    common_qsa_idx.QSAIndexerMetadataBuilder.build = _qsa_idx_build_310p
    ascend_qsa.AscendQSAMetadataBuilder.prepare_step_metadata = lambda self, *a, **kw: None





def _patch_hc_310p() -> None:
    """Disable aclnnTextGatedResidual & replace Triton HC ops with streamlined FP16/npu_rms_norm on 310P."""
    import torch.nn.functional as F
    from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc
    from vllm_ascend.models.qwen4_exp import hc_fused
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType

    import weakref as _weakref
    _one_plus_w_cache: dict[tuple[int, int, int, torch.dtype, torch.device], tuple[_weakref.ref, torch.Tensor]] = {}
    _unit_w_cache: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}

    def _get_one_plus_w(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        key = (id(weight), weight.data_ptr(), weight._version, dtype, weight.device)
        hit = _one_plus_w_cache.get(key)
        if hit is not None and hit[0]() is weight:
            return hit[1]
        if len(_one_plus_w_cache) > 2048:
            _one_plus_w_cache.clear()
        val = (1.0 + weight.float()).to(dtype).contiguous()
        _one_plus_w_cache[key] = (_weakref.ref(weight), val)
        return val

    def _get_unit_w(group_dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (group_dim, dtype, device)
        val = _unit_w_cache.get(key)
        if val is None:
            val = torch.ones((group_dim,), dtype=dtype, device=device)
            _unit_w_cache[key] = val
        return val

    def _grouped_gemma_rmsnorm_310p(x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int) -> torch.Tensor:
        n, dim = x.shape
        group_dim = dim // num_groups
        one_plus_w = _get_one_plus_w(weight, torch.float32)
        x_grp = x.float().reshape(n * num_groups, group_dim)
        if weight.numel() == group_dim:
            return torch_npu.npu_rms_norm(x_grp, one_plus_w.reshape(group_dim), eps)[0].reshape(n, dim).to(x.dtype)
        unit_w = _get_unit_w(group_dim, torch.float32, x.device)
        normed = torch_npu.npu_rms_norm(x_grp, unit_w, eps)[0].reshape(n, dim)
        return (normed * one_plus_w.reshape(1, dim)).to(x.dtype)

    def _hc_silu_310p(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        xf = x.float() / hc_count
        return (xf * torch.sigmoid(xf)).to(x.dtype)

    def _hc_gate_mix_310p(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
        n, dim = x.shape
        hc_dim = dim // hc_count
        return ((torch.sigmoid(gate.float().reshape(n, hc_count, hc_dim)) * x.float().reshape(n, hc_count, hc_dim)).sum(dim=1) / hc_count).to(x.dtype)

    def _hc_combine_310p(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        hc_count: int,
    ) -> torch.Tensor:
        n, dim = residual.shape
        hc_dim = dim // hc_count
        inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
        res = residual.float().reshape(n, hc_count, hc_dim) + block_output.float().unsqueeze(1) * inj.unsqueeze(-1)
        return res.reshape(n, dim).to(residual.dtype)

    def _hc_combine_norm_310p(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        num_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = _hc_combine_310p(residual, block_output, injection_logits, num_groups)
        yn = _grouped_gemma_rmsnorm_310p(out, weight, eps, num_groups)
        return out, yn

    if get_ascend_device_type() == AscendDeviceType._310P:
        from vllm_ascend.ops.triton.qwen4_exp import hc as ascend_triton_hc
        for mod in (upstream_hc, ascend_triton_hc):
            mod.grouped_gemma_rmsnorm = _grouped_gemma_rmsnorm_310p
            mod.hc_silu = _hc_silu_310p
            mod.hc_gate_mix = _hc_gate_mix_310p
            mod.hc_combine = _hc_combine_310p
            mod.hc_combine_norm = _hc_combine_norm_310p
        if hasattr(ascend_triton_hc, "combine_final"):
            ascend_triton_hc.combine_final = _hc_combine_310p

    orig_init = hc_fused.AscendTextGatedResidual.__init__
    orig_prep = hc_fused.AscendTextGatedResidual.prepare_textgr_weights

    def _init_310p(self, config, *args, **kwargs):
        if get_ascend_device_type() == AscendDeviceType._310P:
            if getattr(config, "params_dtype", None) == torch.bfloat16:
                config = type(config)(**{**config.__dict__, "params_dtype": torch.float16})
        orig_init(self, config, *args, **kwargs)
        if get_ascend_device_type() == AscendDeviceType._310P:
            self._textgr_enabled = False
            down = (
                getattr(self, "input_mix_weight_down_block_inject", None)
                if getattr(self, "use_combine", False)
                else getattr(self, "input_mix_weight_down", None)
            )
            if down is not None:
                down.skip_weight_nz_conversion = False
            up = getattr(self, "input_mix_weight_up", None)
            if up is not None:
                up.skip_weight_nz_conversion = False

    def _prep_310p(self):
        if get_ascend_device_type() == AscendDeviceType._310P:
            self._textgr_enabled = False
            return
        return orig_prep(self)

    hc_fused.AscendTextGatedResidual.__init__ = _init_310p
    hc_fused.AscendTextGatedResidual.prepare_textgr_weights = _prep_310p




def _patch_ple_ops_310p() -> None:
    """Replace Triton PLE ops (ngram_ids, gate, short_conv) with pure-PyTorch 310P implementations."""
    from vllm.models.qwen4_exp.common.ops import ple as common_ple_ops
    from vllm.models.qwen4_exp.amd import ple_layer as amd_ple_layer
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType
    import torch.nn.functional as F

    if get_ascend_device_type() != AscendDeviceType._310P:
        return

    def _ple_ngram_ids_310p(
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        layer_multipliers: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        eos_token_id: int,
        heads_per_ngram: int,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dev = input_ids.device
        ids = input_ids.reshape(-1).to("cpu", dtype=torch.int64)
        qsl = query_start_loc.to("cpu", dtype=torch.int64)
        ctx = ngram_context.to("cpu", dtype=torch.int64)
        mults = layer_multipliers.to("cpu", dtype=torch.int64)
        sizes = ngram_heads_vocab_sizes.to("cpu", dtype=torch.int64)
        offsets = ngram_heads_offsets.to("cpu", dtype=torch.int64)

        num_tokens = ids.shape[0]
        ctx_len = ctx.shape[1]
        num_heads = ctx_len * heads_per_ngram
        if output is None:
            output = torch.empty((num_tokens, num_heads), dtype=torch.int64, device=orig_dev)
        if num_tokens == 0:
            return output

        num_reqs = qsl.numel() - 1
        # Map each token offset to its request index
        tok_idx = torch.arange(num_tokens, dtype=torch.int64)
        req = torch.bucketize(tok_idx, qsl[1:], right=True).clamp(max=max(num_reqs - 1, 0))
        chunk_pos = tok_idx - qsl[req]

        mixed = (ids * mults[0]).unsqueeze(1).expand(num_tokens, num_heads).clone()
        ngram_order = (torch.arange(num_heads, dtype=torch.int64) // heads_per_ngram) + 2
        crossed = torch.zeros(num_tokens, dtype=torch.bool)

        for shift in range(1, ctx_len + 1):
            in_step = chunk_pos >= shift
            ctx_col = (ctx_len - shift + chunk_pos).clamp(0, ctx_len - 1)
            step_tok = ids[(tok_idx - shift).clamp(min=0)]
            ctx_tok = ctx[req, ctx_col]
            cand = torch.where(in_step, step_tok, ctx_tok)
            cand = torch.where(crossed, torch.full_like(cand, eos_token_id), cand)
            crossed = crossed | (cand == eos_token_id)
            term = (cand * mults[shift]).unsqueeze(1)
            mask = (ngram_order > shift).unsqueeze(0)
            mixed = torch.bitwise_xor(mixed, torch.where(mask, term, torch.zeros_like(term)))

        rem = torch.remainder(mixed, sizes.unsqueeze(0))
        out_cpu = rem + offsets.unsqueeze(0)
        output.copy_(out_cpu.to(orig_dev))
        return output

    def _ple_gate_310p(
        key: torch.Tensor,
        value: torch.Tensor,
        hidden: torch.Tensor,
        norm_key_w: torch.Tensor,
        norm_query_w: torch.Tensor,
        norm_conv_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = hidden.shape[0]
        h = value.shape[-1]
        hc = hidden.shape[-1] // h
        dtype = key.dtype

        k = key.float().reshape(t, hc, h)
        q = hidden.float().reshape(t, hc, h)
        nk = norm_key_w.float().reshape(1, hc, h)
        nq = norm_query_w.float().reshape(1, hc, h)
        ncw = norm_conv_w.float().reshape(1, hc, h)

        k_n = (k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + nk)).to(dtype).float()
        q_n = (q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + nq)).to(dtype).float()
        dot = (k_n * q_n).sum(dim=-1, keepdim=True) / (h ** 0.5)
        sign = torch.sign(dot)
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        g = torch.sigmoid(sign * mag).to(dtype).float()

        v = value.float().unsqueeze(1)  # [t, 1, h]
        gated = (g * v).to(dtype)
        gf = gated.float()
        normed = (gf * torch.rsqrt(gf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + ncw)).to(dtype)
        return gated.reshape(t, hc * h), normed.reshape(t, hc * h)

    def _ple_short_conv_310p(
        inputs: torch.Tensor,
        residual: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        state_indices: torch.Tensor,
        outer_residual: torch.Tensor | None,
        *,
        mode: str,
        dilation: int,
        query_start_loc: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        has_initial_states: torch.Tensor | None = None,
        spec_query_len: int = 1,
        token_indices: torch.Tensor | None = None,
    ) -> None:
        T_in, C = inputs.shape
        K = conv_weights.shape[1]
        state_len = (K - 1) * dilation
        dev = inputs.device
        dtype = residual.dtype
        w = conv_weights.float().unsqueeze(1)  # [C, 1, K]
        # Auto-detect conv_state layout: [slots, state_len, C] vs [slots, C, state_len]
        state_kc = conv_state.shape[1] != C and conv_state.shape[2] == C

        def _read_st(slot: int, has_init: bool) -> torch.Tensor:
            if slot == NULL_BLOCK_ID or slot < 0 or not has_init:
                return torch.zeros((C, state_len), dtype=inputs.dtype, device=dev)
            if state_kc:
                return conv_state[slot, :state_len, :].transpose(0, 1)
            return conv_state[slot, :, :state_len]

        def _write_st(slot: int, st_ck: torch.Tensor) -> None:
            if slot == NULL_BLOCK_ID or slot < 0:
                return
            if state_kc:
                conv_state[slot, :state_len, :].copy_(st_ck.transpose(0, 1).to(conv_state.dtype))
            else:
                conv_state[slot, :, :state_len].copy_(st_ck.to(conv_state.dtype))

        if mode == "decode":
            s_idx = state_indices.reshape(-1)
            num_reqs = s_idx.shape[0]
            valid = (s_idx != NULL_BLOCK_ID) & (s_idx >= 0)
            safe_idx = torch.where(valid, s_idx, torch.zeros_like(s_idx)).to(torch.long)
            if state_kc:
                st = conv_state.index_select(0, safe_idx)[:, :state_len, :].transpose(1, 2)
            else:
                st = conv_state.index_select(0, safe_idx)[:, :, :state_len]
            keep_init = valid
            if has_initial_states is not None:
                keep_init = keep_init & has_initial_states.reshape(-1)[:num_reqs].to(torch.bool)
            st = torch.where(keep_init.view(num_reqs, 1, 1), st, torch.zeros_like(st))
            if token_indices is not None:
                t_idx = token_indices.reshape(-1).to(torch.long)
                x_cur = inputs.index_select(0, t_idx).unsqueeze(-1)
            else:
                t_idx = None
                x_cur = inputs[:num_reqs].unsqueeze(-1)
            seq = torch.cat([st, x_cur], dim=-1)  # [R, C, state_len + 1]
            c_val = F.conv1d(seq.float(), w, dilation=dilation, groups=C).squeeze(-1)  # [R, C]
            conv_out = F.silu(c_val.to(dtype).float()).to(dtype)
            conv_out = torch.where(valid.unsqueeze(-1), conv_out, torch.zeros_like(conv_out))
            new_st = seq[:, :, -state_len:]
            scatter_idx = torch.where(valid, s_idx, torch.full_like(s_idx, -1))
            if conv_state.shape[1 if state_kc else 2] == state_len:
                if conv_state.stride(-1) == 1:
                    new_st_dst = new_st.transpose(1, 2) if state_kc else new_st
                    _strided_scatter_rows_310p(conv_state, scatter_idx, new_st_dst)
                else:
                    conv_state_cs = conv_state.transpose(-1, -2)
                    new_st_dst = new_st if conv_state_cs.shape[1] == C else new_st.transpose(1, 2)
                    _strided_scatter_rows_310p(conv_state_cs, scatter_idx, new_st_dst)
            else:
                existing = conv_state.index_select(0, safe_idx)
                if state_kc:
                    existing[:, :state_len, :] = new_st.transpose(1, 2).to(conv_state.dtype)
                else:
                    existing[:, :, :state_len] = new_st.to(conv_state.dtype)
                if conv_state.stride(-1) == 1:
                    _strided_scatter_rows_310p(conv_state, scatter_idx, existing)
                else:
                    _strided_scatter_rows_310p(conv_state.transpose(-1, -2), scatter_idx, existing.transpose(-1, -2))
            if t_idx is not None:
                if outer_residual is not None:
                    res_s = residual.index_select(0, t_idx)
                    out_s = outer_residual.index_select(0, t_idx)
                    ple_out = ((res_s + conv_out).to(dtype).float() + out_s.float()).to(dtype)
                    residual.index_copy_(0, t_idx, ple_out)
                else:
                    residual.index_copy_(0, t_idx, conv_out)
            else:
                if outer_residual is not None:
                    ple_out = ((residual[:num_reqs] + conv_out).to(dtype).float() + outer_residual[:num_reqs].float()).to(dtype)
                    residual[:num_reqs].copy_(ple_out)
                else:
                    residual[:num_reqs].copy_(conv_out)
        elif mode == "spec" and token_indices is None and num_accepted_tokens is not None and (
            torch.npu.is_current_stream_capturing() or inputs.shape[0] >= state_indices.shape[0] * max(spec_query_len, 1)
        ):
            # Pure-device capture-safe speculative verify short conv with slot_off rollback
            s_idx = state_indices.reshape(-1)
            R = s_idx.shape[0]
            q_len = max(int(spec_query_len), 1)
            n_tok = R * q_len
            valid = (s_idx != NULL_BLOCK_ID) & (s_idx >= 0)
            safe_idx = torch.where(valid, s_idx, torch.zeros_like(s_idx)).to(torch.long)
            st_rows = conv_state.index_select(0, safe_idx)
            if not state_kc:
                st_rows = st_rows.transpose(1, 2)  # [R, W_tot, C]
            slot_off = (num_accepted_tokens.reshape(-1)[:R].to(torch.long) - 1).clamp(0, max(q_len - 1, 0))
            ar_sl = torch.arange(state_len, dtype=torch.long, device=dev).view(1, state_len, 1)
            w_idx = (slot_off.view(R, 1, 1) + ar_sl).clamp(0, max(st_rows.shape[1] - 1, 0)).expand(-1, -1, C)
            st_old = torch.gather(st_rows, 1, w_idx).transpose(1, 2)  # [R, C, state_len]
            st_old = torch.where(valid.view(R, 1, 1), st_old, torch.zeros_like(st_old))
            x_cur = inputs[:n_tok].reshape(R, q_len, C).transpose(1, 2)  # [R, C, q_len]
            seq = torch.cat([st_old, x_cur], dim=-1)  # [R, C, state_len + q_len]
            c_val = F.conv1d(seq.float(), w, dilation=dilation, groups=C)  # [R, C, q_len]
            conv_out = F.silu(c_val.transpose(1, 2).reshape(n_tok, C).to(dtype).float()).to(dtype)
            tok_valid = valid.view(R, 1).expand(R, q_len).reshape(n_tok, 1)
            conv_out = torch.where(tok_valid, conv_out, torch.zeros_like(conv_out))
            state_width = state_len + q_len - 1
            new_st = seq[:, :, 1 : 1 + state_width]  # [R, C, state_width]
            scatter_idx = torch.where(valid, s_idx, torch.full_like(s_idx, -1))
            w_dim = conv_state.shape[1 if state_kc else 2]
            if w_dim == state_width:
                if conv_state.stride(-1) == 1:
                    new_st_dst = new_st.transpose(1, 2) if state_kc else new_st
                    _strided_scatter_rows_310p(conv_state, scatter_idx, new_st_dst)
                else:
                    conv_state_cs = conv_state.transpose(-1, -2)
                    new_st_dst = new_st if conv_state_cs.shape[1] == C else new_st.transpose(1, 2)
                    _strided_scatter_rows_310p(conv_state_cs, scatter_idx, new_st_dst)
            else:
                existing = st_rows.clone()
                existing[:, :state_width, :] = new_st.transpose(1, 2).to(existing.dtype)
                if not state_kc:
                    existing = existing.transpose(1, 2)
                if conv_state.stride(-1) == 1:
                    _strided_scatter_rows_310p(conv_state, scatter_idx, existing)
                else:
                    _strided_scatter_rows_310p(conv_state.transpose(-1, -2), scatter_idx, existing.transpose(-1, -2))
            if outer_residual is not None:
                ple_out = ((residual[:n_tok] + conv_out).to(dtype).float() + outer_residual[:n_tok].float()).to(dtype)
                res_upd = torch.where(tok_valid, ple_out, residual[:n_tok])
                residual[:n_tok].copy_(res_upd)
            else:
                res_upd = torch.where(tok_valid, conv_out, residual[:n_tok])
                residual[:n_tok].copy_(res_upd)
        else:
            # prefill / mixed spec
            qsl = query_start_loc.to("cpu").tolist()
            s_idx = state_indices.to("cpu").tolist()
            num_reqs = len(s_idx)
            h_init = has_initial_states.to("cpu").tolist() if has_initial_states is not None else [False] * num_reqs
            n_acc = num_accepted_tokens.to("cpu").tolist() if (mode == "spec" and num_accepted_tokens is not None) else None
            t_map = token_indices.to("cpu").tolist() if token_indices is not None else None
            for r in range(num_reqs):
                q_start = int(qsl[r])
                q_end = int(qsl[r + 1])
                q_len = q_end - q_start
                if q_len <= 0:
                    continue
                slot = int(s_idx[r])
                if t_map is not None:
                    toks = torch.tensor(t_map[q_start:q_end], dtype=torch.long, device=dev)
                    x_req = inputs.index_select(0, toks)  # [q_len, C]
                else:
                    toks = None
                    x_req = inputs[q_start:q_end]
                if mode == "spec" and n_acc is not None:
                    if slot == NULL_BLOCK_ID or slot < 0:
                        st = torch.zeros((C, state_len), dtype=inputs.dtype, device=dev)
                    else:
                        slot_off = min(max(int(n_acc[r]) - 1, 0), max(spec_query_len - 1, 0))
                        if state_kc:
                            st = conv_state[slot, slot_off : slot_off + state_len, :].transpose(0, 1)
                        else:
                            st = conv_state[slot, :, slot_off : slot_off + state_len]
                else:
                    st = _read_st(slot, bool(h_init[r]))
                seq = torch.cat([st, x_req.transpose(0, 1)], dim=-1)  # [C, state_len + q_len]
                c_val = F.conv1d(seq.float().unsqueeze(0), w, dilation=dilation, groups=C)[0]  # [C, q_len]
                conv_out = F.silu(c_val.transpose(0, 1).to(dtype).float()).to(dtype)  # [q_len, C]
                if mode == "spec":
                    w_len = state_len + q_len - 1
                    st_out = seq[:, 1 : 1 + w_len]
                    if slot != NULL_BLOCK_ID and slot >= 0:
                        if state_kc:
                            conv_state[slot, :w_len, :].copy_(st_out.transpose(0, 1).to(conv_state.dtype))
                        else:
                            conv_state[slot, :, :w_len].copy_(st_out.to(conv_state.dtype))
                else:
                    _write_st(slot, seq[:, -state_len:])
                if toks is not None:
                    if outer_residual is not None:
                        res_s = residual.index_select(0, toks)
                        out_s = outer_residual.index_select(0, toks)
                        ple_out = ((res_s + conv_out).to(dtype).float() + out_s.float()).to(dtype)
                        residual.index_copy_(0, toks, ple_out)
                    else:
                        residual.index_copy_(0, toks, conv_out)
                else:
                    if outer_residual is not None:
                        ple_out = ((residual[q_start:q_end] + conv_out).to(dtype).float() + outer_residual[q_start:q_end].float()).to(dtype)
                        residual[q_start:q_end].copy_(ple_out)
                    else:
                        residual[q_start:q_end].copy_(conv_out)

    common_ple_ops.ple_ngram_ids = _ple_ngram_ids_310p
    common_ple_ops.ple_gate = _ple_gate_310p
    common_ple_ops.ple_short_conv = _ple_short_conv_310p
    amd_ple_layer.ple_ngram_ids = _ple_ngram_ids_310p
    amd_ple_layer.ple_gate = _ple_gate_310p
    amd_ple_layer.ple_short_conv = _ple_short_conv_310p
    # Override the already-registered custom op attribute on torch.ops.vllm
    setattr(torch.ops.vllm, "qwen4_exp_ple_gate", _ple_gate_310p)
    common_ple_ops.ple_conv = _ple_short_conv_310p
    amd_ple_layer.ple_conv = _ple_short_conv_310p
    try:
        from vllm_ascend.models.qwen4_exp import ple as ascend_ple
        ascend_ple._ple_conv_ascend = _ple_short_conv_310p
        ascend_ple.ple_conv = _ple_short_conv_310p
        if hasattr(ascend_ple, "ple_conv_prefill"):
            ascend_ple.ple_conv_prefill = _ple_short_conv_310p
        if hasattr(ascend_ple, "ple_conv_decode"):
            ascend_ple.ple_conv_decode = _ple_short_conv_310p
    except Exception:
        pass




def _patch_sampler_310p() -> None:
    """Replace Triton gumbel_sample with pure-PyTorch sampling on Ascend 310P."""
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType
    if get_ascend_device_type() != AscendDeviceType._310P:
        return
    from vllm.v1.worker.gpu.sample import gumbel as gumbel_mod
    from vllm.v1.worker.gpu.sample import sampler as sampler_mod

    def _gumbel_sample_310p(
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seed: torch.Tensor,
        pos: torch.Tensor,
        apply_temperature: bool,
        is_drafting: bool,
        logits_cache: torch.Tensor | None = None,
        logits_cache_col: torch.Tensor | None = None,
        use_fp64: bool = False,
        logits_cache_source: torch.Tensor | None = None,
        logits_cache_row_mapping: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = logits.float()
        if bias is not None:
            x = x + bias.float()
        temps = temperature.index_select(0, expanded_idx_mapping.to(torch.long)).float()
        greedy = temps <= 0.0
        if bool(greedy.all()):
            return x.argmax(dim=-1).to(torch.int64)
        safe_t = torch.where(greedy, torch.ones_like(temps), temps).unsqueeze(-1)
        if apply_temperature:
            x = x / safe_t
        u = torch.empty_like(x).uniform_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        noisy = torch.where(greedy.unsqueeze(-1), x, x + gumbel)
        return noisy.argmax(dim=-1).to(torch.int64)

    gumbel_mod.gumbel_sample = _gumbel_sample_310p
    if hasattr(sampler_mod, "gumbel_sample"):
        sampler_mod.gumbel_sample = _gumbel_sample_310p

    from vllm.v1.worker.gpu import input_batch as gpu_ib

    def _get_num_sampled_and_rejected_310p(
        num_sampled: torch.Tensor,
        seq_lens: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        prefill_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = idx_mapping.to(torch.long)
        is_chunked = seq_lens < prefill_len.index_select(0, idx)
        num_sampled_out = torch.where(is_chunked, torch.zeros_like(num_sampled), num_sampled)
        num_logits = cu_num_logits[1:] - cu_num_logits[:-1]
        num_rejected = torch.where(is_chunked, torch.zeros_like(num_sampled_out), num_logits - num_sampled_out)
        return num_sampled_out, num_rejected

    gpu_ib.get_num_sampled_and_rejected = _get_num_sampled_and_rejected_310p
    if hasattr(sampler_mod, "get_num_sampled_and_rejected"):
        sampler_mod.get_num_sampled_and_rejected = _get_num_sampled_and_rejected_310p

    # Lazily wire vllm-ascend's native Triton-free Ascend310PSampler into AscendQwen4ExpModelState
    # (lazy import avoids importing _310p.worker.v2.states before vllm_ascend patches UvaBuffer).
    from vllm_ascend.models.qwen4_exp import model_state as q4_ms

    def _custom_sampler_310p(self, sampler):
        from vllm_ascend._310p.worker.v2.model_state import _Ascend310PModelStateMixin
        return _Ascend310PModelStateMixin.custom_sampler(self, sampler)

    q4_ms.AscendQwen4ExpModelState.custom_sampler = _custom_sampler_310p

    # Fix NPUModelRunner310V2._adjust_kernel_block_sizes choking on QSA's MultipleOf(...)
    def _wrap_adjust_kbs():
        from vllm_ascend._310p.worker.v2.model_runner import NPUModelRunner310V2
        if getattr(NPUModelRunner310V2._adjust_kernel_block_sizes, "_q4_310p_wrapped", False):
            return

        def _adj_310p(self, kv_cache_config):
            from vllm.v1.kv_cache_interface import AttentionSpec
            from vllm_ascend._310p.worker.v2.model_runner import get_group_layer_layouts
            for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
                specs = get_group_layer_layouts(kv_cache_group).values()
                attention_specs = [spec for spec in specs if isinstance(spec, AttentionSpec)]
                if not attention_specs:
                    continue
                backend = self.attn_groups[group_id][0].backend
                raw_sizes = backend.get_supported_kernel_block_sizes()
                if any(not isinstance(s, int) for s in raw_sizes):
                    continue
                max_head_size = max(spec.head_size for spec in attention_specs)
                if max_head_size > 256:
                    raise NotImplementedError(f"310P paged attention requires head_size <= 256, got {max_head_size}.")
                supported_sizes = [
                    bs for bs in raw_sizes
                    if bs * max_head_size <= 16384 and all(spec.block_size % bs == 0 for spec in attention_specs)
                ]
                if supported_sizes:
                    self.kernel_block_sizes[group_id] = supported_sizes[0]

        _adj_310p._q4_310p_wrapped = True
        NPUModelRunner310V2._adjust_kernel_block_sizes = _adj_310p

        # For Qwen4 QSA (which uses ND QSA caches rather than 310P NZ PagedAttention),
        # keep NPUModelRunner310V2.initialize_kv_cache (which sets up Ascend310PBlockTables)
        # and only replace _allocate_kv_cache_tensors to call upstream.init_kv_cache for ND allocation.
        orig_alloc_kv = NPUModelRunner310V2._allocate_kv_cache_tensors
        def _alloc_kv_310p(self, kv_cache_config, shared_layers):
            from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
            if isinstance(getattr(self, "model_state", None), AscendQwen4ExpModelState):
                from vllm.v1.worker.gpu import model_runner as upstream_mr
                kv_caches_dict = upstream_mr.init_kv_cache(
                    self.compilation_config.static_forward_context,
                    kv_cache_config,
                    self.device,
                    self.kernel_block_sizes,
                    self.vllm_config,
                    block_tables=self.block_tables,
                    attn_groups=(),
                )
                self.model_state.initialize_kv_cache(kv_cache_config, self.block_tables)
                return kv_caches_dict
            return orig_alloc_kv(self, kv_cache_config, shared_layers)
        NPUModelRunner310V2._allocate_kv_cache_tensors = _alloc_kv_310p

        orig_init_zero = NPUModelRunner310V2._init_kv_zero_meta
        def _init_zero_310p(self):
            from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
            if isinstance(getattr(self, "model_state", None), AscendQwen4ExpModelState):
                from vllm_ascend._310p.worker.v2.kv_block_zeroer import AscendKVBlockZeroer310V2
                from vllm.utils.platform_utils import is_pin_memory_available
                self.kv_block_zeroer = AscendKVBlockZeroer310V2(self.device, is_pin_memory_available())
                self.kv_block_zeroer.enabled = False
                return
            return orig_init_zero(self)
        NPUModelRunner310V2._init_kv_zero_meta = _init_zero_310p

        import vllm_ascend._310p.worker.v2.model_runner as mr310_mod
        orig_init_kv = NPUModelRunner310V2.initialize_kv_cache
        orig_bt_cls = mr310_mod.Ascend310PBlockTables

        def _init_kv_mamba_bt_310p(self, kv_cache_config, kv_cache_allocation_context=None):
            from vllm.utils.math_utils import cdiv
            from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

            def _bt_wrapper(*args, **kwargs):
                max_blks = list(kwargs["max_num_blocks_per_group"]) if "max_num_blocks_per_group" in kwargs else list(args[3])
                for gi, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
                    sp = kv_cache_group.kv_cache_spec
                    if isinstance(sp, UniformTypeKVCacheSpecs):
                        first_sub = next(iter(sp.kv_cache_specs.values()), None)
                        if isinstance(first_sub, MambaSpec):
                            if self.cache_config.enable_prefix_caching:
                                m_blks = cdiv(self.max_model_len, first_sub.block_size)
                            else:
                                m_blks = 1
                            max_blks[gi] = max(max_blks[gi], m_blks + getattr(first_sub, "num_speculative_blocks", 0))
                if "max_num_blocks_per_group" in kwargs:
                    kwargs["max_num_blocks_per_group"] = max_blks
                else:
                    args = (*args[:3], max_blks, *args[4:])
                return orig_bt_cls(*args, **kwargs)

            mr310_mod.Ascend310PBlockTables = _bt_wrapper
            try:
                return orig_init_kv(self, kv_cache_config, kv_cache_allocation_context)
            finally:
                mr310_mod.Ascend310PBlockTables = orig_bt_cls

        NPUModelRunner310V2.initialize_kv_cache = _init_kv_mamba_bt_310p

    orig_cs = q4_ms.AscendQwen4ExpModelState.custom_sampler
    def _custom_sampler_and_kbs_310p(self, sampler):
        _wrap_adjust_kbs()
        return orig_cs(self, sampler)
    q4_ms.AscendQwen4ExpModelState.custom_sampler = _custom_sampler_and_kbs_310p

    from vllm.models.qwen4_exp.amd import ple_layer as amd_ple_layer_mod

    orig_ple_emb_fwd = amd_ple_layer_mod.Qwen4ExpNGramEmbedding.forward
    def _ple_emb_fwd_310p(self, input_ids, query_start_loc, ngram_context):
        if getattr(self, "_ple_staging_active", False) or torch.npu.is_current_stream_capturing():
            buf = getattr(self, "_ple_staging_buf", None)
            if buf is not None:
                n = input_ids.reshape(-1).shape[0]
                out = buf[:n]
                host_emb = getattr(self, "ngram_embedding", None)
                if host_emb is not None and getattr(host_emb, "reduce_results", False):
                    out = host_emb._reduce_etp_embeddings(out)
                return self._sp_shard_embeddings(out) if self.use_sequence_parallel else out
        return orig_ple_emb_fwd(self, input_ids, query_start_loc, ngram_context)
    amd_ple_layer_mod.Qwen4ExpNGramEmbedding.forward = _ple_emb_fwd_310p

    def _get_ple_embeddings_310p(model_state):
        cached = getattr(model_state, "_q4_310p_ple_embs", None)
        if cached is None:
            cached = [
                m for m in model_state.model.modules()
                if isinstance(m, amd_ple_layer_mod.Qwen4ExpNGramEmbedding)
            ]
            model_state._q4_310p_ple_embs = cached
        return cached

    def _ple_ngram_ids_cpu_fast(ids_cpu, qsl_cpu, ctx_cpu, mults_cpu, sizes_cpu, offsets_cpu, eos_token_id, heads_per_ngram):
        num_tokens = ids_cpu.shape[0]
        ctx_len = ctx_cpu.shape[1]
        num_heads = ctx_len * heads_per_ngram
        if num_tokens == 0:
            return torch.empty((0, num_heads), dtype=torch.int64)
        num_reqs = qsl_cpu.numel() - 1
        tok_idx = torch.arange(num_tokens, dtype=torch.int64)
        req = torch.bucketize(tok_idx, qsl_cpu[1:], right=True).clamp(max=max(num_reqs - 1, 0))
        chunk_pos = tok_idx - qsl_cpu[req]
        mixed = (ids_cpu * mults_cpu[0]).unsqueeze(1).expand(num_tokens, num_heads).clone()
        ngram_order = (torch.arange(num_heads, dtype=torch.int64) // heads_per_ngram) + 2
        crossed = torch.zeros(num_tokens, dtype=torch.bool)
        for shift in range(1, ctx_len + 1):
            in_step = chunk_pos >= shift
            ctx_col = (ctx_len - shift + chunk_pos).clamp(0, ctx_len - 1)
            step_tok = ids_cpu[(tok_idx - shift).clamp(min=0)]
            ctx_tok = ctx_cpu[req, ctx_col]
            cand = torch.where(in_step, step_tok, ctx_tok)
            cand = torch.where(crossed, torch.full_like(cand, eos_token_id), cand)
            crossed = crossed | (cand == eos_token_id)
            term = (cand * mults_cpu[shift]).unsqueeze(1)
            mask = (ngram_order > shift).unsqueeze(0)
            mixed = torch.bitwise_xor(mixed, torch.where(mask, term, torch.zeros_like(term)))
        return torch.remainder(mixed, sizes_cpu.unsqueeze(0)) + offsets_cpu.unsqueeze(0)

    def _prepare_ple_staging_310p(model_state, num_tokens, ids_cpu, qsl_cpu, ctx_cpu, *, dummy=False):
        import torch.nn.functional as F
        for emb in _get_ple_embeddings_310p(model_state):
            host_emb = emb.ngram_embedding
            buf = getattr(emb, "_ple_staging_buf", None)
            if buf is None or buf.shape[0] < model_state.max_num_tokens:
                buf = torch.zeros(
                    (model_state.max_num_tokens, emb.embedding_dim),
                    dtype=host_emb.params_dtype,
                    device=model_state.device,
                )
                emb._ple_staging_buf = buf
            if dummy or num_tokens <= 0:
                buf[: max(num_tokens, 0)].zero_()
                emb._ple_staging_active = True
                continue
            cpu_consts = getattr(emb, "_ple_cpu_consts", None)
            if cpu_consts is None:
                cpu_consts = (
                    emb.layer_multipliers.to("cpu", dtype=torch.int64),
                    emb.ngram_heads_vocab_sizes.to("cpu", dtype=torch.int64),
                    emb.ngram_heads_offsets.to("cpu", dtype=torch.int64),
                )
                emb._ple_cpu_consts = cpu_consts
            mults_cpu, sizes_cpu, offsets_cpu = cpu_consts
            ng_ids_cpu = _ple_ngram_ids_cpu_fast(
                ids_cpu, qsl_cpu, ctx_cpu, mults_cpu, sizes_cpu, offsets_cpu,
                emb.eos_token_id, emb.heads_per_ngram,
            )
            start = host_emb.shard_indices.org_vocab_start_index
            end = host_emb.shard_indices.org_vocab_end_index
            valid = (ng_ids_cpu >= start) & (ng_ids_cpu < end)
            local_ids = torch.where(valid, ng_ids_cpu - start, torch.zeros_like(ng_ids_cpu))
            gathered = F.embedding(local_ids, host_emb.weight)
            if not bool(valid.all()):
                gathered = gathered * valid.unsqueeze(-1).to(gathered.dtype)
            res_cpu = gathered.reshape(num_tokens, emb.embedding_dim).to(dtype=host_emb.params_dtype)
            buf[:num_tokens].copy_(res_cpu)
            emb._ple_staging_active = True

    # Fill 310P MRoPE cos/sin slices + hoisted CPU PLE staging in prepare_inputs & prepare_dummy_inputs
    orig_prep_inputs = q4_ms.AscendQwen4ExpModelState.prepare_inputs
    def _prep_inputs_310p(self, input_batch, req_states):
        uses_ple = getattr(self, "uses_ngram_embedding", False)
        ids_cpu = None
        qsl_cpu_pre = None
        num_tokens = int(getattr(input_batch, "num_tokens_after_padding", input_batch.input_ids.shape[0]))
        if uses_ple and num_tokens > 0 and getattr(input_batch, "input_ids_cpu", None) is not None:
            num_reqs = int(input_batch.num_reqs)
            is_pref_np = getattr(input_batch, "is_prefilling_np", None)
            pure_prefill = (
                bool(getattr(input_batch, "has_prefill", False))
                and getattr(input_batch, "num_draft_tokens", 0) == 0
                and is_pref_np is not None
                and num_reqs > 0
                and bool(is_pref_np[:num_reqs].all())
            )
            if pure_prefill:
                ids_cpu = input_batch.input_ids_cpu[:num_tokens].to(torch.int64)
            else:
                # Decode/verify tokens live in device input_batch.input_ids (input_ids_cpu is zeroed on 310P).
                ids_cpu = input_batch.input_ids[:num_tokens].to("cpu", dtype=torch.int64)
            # Without speculative decoding, 310P MRv2 skips copying decoded tokens to all_token_ids.cpu;
            # backfill the current decode input token into all_token_ids.cpu before _prepare_ngram_context reads it.
            if (
                not pure_prefill
                and getattr(self.vllm_config, "speculative_config", None) is None
                and num_reqs > 0
                and hasattr(req_states, "all_token_ids")
                and hasattr(req_states, "num_computed_tokens_cpu")
                and getattr(input_batch, "query_start_loc_np", None) is not None
            ):
                qsl_np = input_batch.query_start_loc_np
                idx_np = getattr(input_batch, "idx_mapping_np", None)
                if idx_np is None:
                    idx_np = input_batch.idx_mapping[:num_reqs].to("cpu").numpy()
                all_cpu = req_states.all_token_ids.cpu
                nct_cpu = req_states.num_computed_tokens_cpu
                for b in range(num_reqs):
                    if is_pref_np is not None and bool(is_pref_np[b]):
                        continue
                    r_idx = int(idx_np[b])
                    start = int(qsl_np[b])
                    end = int(qsl_np[b + 1])
                    if r_idx >= 0 and end - start == 1 and start < num_tokens:
                        pos_b = int(nct_cpu[r_idx])
                        if 0 <= pos_b < all_cpu.shape[1]:
                            all_cpu[r_idx, pos_b] = int(ids_cpu[start])
        out = orig_prep_inputs(self, input_batch, req_states)
        if getattr(self.model_config, "uses_mrope", False) and "positions" in out:
            from vllm_ascend._310p.ops.rotary_embedding import prepare_mrope_cos_sin_slices_from_runner
            prepare_mrope_cos_sin_slices_from_runner(self, out["positions"])
        if uses_ple and "ngram_context" in out:
            if ids_cpu is None:
                if getattr(input_batch, "input_ids_cpu", None) is not None and num_tokens == 0:
                    ids_cpu = input_batch.input_ids_cpu[:0].to(torch.int64)
                else:
                    ids_cpu = input_batch.input_ids[:num_tokens].to("cpu", dtype=torch.int64)
            qsl_len = out["query_start_loc"].numel()
            if getattr(input_batch, "query_start_loc_np", None) is not None:
                qsl_cpu = torch.from_numpy(input_batch.query_start_loc_np[:qsl_len]).to(torch.int64)
            else:
                qsl_cpu = out["query_start_loc"].to("cpu", dtype=torch.int64)
            num_reqs = int(input_batch.num_reqs)
            if qsl_len > num_reqs + 1:
                qsl_cpu = qsl_cpu.clone()
                qsl_cpu[num_reqs + 1 :].fill_(num_tokens)
            ctx_cpu = getattr(self, "_last_ngram_ctx_cpu", None)
            if ctx_cpu is None or ctx_cpu.shape != out["ngram_context"].shape:
                ctx_cpu = out["ngram_context"].to("cpu", dtype=torch.int64)
            _prepare_ple_staging_310p(self, num_tokens, ids_cpu, qsl_cpu, ctx_cpu, dummy=False)
        return out
    q4_ms.AscendQwen4ExpModelState.prepare_inputs = _prep_inputs_310p

    orig_prep_dummy = q4_ms.AscendQwen4ExpModelState.prepare_dummy_inputs
    def _prep_dummy_inputs_310p(self, num_reqs, num_tokens):
        out = orig_prep_dummy(self, num_reqs, num_tokens)
        if getattr(self.model_config, "uses_mrope", False) and "positions" in out:
            from vllm_ascend._310p.ops.rotary_embedding import prepare_mrope_cos_sin_slices_from_runner
            prepare_mrope_cos_sin_slices_from_runner(self, out["positions"])
        if getattr(self, "uses_ngram_embedding", False):
            _prepare_ple_staging_310p(self, num_tokens, None, None, None, dummy=True)
        return out
    q4_ms.AscendQwen4ExpModelState.prepare_dummy_inputs = _prep_dummy_inputs_310p

    orig_ms_prepare_attn = q4_ms.AscendQwen4ExpModelState.prepare_attn
    def _prep_attn_310p(self, *args, **kwargs):
        from vllm.config.compilation import CUDAGraphMode
        input_batch = args[0] if len(args) > 0 else kwargs["input_batch"]
        cudagraph_mode = args[1] if len(args) > 1 else kwargs.get("cudagraph_mode")
        for_capture = args[6] if len(args) > 6 else kwargs.get("for_capture", False)
        if not hasattr(self, "_capture_seq_lens_by_ptr"):
            self._capture_seq_lens_by_ptr = {}
        if for_capture:
            ptr = input_batch.seq_lens.data_ptr()
            rec = self._capture_seq_lens_by_ptr.get(ptr)
            if rec is None or input_batch.seq_lens.numel() > rec.numel():
                self._capture_seq_lens_by_ptr[ptr] = input_batch.seq_lens
        elif cudagraph_mode == CUDAGraphMode.FULL:
            rt_sl = input_batch.seq_lens
            for cap_sl in self._capture_seq_lens_by_ptr.values():
                n_cp = min(cap_sl.numel(), rt_sl.numel())
                cap_sl[:n_cp].copy_(rt_sl[:n_cp], non_blocking=True)
                if n_cp < cap_sl.numel():
                    cap_sl[n_cp:].zero_()
        return orig_ms_prepare_attn(self, *args, **kwargs)
    q4_ms.AscendQwen4ExpModelState.prepare_attn = _prep_attn_310p

    # Read PLE ngram_context from 310P's CPU-owned num_computed_tokens_cpu & all_token_ids.cpu
    # (on 310P MRv2, .gpu views are not UVA-synced after CPU-side decode token updates).
    def _prepare_ngram_context_310p(self, input_batch, req_states):
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        ctx_full_cpu = getattr(self, "_ngram_ctx_cpu_buf", None)
        if ctx_full_cpu is None or ctx_full_cpu.shape != context.shape:
            ctx_full_cpu = torch.full(context.shape, self.ngram_eos_token_id, dtype=torch.int64)
            self._ngram_ctx_cpu_buf = ctx_full_cpu
        else:
            ctx_full_cpu.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            self._last_ngram_ctx_cpu = ctx_full_cpu
            return context
        requests_cpu = input_batch.idx_mapping[:num_reqs].to("cpu", dtype=torch.long)
        if hasattr(req_states, "num_computed_tokens_cpu"):
            starts_cpu = req_states.num_computed_tokens_cpu.index_select(0, requests_cpu).to(torch.long)
        else:
            starts_cpu = req_states.num_computed_tokens.gpu.index_select(
                0, input_batch.idx_mapping[:num_reqs].long()
            ).to("cpu", dtype=torch.long)
        offsets_cpu = getattr(self, "_ngram_ctx_offsets_cpu", None)
        if offsets_cpu is None:
            offsets_cpu = self.ngram_context_offsets.to("cpu", dtype=torch.long)
            self._ngram_ctx_offsets_cpu = offsets_cpu
        indices = starts_cpu.unsqueeze(1) + offsets_cpu.unsqueeze(0)
        token_ids_cpu = req_states.all_token_ids.cpu
        valid = (indices >= 0) & (indices < token_ids_cpu.shape[1])
        safe_idx = indices.clamp(0, token_ids_cpu.shape[1] - 1)
        history = token_ids_cpu[requests_cpu.unsqueeze(1), safe_idx].to(torch.int64)
        ctx_cpu = torch.where(valid, history, torch.full_like(history, self.ngram_eos_token_id))
        ctx_full_cpu[:num_reqs].copy_(ctx_cpu)
        self._last_ngram_ctx_cpu = ctx_full_cpu
        context[:num_reqs].copy_(ctx_cpu.to(device=context.device, dtype=context.dtype))
        return context

    q4_ms.AscendQwen4ExpModelState._prepare_ngram_context = _prepare_ngram_context_310p

    # E7-A: Skip unused CANN A2/A3 QSA GBSA/LIv2/Triton-RoPE metadata prep on 310P (~11.6 ms/step O(1) win).
    from vllm_ascend.models.qwen4_exp import input_adapter as q4_adapter
    q4_adapter.Qwen4ExpPreparedInputAdapter.prepare_attention_metadata = lambda self, *a, **kw: None
    q4_adapter.Qwen4ExpPreparedInputAdapter.prepare_positions = lambda self, *a, **kw: None

    # E7-B: Replace Triton scatter in MambaHybridModelState.postprocess_state with zero-sync 310P path.
    orig_ms_add_request = q4_ms.AscendQwen4ExpModelState.add_request
    def _add_request_310p(self, req_index, new_req_data):
        pin_buf = getattr(self, "_accepted_tokens_pin_310p", None)
        if pin_buf is not None and 0 <= int(req_index) < pin_buf.shape[0]:
            pin_buf.numpy()[int(req_index)] = 1
        return orig_ms_add_request(self, req_index, new_req_data)
    q4_ms.AscendQwen4ExpModelState.add_request = _add_request_310p

    def _postprocess_state_310p(self, idx_mapping, num_sampled, num_computed_tokens=None):
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return
        # On K=0 (non-speculative), num_accepted_tokens_gpu is permanently all-1s; skip all work & syncs.
        if getattr(self.vllm_config, "speculative_config", None) is None and (
            isinstance(num_sampled, int) or num_sampled.device.type == "cpu"
        ):
            return
        dev = self.num_accepted_tokens_gpu.device
        dtype = self.num_accepted_tokens_gpu.dtype
        max_reqs = int(self.num_accepted_tokens_gpu.shape[0])
        if idx_mapping.device.type == "cpu" and (isinstance(num_sampled, int) or num_sampled.device.type == "cpu"):
            import numpy as _np
            pin_buf = getattr(self, "_accepted_tokens_pin_310p", None)
            if pin_buf is None or pin_buf.shape[0] < max_reqs:
                pin_buf = torch.ones((max_reqs,), dtype=dtype, device="cpu", pin_memory=True)
                self._accepted_tokens_pin_310p = pin_buf
            pin_np = pin_buf.numpy()
            idx_np = idx_mapping.numpy()
            valid = (idx_np >= 0) & (idx_np < max_reqs)
            if valid.any():
                if isinstance(num_sampled, int):
                    pin_np[idx_np[valid]] = max(num_sampled, 1)
                else:
                    samp_np = _np.maximum(num_sampled.numpy(), 1)
                    pin_np[idx_np[valid]] = samp_np[valid]
                self.num_accepted_tokens_gpu.copy_(pin_buf[:max_reqs], non_blocking=True)
            return
        # Device-tensor fallback without D2H syncs or nonzero
        idx = idx_mapping.to(device=dev, dtype=torch.long)
        if isinstance(num_sampled, int):
            vals = torch.full((num_reqs,), max(num_sampled, 1), dtype=dtype, device=dev)
        else:
            vals = num_sampled.to(device=dev, dtype=dtype).clamp(min=1)
        slots = torch.arange(max_reqs, dtype=torch.long, device=dev).unsqueeze(0)
        match = slots == idx.unsqueeze(1)
        any_match = match.any(dim=0)
        matched_vals = (match.to(dtype) * vals.unsqueeze(1)).sum(dim=0)
        self.num_accepted_tokens_gpu.copy_(torch.where(any_match, matched_vals, self.num_accepted_tokens_gpu))

    q4_ms.AscendQwen4ExpModelState.postprocess_state = _postprocess_state_310p


    # Fallback AscendMRotaryEmbedding310 / AscendRotaryEmbedding310 to forward_native when global cos/sin slice is None
    from vllm_ascend._310p.ops import rotary_embedding as rope310

    orig_mrope_fwd = rope310.AscendMRotaryEmbedding310.forward_oot
    def _mrope_fwd_safe(self, positions, query, key=None):
        if rope310._mrope_cos_slice is None or rope310._mrope_sin_slice is None:
            return self.forward_native(positions, query, key)
        return orig_mrope_fwd(self, positions, query, key)
    rope310.AscendMRotaryEmbedding310.forward_oot = _mrope_fwd_safe

    from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_slice
    orig_rope_fwd = rope310.AscendRotaryEmbedding310.forward_oot

    def _rope_fwd_safe(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        is_neox_style_override: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        if out_dtype is not None or offsets is not None or key is None:
            if offsets is not None:
                return self.forward_native(positions, query, key, offsets)
            return self.forward_native(positions, query, key)
        if self.cos_sin_cache.device != query.device:
            self.cos_sin_cache = self.cos_sin_cache.to(query.device)
        if self.cos_sin_cache.dtype != query.dtype:
            self.cos_sin_cache = self.cos_sin_cache.to(query.dtype)
        num_tokens = query.shape[0]
        safe_pos = positions
        if positions.ndim == 1 and int(self.cos_sin_cache.shape[0]) > 0:
            pos = positions[:num_tokens] if positions.shape[0] > num_tokens else positions
            safe_pos = pos.clamp(0, int(self.cos_sin_cache.shape[0]) - 1).contiguous()
        cos, sin = get_cos_and_sin_slice()
        if cos is not None and sin is not None and cos.shape[1] >= query.shape[0]:
            return orig_rope_fwd(self, safe_pos, query, key, offsets, is_neox_style_override, out_dtype)
        # Exception-free 310P path when global cos/sin slices are uninitialized (e.g. VL/QSA partial RoPE)
        is_neox = self.is_neox_style if is_neox_style_override is None else is_neox_style_override
        if (
            safe_pos.ndim == 1
            and query.dtype in (torch.float16, torch.bfloat16)
            and self.cos_sin_cache.shape[-1] == self.rotary_dim
        ):
            if self.rotary_dim < self.head_size:
                qs, ks = query.shape, key.shape
                qv = query.view(num_tokens, -1, self.head_size)
                kv = key.view(num_tokens, -1, self.head_size)
                qr = qv[..., : self.rotary_dim].contiguous().view(num_tokens, -1)
                kr = kv[..., : self.rotary_dim].contiguous().view(num_tokens, -1)
                torch_npu._npu_rotary_embedding(safe_pos, qr, kr, self.rotary_dim, self.cos_sin_cache, is_neox)
                q_out = torch.cat((qr.view(num_tokens, -1, self.rotary_dim), qv[..., self.rotary_dim :]), dim=-1).reshape(qs)
                k_out = torch.cat((kr.view(num_tokens, -1, self.rotary_dim), kv[..., self.rotary_dim :]), dim=-1).reshape(ks)
                return q_out, k_out
            if self.rotary_dim == self.head_size:
                qs, ks = query.shape, key.shape
                qr = query.contiguous().view(num_tokens, -1)
                kr = key.contiguous().view(num_tokens, -1)
                torch_npu._npu_rotary_embedding(safe_pos, qr, kr, self.head_size, self.cos_sin_cache, is_neox)
                return qr.view(qs), kr.view(ks)
        return self.forward_native(safe_pos, query, key)

    rope310.AscendRotaryEmbedding310.forward_oot = _rope_fwd_safe



    # Replace Triton compute_token_to_req_indices with pure-PyTorch on 310P
    from vllm.v1.attention.ops import metadata as attn_meta_ops
    from vllm.v1.attention import backend as attn_backend_mod

    def _compute_token_to_req_indices_310p(
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
        num_mapped_tokens: int,
        num_tokens: int,
    ) -> torch.Tensor:
        if num_tokens == 0:
            return out[:0]
        qsl = query_start_loc.to("cpu", dtype=torch.int64)
        num_reqs = max(int(qsl.shape[0]) - 1, 1)
        tok = torch.arange(num_tokens, dtype=torch.int64)
        req = torch.bucketize(tok, qsl[1:], right=True).clamp(max=num_reqs - 1)
        req = torch.where(tok < num_mapped_tokens, req, torch.zeros_like(req))
        out[:num_tokens].copy_(req.to(device=out.device, dtype=out.dtype))
        return out[:num_tokens]

    attn_meta_ops.compute_token_to_req_indices = _compute_token_to_req_indices_310p
    if hasattr(attn_backend_mod, "compute_token_to_req_indices"):
        attn_backend_mod.compute_token_to_req_indices = _compute_token_to_req_indices_310p





def _patch_gdn_310p() -> None:
    """Provide pure-PyTorch fallbacks for _C_ascend 310P GDN ops when vllm_ascend_C is not compiled."""
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType
    if get_ascend_device_type() != AscendDeviceType._310P:
        return
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    except Exception:
        pass
    import torch.nn.functional as F
    from vllm_ascend._310p.ops.fla import fused_recurrent_gated_delta_rule as fla_rec
    from vllm_ascend._310p.ops.fla import gdn_310 as fla_gdn310
    from vllm_ascend._310p.attention import gdn_310 as attn_gdn310

    if not hasattr(torch.ops._C_ascend, "npu_causal_conv1d_310"):
        def _npu_causal_conv1d_310_py(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            conv_states: torch.Tensor | None = None,
            query_start_loc: torch.Tensor | None = None,
            cache_indices: torch.Tensor | None = None,
            initial_state_mode: torch.Tensor | None = None,
            num_accepted_tokens: torch.Tensor | None = None,
            activation_mode: int = 1,
            pad_slot_id: int = -1,
            run_mode: int = 0,
        ) -> torch.Tensor:
            # x: [T, C], weight: [K, C]
            T, C = x.shape
            K = weight.shape[0]
            state_len = K - 1
            w = weight.transpose(0, 1).float().unsqueeze(1)  # [C, 1, K]
            b_f = bias.float() if bias is not None else None
            out = torch.empty_like(x)
            # Determine conv_states layout: [slots, K-1, C] vs [slots, C, K-1]
            state_kc = conv_states is not None and conv_states.shape[1] == state_len and conv_states.shape[2] == C

            def _get_st(slot: int, has_init: bool) -> torch.Tensor:
                if conv_states is None or slot == pad_slot_id or slot < 0 or not has_init:
                    return torch.zeros((C, state_len), dtype=x.dtype, device=x.device)
                st = conv_states[slot]
                return st.transpose(0, 1) if state_kc else st[:, :state_len]

            def _set_st(slot: int, new_st_ck: torch.Tensor) -> None:
                if conv_states is None or slot == pad_slot_id or slot < 0:
                    return
                if state_kc:
                    conv_states[slot].copy_(new_st_ck.transpose(0, 1).to(conv_states.dtype))
                else:
                    conv_states[slot, :, :state_len].copy_(new_st_ck.to(conv_states.dtype))

            if run_mode == 1 and query_start_loc is None:
                # Decode: 1 token per request
                num_reqs = T
                slots = cache_indices.to("cpu").tolist() if cache_indices is not None else list(range(num_reqs))
                for r in range(num_reqs):
                    slot = int(slots[r])
                    st = _get_st(slot, True)
                    x_cur = x[r].unsqueeze(-1)  # [C, 1]
                    seq = torch.cat([st, x_cur], dim=-1)  # [C, K]
                    y = F.conv1d(seq.float().unsqueeze(0), w, bias=b_f, groups=C)[0, :, 0]
                    if activation_mode == 1:
                        y = F.silu(y)
                    out[r].copy_(y.to(x.dtype))
                    _set_st(slot, seq[:, -state_len:])
            else:
                # Prefill / varlen
                qsl = query_start_loc.to("cpu").tolist()
                num_reqs = len(qsl) - 1
                slots = cache_indices.to("cpu").tolist() if cache_indices is not None else list(range(num_reqs))
                h_init = (
                    initial_state_mode.to("cpu").tolist()
                    if initial_state_mode is not None
                    else [0] * num_reqs
                )
                for r in range(num_reqs):
                    s0, s1 = int(qsl[r]), int(qsl[r + 1])
                    q_len = s1 - s0
                    if q_len <= 0:
                        continue
                    slot = int(slots[r])
                    st = _get_st(slot, bool(h_init[r]))
                    x_req = x[s0:s1].transpose(0, 1)  # [C, q_len]
                    seq = torch.cat([st, x_req], dim=-1)  # [C, state_len + q_len]
                    y = F.conv1d(seq.float().unsqueeze(0), w, bias=b_f, groups=C)[0].transpose(0, 1)  # [q_len, C]
                    if activation_mode == 1:
                        y = F.silu(y)
                    out[s0:s1].copy_(y.to(x.dtype))
                    _set_st(slot, seq[:, -state_len:])
            return out

        setattr(torch.ops._C_ascend, "npu_causal_conv1d_310", _npu_causal_conv1d_310_py)
    else:
        # Native AscendC npu_causal_conv1d_310 assumes contiguous stride(0) == (K-1)*C,
        # whereas Qwen4's unified 6-group hybrid cache pool has padded stride(0) (e.g. 1179648).
        # Gather active request slots into a tiny contiguous buffer, run native AscendC, and scatter back.
        orig_conv_310 = torch.ops._C_ascend.npu_causal_conv1d_310

        def _npu_causal_conv1d_310_strided_safe(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            conv_states: torch.Tensor | None = None,
            query_start_loc: torch.Tensor | None = None,
            cache_indices: torch.Tensor | None = None,
            initial_state_mode: torch.Tensor | None = None,
            num_accepted_tokens: torch.Tensor | None = None,
            activation_mode: int = 1,
            pad_slot_id: int = -1,
            run_mode: int = 0,
        ) -> torch.Tensor:
            if conv_states is None or conv_states.is_contiguous() or cache_indices is None:
                return orig_conv_310(
                    x, weight, bias=bias, conv_states=conv_states,
                    query_start_loc=query_start_loc, cache_indices=cache_indices,
                    initial_state_mode=initial_state_mode, num_accepted_tokens=num_accepted_tokens,
                    activation_mode=activation_mode, pad_slot_id=pad_slot_id, run_mode=run_mode,
                )
            flat_idx = cache_indices.reshape(-1)
            n = flat_idx.shape[0]
            if n == 0:
                return orig_conv_310(
                    x, weight, bias=bias, conv_states=conv_states,
                    query_start_loc=query_start_loc, cache_indices=cache_indices,
                    initial_state_mode=initial_state_mode, num_accepted_tokens=num_accepted_tokens,
                    activation_mode=activation_mode, pad_slot_id=pad_slot_id, run_mode=run_mode,
                )
            valid = (flat_idx != pad_slot_id) & (flat_idx >= 0)
            safe_idx = torch.where(valid, flat_idx, torch.zeros_like(flat_idx)).to(torch.long)
            sub_states = _strided_gather_rows_310p(conv_states, safe_idx)
            local_idx = torch.where(
                valid,
                torch.arange(n, dtype=flat_idx.dtype, device=flat_idx.device),
                torch.full_like(flat_idx, pad_slot_id),
            ).reshape(cache_indices.shape)
            out = orig_conv_310(
                x, weight, bias=bias, conv_states=sub_states,
                query_start_loc=query_start_loc, cache_indices=local_idx,
                initial_state_mode=initial_state_mode, num_accepted_tokens=num_accepted_tokens,
                activation_mode=activation_mode, pad_slot_id=pad_slot_id, run_mode=run_mode,
            )
            scatter_idx = torch.where(valid, flat_idx, torch.full_like(flat_idx, -1))
            _strided_scatter_rows_310p(conv_states, scatter_idx, sub_states)
            return out

        setattr(torch.ops._C_ascend, "npu_causal_conv1d_310", _npu_causal_conv1d_310_strided_safe)

    if not hasattr(torch.ops._C_ascend, "npu_recurrent_gated_delta_rule_310"):
        def _npu_recurrent_gdn_310_py(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor | None,
            beta: torch.Tensor,
            state: torch.Tensor,
            cu_seqlens: torch.Tensor,
            ssm_state_indices: torch.Tensor,
            num_accepted_tokens: torch.Tensor | None = None,
            use_qk_l2norm_in_kernel: bool = True,
        ) -> torch.Tensor:
            out, _ = fla_rec.fused_recurrent_gated_delta_rule_pytorch(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                inplace_final_state=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=ssm_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            return out

        fla_gdn310.npu_recurrent_gated_delta_rule_310 = _npu_recurrent_gdn_310_py
        attn_gdn310.npu_recurrent_gated_delta_rule_310 = _npu_recurrent_gdn_310_py
    else:
        # Native AscendC npu_recurrent_gated_delta_rule_310 also assumes contiguous stride(0) == HV*V*K.
        # Slice active request rows into a compact contiguous tensor for native AscendC execution.
        orig_rec_310 = fla_gdn310.npu_recurrent_gated_delta_rule_310

        def _npu_recurrent_gdn_310_strided_safe(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor | None,
            beta: torch.Tensor,
            state: torch.Tensor,
            cu_seqlens: torch.Tensor,
            ssm_state_indices: torch.Tensor,
            num_accepted_tokens: torch.Tensor | None = None,
            use_qk_l2norm_in_kernel: bool = True,
        ) -> torch.Tensor:
            if state.is_contiguous():
                return orig_rec_310(
                    q=q, k=k, v=v, g=g, beta=beta, state=state,
                    cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            flat_idx = ssm_state_indices.reshape(-1)
            n = flat_idx.shape[0]
            if n == 0:
                return orig_rec_310(
                    q=q, k=k, v=v, g=g, beta=beta, state=state,
                    cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            valid = flat_idx >= 0
            safe_idx = torch.where(valid, flat_idx, torch.zeros_like(flat_idx)).to(torch.long)
            sub_state = _strided_gather_rows_310p(state, safe_idx)
            local_idx = torch.where(
                valid,
                torch.arange(n, dtype=flat_idx.dtype, device=flat_idx.device),
                torch.full_like(flat_idx, -1),
            ).reshape(ssm_state_indices.shape)
            out = orig_rec_310(
                q=q, k=k, v=v, g=g, beta=beta, state=sub_state,
                cu_seqlens=cu_seqlens, ssm_state_indices=local_idx,
                num_accepted_tokens=num_accepted_tokens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            scatter_idx = torch.where(valid, flat_idx, torch.full_like(flat_idx, -1))
            _strided_scatter_rows_310p(state, scatter_idx, sub_state)
            return out

        fla_gdn310.npu_recurrent_gated_delta_rule_310 = _npu_recurrent_gdn_310_strided_safe
        attn_gdn310.npu_recurrent_gated_delta_rule_310 = _npu_recurrent_gdn_310_strided_safe

    if not hasattr(torch.ops._C_ascend, "chunk_gated_delta_rule_fwd_h_vllm"):
        from vllm_ascend._310p.ops.fla import chunk_gated_delta_rule as fla_chunk

        def _chunk_gdr_310_py(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor | None = None,
            beta: torch.Tensor | None = None,
            scale: float | None = None,
            initial_state: torch.Tensor | None = None,
            output_final_state: bool = False,
            cu_seqlens: torch.Tensor | None = None,
            head_first: bool = False,
            use_qk_l2norm_in_kernel: bool = False,
            **kwargs,
        ):
            out, final_state = fla_rec.fused_recurrent_gated_delta_rule_pytorch(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            return out, final_state

        fla_chunk.chunk_gated_delta_rule_310 = _chunk_gdr_310_py
        attn_gdn310.chunk_gated_delta_rule_310 = _chunk_gdr_310_py


def _strided_gather_rows_310p(
    src: torch.Tensor,
    safe_idx: torch.Tensor,
) -> torch.Tensor:
    """O(n) gather from any non-contiguous strided pool via backing_2d.index_select."""
    n = safe_idx.shape[0]
    if n > 0 and not src.is_contiguous() and src.ndim >= 2 and src.shape[0] > 0:
        s0 = src.stride(0)
        inner = math.prod(src.shape[1:])
        if s0 > inner > 0 and src.stride(-1) == 1 and src[0].is_contiguous():
            chunk = math.gcd(s0, inner)
            if chunk > 0 and s0 % chunk == 0 and inner % chunk == 0:
                cps = s0 // chunk
                n_chunks = inner // chunk
                total_chunks = (src.shape[0] - 1) * cps + n_chunks
                backing_2d = torch.as_strided(
                    src,
                    (total_chunks, chunk),
                    (chunk, 1),
                    storage_offset=src.storage_offset(),
                )
                offsets = torch.arange(n_chunks, dtype=torch.int32, device=src.device).unsqueeze(0)
                chunk_idx = (safe_idx.to(torch.int32).unsqueeze(1) * cps + offsets).reshape(-1).to(torch.long)
                return backing_2d.index_select(0, chunk_idx).reshape(n, *src.shape[1:]).contiguous()
    return src.index_select(0, safe_idx).contiguous()


def _strided_scatter_rows_310p(
    dst: torch.Tensor,
    slot_idx: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """Zero-sync O(n) in-place scatter into a strided pool via npu_scatter_nd_update_. Negative indices are skipped."""
    n = slot_idx.shape[0]
    if n == 0:
        return
    if dst.ndim >= 2 and dst.shape[0] > 0:
        s0 = dst.stride(0)
        inner = math.prod(dst.shape[1:])
        if inner > 0 and dst.stride(-1) == 1 and dst[0].is_contiguous():
            chunk = math.gcd(s0, inner)
            if chunk > 0 and s0 % chunk == 0 and inner % chunk == 0:
                cps = s0 // chunk
                n_chunks = inner // chunk
                total_chunks = (dst.shape[0] - 1) * cps + n_chunks
                backing_2d = torch.as_strided(
                    dst,
                    (total_chunks, chunk),
                    (chunk, 1),
                    storage_offset=dst.storage_offset(),
                )
                offsets = torch.arange(n_chunks, dtype=torch.int32, device=dst.device).unsqueeze(0)
                idx_int32 = slot_idx.to(torch.int32).unsqueeze(1)
                idx_nd = torch.where(
                    idx_int32 >= 0,
                    idx_int32 * cps + offsets,
                    torch.full((n, n_chunks), -1, dtype=torch.int32, device=dst.device),
                ).reshape(-1, 1)
                src_c = src.to(dst.dtype).reshape(n * n_chunks, chunk).contiguous()
                torch_npu.npu_scatter_nd_update_(backing_2d, idx_nd, src_c)
                return
    valid = slot_idx >= 0
    if bool(valid.any()):
        dst.index_copy_(0, slot_idx[valid].to(torch.long), src[valid].to(dst.dtype))




class _SelectiveW8A8DynamicMethod310p:
    """Dedicated per-module W8A8_DYNAMIC method for large 310P dense projections."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Weights are already quantized & cast to FRACTAL_NZ transpose at load time.
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        qx, ps = torch_npu.npu_dynamic_quant(x_2d)
        if ps.dim() == 2:
            qx = qx.squeeze(1)
            ps = ps.squeeze(1)
        out = torch_npu.npu_quant_matmul(
            qx,
            layer.weight.data,
            layer._w8_scale,
            pertoken_scale=ps,
            bias=None,
            output_dtype=x.dtype,
        )
        if bias is not None:
            out = out + bias
        if len(orig_shape) != 2:
            out = out.reshape(*orig_shape[:-1], out.shape[-1])
        return out


def _quantize_module_w8a8_310p(mod: torch.nn.Module) -> int:
    w = getattr(mod, "weight", None)
    if (
        w is None
        or w.device.type != "npu"
        or w.dtype != torch.float16
        or w.ndim != 2
        or w.shape[0] < 4096
        or w.shape[1] < 2048
        or w.shape[0] % 16 != 0
        or w.shape[1] % 16 != 0
    ):
        return 0
    w_nd = w.data.contiguous()
    w_scale = (w_nd.float().abs().amax(dim=1) / 127.0).clamp(min=1e-8).contiguous()
    w_int8 = torch.round(w_nd.float() / w_scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    w_int8_nz_t = torch_npu.npu_format_cast(w_int8, 29).transpose(0, 1)
    freed_bytes = (w_nd.numel() * 2) - (w_int8.numel() + w_scale.numel() * 4)
    mod.register_buffer("_w8_scale", w_scale, persistent=False)
    mod.weight.data = w_int8_nz_t
    if hasattr(mod, "weight_nz"):
        delattr(mod, "weight_nz")
    mod.quant_method = _SelectiveW8A8DynamicMethod310p()
    del w_nd, w_int8
    return max(freed_bytes, 0)


def _quantize_selective_dense_w8a8_310p(root: torch.nn.Module) -> None:
    """Apply symmetric per-channel W8A8_DYNAMIC strictly to large dense projections."""
    targets: list[tuple[str, torch.nn.Module]] = []
    lm_head = getattr(root, "lm_head", None)
    if lm_head is not None:
        targets.append(("lm_head", lm_head))
    model_obj = getattr(root, "model", root)
    for layer in getattr(model_obj, "layers", ()):
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            for attr, child in lin.named_children():
                if attr.startswith("in_proj") and "ba" not in attr:
                    targets.append((attr, child))
        sa = getattr(layer, "self_attn", None)
        if sa is not None:
            for attr in ("qkv_proj", "q_proj"):
                child = getattr(sa, attr, None)
                if child is not None:
                    targets.append((attr, child))

    n_mod = 0
    freed_bytes = 0
    shapes_seen: dict[tuple[int, int], int] = {}
    for _, mod in targets:
        w = getattr(mod, "weight", None)
        orig_sh = (int(w.shape[0]), int(w.shape[1])) if w is not None and w.ndim == 2 else None
        fb = _quantize_module_w8a8_310p(mod)
        if fb > 0:
            n_mod += 1
            freed_bytes += fb
            if orig_sh is not None:
                shapes_seen[orig_sh] = shapes_seen.get(orig_sh, 0) + 1
    if n_mod > 0:
        torch.npu.empty_cache()
        is_rank0 = True
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                is_rank0 = torch.distributed.get_rank() == 0
        except Exception:
            pass
        if is_rank0:
            print(
                f"[qwen4_310p] W8A8_DYNAMIC dense quant active: N_modules={n_mod}, "
                f"freed_MB={freed_bytes / (1024 ** 2):.2f}, shapes={dict(sorted(shapes_seen.items()))}",
                flush=True,
            )


def _patch_mtp_310p() -> None:
    """Fix 310P MTP draft VllmConfig creation (clear parent engram_config)."""
    from vllm_ascend.utils import get_ascend_device_type, AscendDeviceType
    if get_ascend_device_type() != AscendDeviceType._310P:
        return
    import copy as _copy
    from vllm.config import replace as _vllm_replace
    from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
    from vllm_ascend.worker.v2.spec_decode.mtp import get_mtp_draft_parallel_config

    def _create_draft_vllm_config_310p(self):
        draft_model_config = self.speculative_config.draft_model_config
        model_config_for_vllm = draft_model_config
        if not isinstance(getattr(draft_model_config, "hf_overrides", None), dict):
            model_config_for_vllm = _copy.copy(draft_model_config)
            model_config_for_vllm.hf_overrides = {}
        parallel_config = get_mtp_draft_parallel_config(self.vllm_config)
        return _vllm_replace(
            self.vllm_config,
            model_config=model_config_for_vllm,
            parallel_config=parallel_config,
            quant_config=self.vllm_config.quant_config,
            engram_config=None,
        )

    AscendMTPSpeculator310._create_draft_vllm_config = _create_draft_vllm_config_310p

    # Fix K>1 draft-decode ACLGraph metadata copy for QSA (.block_table instead of .block_tables)
    from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import (
        AutoRegressiveAclGraphManager310,
        CudaGraphManager as _AR_CudaGraphManager,
    )

    orig_ar_run_fullgraph = AutoRegressiveAclGraphManager310.run_fullgraph

    def _ar_run_fullgraph_310p(self, desc):
        if self.is_draft_model_prefill:
            return orig_ar_run_fullgraph(self, desc)
        ms = self.speculator.model_state
        runtime_seq_lens = self.speculator.input_buffers.seq_lens
        refresh = getattr(ms, "_refresh_capture_seq_lens", None)
        if callable(refresh):
            refresh(runtime_seq_lens)
        pending_attn = getattr(self.speculator, "_pending_draft_attn_metadata", None)
        if pending_attn is not None:
            capture_attn = self._decode_capture_attn_metadata[desc]
            if capture_attn is not None:
                for layer_name, captured in capture_attn.items():
                    runtime = pending_attn[layer_name]
                    if captured is None or runtime is None:
                        continue
                    cap_sl = getattr(captured, "seq_lens", None)
                    rt_sl = getattr(runtime, "seq_lens", None)
                    if cap_sl is not None and rt_sl is not None and cap_sl.data_ptr() != rt_sl.data_ptr():
                        cap_sl.copy_(rt_sl, non_blocking=True)
                    for bt_attr in ("block_tables", "block_table", "logical_positions", "token_to_req", "slot_mapping"):
                        cap_t = getattr(captured, bt_attr, None)
                        rt_t = getattr(runtime, bt_attr, None)
                        if (
                            isinstance(cap_t, torch.Tensor)
                            and isinstance(rt_t, torch.Tensor)
                            and cap_t.shape == rt_t.shape
                            and cap_t.data_ptr() != rt_t.data_ptr()
                        ):
                            cap_t.copy_(rt_t, non_blocking=True)
            ms.attn_metadata = pending_attn
        _AR_CudaGraphManager.run_fullgraph(self, desc)
        return self._decode_step_draft_tokens, self._decode_step_hidden_states

    AutoRegressiveAclGraphManager310.run_fullgraph = _ar_run_fullgraph_310p

    # Fix 310P aclnnInplaceIndexFill missing DT_INT64 inside PleShortConvAttentionMetadataBuilder.build (mixed/padded spec batches)
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder

    orig_ple_build = PleShortConvAttentionMetadataBuilder.build

    def _ple_build_310p_safe(self, *args, **kwargs):
        orig_index_fill = torch.Tensor.index_fill_

        def _safe_index_fill(tensor_self, dim, index, value):
            if tensor_self.device.type == "npu" and tensor_self.dtype == torch.int64 and dim == 0:
                if index.numel() == 0:
                    return tensor_self
                idx = index.to(dtype=torch.long, device=tensor_self.device)
                vals = torch.full((idx.shape[0],), value, dtype=tensor_self.dtype, device=tensor_self.device)
                return tensor_self.index_copy_(0, idx, vals)
            return orig_index_fill(tensor_self, dim, index, value)

        torch.Tensor.index_fill_ = _safe_index_fill
        try:
            return orig_ple_build(self, *args, **kwargs)
        finally:
            torch.Tensor.index_fill_ = orig_index_fill

    PleShortConvAttentionMetadataBuilder.build = _ple_build_310p_safe

    # Prevent rejected-slot stale/corrupted old_pos propagation in MTP draft prefill positions
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as _ar_speculator
    from vllm_ascend._310p.worker.v2 import spec_utils as _spec_utils_310

    orig_prepare_prefill_310 = _spec_utils_310.prepare_prefill_inputs_cpu

    def _prepare_prefill_inputs_310p_safe(
        last_token_indices,
        current_draft_step,
        input_buffers,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        max_num_reqs,
    ):
        out = orig_prepare_prefill_310(
            last_token_indices,
            current_draft_step,
            input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            max_num_reqs,
        )
        n = int(input_batch.num_reqs)
        num_tokens = int(input_batch.query_start_loc_np[n]) if n > 0 else 0
        if num_tokens > 0:
            pos_buf = input_buffers.positions
            src_pos = input_batch.positions[:num_tokens].to(dtype=pos_buf.dtype)
            offs = _spec_utils_310.cached_offsets(
                pos_buf.device,
                max(pos_buf.numel(), num_tokens),
            )
            _spec_utils_310.copy_prefix_310p(pos_buf, src_pos, offs)
        return out

    _spec_utils_310.prepare_prefill_inputs_cpu = _prepare_prefill_inputs_310p_safe
    if getattr(_ar_speculator, "prepare_prefill_inputs", None) is orig_prepare_prefill_310:
        _ar_speculator.prepare_prefill_inputs = _prepare_prefill_inputs_310p_safe


def apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    _load_w4_runtime()
    _patch_ple_310p()
    _patch_ple_ops_310p()
    _patch_qwen4_decoder_and_loader()
    _patch_qsa_fp16_310p()
    _patch_hc_310p()
    _patch_sampler_310p()
    _patch_gdn_310p()
    _patch_mtp_310p()

#!/usr/bin/env python3
"""Wrapper around llama.cpp/convert_hf_to_gguf.py for Qwen4-35B-A3B on Ascend host.

Works around two host-environment issues without modifying system packages or model files:
1. Stubs out `torch_npu` (which crashes in `_get_cann_version` on CANN 9.0.1 / torch_npu 2.9.0.post4)
   during CPU-only GGUF export.
2. Falls back to `PreTrainedTokenizerFast.from_pretrained` when `transformers` 4.x does not
   recognize `tokenizer_class: "TokenizersBackend"` from transformers 5.x checkpoints.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
sys.modules["torch_npu"] = None  # type: ignore[assignment]

LLAMA_CPP_DIR = Path("/root/llm/src/llama.cpp")
for p in (str(LLAMA_CPP_DIR), str(LLAMA_CPP_DIR / "gguf-py")):
    if p not in sys.path:
        sys.path.insert(0, p)

import transformers  # noqa: E402

_orig_from_pretrained = transformers.AutoTokenizer.from_pretrained


def _compat_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
    try:
        return _orig_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
    except ValueError as exc:
        if "TokenizersBackend" not in str(exc):
            raise
        return transformers.PreTrainedTokenizerFast.from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )


transformers.AutoTokenizer.from_pretrained = staticmethod(_compat_from_pretrained)  # type: ignore[assignment]

if __name__ == "__main__":
    script = str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py")
    sys.argv = [script, *sys.argv[1:]]
    runpy.run_path(script, run_name="__main__")

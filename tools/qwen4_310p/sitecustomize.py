# Auto-loaded in vLLM parent and worker processes when PYTHONPATH includes this dir.
import os
if os.environ.get("QWEN4_310P_W4A8_PATCH", "1") == "1":
    try:
        import qwen4_310p_patch
        qwen4_310p_patch.apply_patch()
    except Exception as exc:
        import sys, traceback
        print(f"[qwen4_310p_patch] failed in sitecustomize: {exc}", file=sys.stderr)
        traceback.print_exc()

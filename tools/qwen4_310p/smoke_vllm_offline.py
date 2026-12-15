import time
import qwen4_310p_patch
qwen4_310p_patch.apply_patch()

from vllm import LLM, SamplingParams

def main():
    t0 = time.perf_counter()
    llm = LLM(
        model="/root/llm/models/qwen4-35b-a3b-w4a8",
        dtype="float16",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=4096,
        max_num_seqs=1,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.85,
        language_model_only=True,
        enable_prefix_caching=False,
    )
    print(f"=== 40-layer Qwen4-35B-A3B W4A8 LLM initialized in {time.perf_counter() - t0:.2f}s ===", flush=True)

    prompt = "<|im_start|>user\n你好，请用一句话介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n"
    params = SamplingParams(temperature=0.0, max_tokens=64)
    t1 = time.perf_counter()
    outputs = llm.generate([prompt], params)
    dt = time.perf_counter() - t1
    for o in outputs:
        text = o.outputs[0].text
        n_tok = len(o.outputs[0].token_ids)
        n_in = len(o.prompt_token_ids)
        print(f"=== REAL 40-LAYER OUTPUT ({n_in} in -> {n_tok} out in {dt:.2f}s, avg {n_tok/max(dt,1e-6):.2f} tok/s) ===", flush=True)
        print(text, flush=True)
        print("=== END OUTPUT ===", flush=True)

if __name__ == "__main__":
    main()

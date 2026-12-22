import json, os, time

from vllm import LLM, SamplingParams

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
TP = int(os.environ.get("TP", 1))
N = int(os.environ.get("NUM_PROMPTS", 64))
OUT_TOKENS = int(os.environ.get("OUT_TOKENS", 128))

prompt = ("Explain how GPU memory fragmentation affects scheduling "
          "in a Kubernetes cluster. Be specific and detailed.")
prompts = [prompt] * N

t0 = time.perf_counter()
llm = LLM(model=MODEL, tensor_parallel_size=TP,
          gpu_memory_utilization=0.85, max_model_len=2048,
          enforce_eager=False, disable_log_stats=True)
load_s = time.perf_counter() - t0

sp = SamplingParams(temperature=0.0, max_tokens=OUT_TOKENS, ignore_eos=True)
llm.generate(prompts[:4], sp)

t0 = time.perf_counter()
outs = llm.generate(prompts, sp)
elapsed = time.perf_counter() - t0

gen = sum(len(o.outputs[0].token_ids) for o in outs)
res = {
    "model": MODEL, "tensor_parallel": TP, "num_prompts": N,
    "load_sec": round(load_s, 1),
    "elapsed_sec": round(elapsed, 2),
    "generated_tokens": gen,
    "output_tokens_per_sec": round(gen / elapsed, 1),
    "requests_per_sec": round(N / elapsed, 2),
    "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE", "0"),
}
print("RESULT " + json.dumps(res))

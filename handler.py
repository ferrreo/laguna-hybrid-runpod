import json
import os


def sampling_options(payload):
    names = {
        "frequency_penalty",
        "max_tokens",
        "presence_penalty",
        "repetition_penalty",
        "seed",
        "stop",
        "temperature",
        "top_k",
        "top_p",
    }
    options = {name: payload[name] for name in names if name in payload}
    options.setdefault("max_tokens", 256)
    options.setdefault("temperature", 0.7)
    options.setdefault("top_p", 0.95)
    return options


if os.getenv("SELF_TEST"):
    assert sampling_options({}) == {
        "max_tokens": 256,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    assert "ignored" not in sampling_options({"ignored": True})
    raise SystemExit


hybrid_tier = os.environ.pop("LAGUNA_HYBRID_TIER", None)
import runpod
if hybrid_tier is not None:
    os.environ["LAGUNA_HYBRID_TIER"] = hybrid_tier
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


tokenizer = None
llm = None


def handler(job):
    payload = job.get("input", {})
    prompt = payload.get("prompt")
    if prompt is None and "messages" in payload:
        template_options = payload.get("chat_template_kwargs", {})
        if "tools" in payload:
            template_options = {**template_options, "tools": payload["tools"]}
        prompt = tokenizer.apply_chat_template(
            payload["messages"],
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("input requires non-empty prompt or messages")

    result = llm.generate(
        [prompt], SamplingParams(**sampling_options(payload)), use_tqdm=False
    )[0]
    choices = [
        {"text": output.text, "finish_reason": output.finish_reason}
        for output in result.outputs
    ]
    return {
        "choices": choices,
        "usage": {
            "input_tokens": len(result.prompt_token_ids),
            "output_tokens": sum(len(output.token_ids) for output in result.outputs),
        },
    }


if __name__ == "__main__":
    model = os.environ["MODEL_NAME"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(
        model=model,
        max_model_len=int(os.getenv("MAX_MODEL_LEN", "200000")),
        max_num_seqs=int(os.getenv("MAX_NUM_SEQS", "4")),
        max_num_batched_tokens=int(os.getenv("MAX_NUM_BATCHED_TOKENS", "4096")),
        gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.86")),
        tensor_parallel_size=1,
        moe_backend=os.getenv("MOE_BACKEND", "flashinfer_cutlass"),
        attention_backend=os.getenv("ATTENTION_BACKEND", "TRITON_ATTN"),
        compilation_config=json.loads(os.getenv("COMPILATION_CONFIG", "{}")),
        override_generation_config=json.loads(
            os.getenv(
                "OVERRIDE_GENERATION_CONFIG",
                '{"temperature":0.7,"top_p":0.95}',
            )
        ),
    )
    runpod.serverless.start({"handler": handler})

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.v1.metrics.reader import Counter, Vector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("eager", [True, False])
def test_fully_accepted_rounds(eager):
    """High self-draft acceptance must persist across full rounds."""
    model = "Qwen/Qwen3.5-0.8B"
    llm = LLM(
        model=model,
        speculative_config={
            "method": "draft_model",
            "model": model,
            "num_speculative_tokens": 3,
        },
        language_model_only=True,
        dtype="bfloat16",
        enforce_eager=eager,
        enable_prefix_caching=False,
        disable_log_stats=False,
        attention_backend="TRITON_ATTN",
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.77,
        seed=42,
    )
    prompts = [
        "请介绍一下中国的四大发明。",
        "什么是大语言模型？",
        "解释一下Transformer的工作原理。",
        "为什么天空是蓝色的？",
    ]
    params = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)

    def counts():
        metrics = llm.get_metrics()
        counters = {m.name: int(m.value) for m in metrics if isinstance(m, Counter)}
        pos = next(
            m.values
            for m in metrics
            if isinstance(m, Vector)
            and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
        )
        return (
            counters["vllm:spec_decode_num_drafts"],
            counters["vllm:spec_decode_num_draft_tokens"],
            counters["vllm:spec_decode_num_accepted_tokens"],
            pos[2],
        )

    llm.generate(["Hello"], SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
    results = []
    for batch in (1, 4):
        before = counts()
        outputs = llm.generate(prompts[:batch], params, use_tqdm=False)
        assert all(len(o.outputs[0].token_ids) == 128 for o in outputs)
        rounds, drafted, accepted, full = (
            a - b for a, b in zip(counts(), before, strict=True)
        )
        print(f"RESULT {eager=} {batch=} {rounds=} {drafted=} {accepted=} {full=}")
        results.append((rounds, drafted, accepted, full))
    # The third draft being accepted implies the entire prefix was accepted.
    for rounds, drafted, accepted, full in results:
        assert drafted > 0 and accepted / drafted >= 0.95
        assert full > rounds * 0.90

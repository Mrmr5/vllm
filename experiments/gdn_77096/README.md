# Standalone GDN drafter regression cases for [vLLM #77096](https://github.com/vllm-project/vllm/issues/77096)

This branch contains test material only. It leaves the inference runtime unchanged.

## Deterministic state checks

Run with CUDA, PyTorch, pytest and a compatible vLLM installation.

    python -m pytest -q experiments/gdn_77096/test_gdn_rollback.py

Seven cases exercise the bundled Triton commit helper in prototype.py. Four check strides, layouts and depths. Three compare GPU results with a serial history keyed by request ID.

| Case | Request order and accepted draft count per row |
|---|---|
| Mixed lengths | ABCD [3,0,2,1] → ABCD [0,2,1,3] |
| Reordering and slot reuse | ABCD [1,2,3,0] → DACE [3,1,0,2] → EAD [0,3,2] |
| Full acceptance | ABCD [3,3,3,3] for three consecutive rounds |

The tests use integer tags to detect duplicate or missing inputs and verify the three-entry convolution window. E is initialized on B's retired blocks. Scratch is overwritten after each round. The schedule simulates the supplied block table, so it does not exercise scheduler allocation or the GDN recurrence math.

For another implementation, replace the commit call and adapt the state layout. This prototype commits the previous correction and the accepted drafts. For a checkpoint after the correction, start from that checkpoint, append only the accepted drafts and the new correction, and compare at that boundary. Running the bundled helper alone cannot validate a different implementation.

## Model regression

Use a runtime that supports standalone Qwen3.5 drafting. Run each mode in a fresh process with the model available locally or via Hugging Face.

    export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=2
    python -m pytest -qs experiments/gdn_77096/test_self_draft.py -k True
    python -m pytest -qs experiments/gdn_77096/test_self_draft.py -k False

True selects eager and False selects the default graph mode. The model test uses the installed runtime, independently of prototype.py. It can fail on an unfixed runtime. The counts below came from separate patched vLLM 0.35.0 installations with standalone architecture support and graph fixes, with and without my local rollback implementation. The branch does not install those patches.

RTX 4060 Ti 8 GB, BF16 Qwen3.5-0.8B self-drafting, greedy, K=3, no prefix caching, 128 tokens per request. Eager and graph runs gave the same counts after warm-up.

| Rollback | Batch | Accepted / drafted | Full / request rounds |
|---|---:|---:|---:|
| off | 1 | 63/195 | 3/65 |
| off | 4 | 219/870 | 18/290 |
| on | 1 | 96/99 | 32/33 |
| on | 4 | 386/390 | 128/130 |

At K=3 the third-position counter counts fully accepted request rounds. These aggregate metrics do not show their order. Local guards require at least 95% token acceptance and over 90% full rounds. Batch 1 on these prompts fell below 98%.

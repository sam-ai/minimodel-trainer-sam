# OliveKLM validation gates

Run the offline corpus fixture with Python 3.11+ and installed numpy,
transformers, tokenizers and pytest:

    python -m pytest research/oliveklm/test_corpus_pipeline.py -v

Run recurrence parity with PyTorch and Triton installed:

    python -m pytest research/oliveklm/test_kernel_equivalence.py -v

CUDA cases skip on CPU-only hosts. The kernel module imports Triton even for
manual CPU recurrence; a missing Triton installation skips the module.
These tests cover first-order gradients, nonzero initial state, reset decay,
single/multiple timesteps and a partial value-column tile.

Run strict checkpoint verification against reviewed local model source:

    python scripts/verify_oliveklm_checkpoint.py MODEL --reviewed-code

Before merge, execute single-GPU and dual-GPU training smoke runs, compare
interrupted/resumed runs against uninterrupted runs, and record exact
checkpoint, dataset and kernel revisions. Passing the synthetic tests alone
does not establish pretrained architecture equivalence or training stability.

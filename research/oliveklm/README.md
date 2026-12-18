# Experimental OliveKLM CUDA training

This isolated research migration preserves the notebook's optimized recurrence, DDP, binary corpus checks, token-budget schedule, evaluation and checkpoint machinery. It does not change the existing MiniModel Trainer CLI or architecture registry.

## Kaggle

Clone this repository into /kaggle/working/minimodel-trainer-sam and open notebooks/OliveKLM_Training_Kaggle.ipynb. Enable internet, select T4 x2, add HF_TOKEN as a Kaggle secret, choose STAGE, and review the downloaded Python source before enabling trust. Start at 1M predicted tokens, then 10M, 25M, 50M, 100M. Uploads are disabled by default.

* pretrain: pinned MinimaLabs/KLM-1.6 architecture source, random initialization, original sam2ai/OliveCorpus-100M binary corpus, initialized n-gram keys, LR 3e-4.
* continued: pinned TinyOlive/OliveKLM-101M-Base weights, original tokenizer and n-gram keys, TinyOlive/OliveCorpusKnowledge plus 30% original replay windows, LR 5e-5.

The architecture is downloaded at a pinned revision rather than vendored. Knowledge revision is resolved and recorded; pin it explicitly across sessions. New checkpoints are not compatible with prior notebook worker hashes. The original worker is experimental and requires live CUDA validation. Colab support, native architecture registration, full offline tests, and broader bilingual evaluation are follow-up work. Do not merge before validating kernel parity, resume, and a 1M-token run in both modes. No data or weights are committed.

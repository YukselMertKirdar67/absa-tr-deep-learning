# Turkish Aspect-Based Sentiment Analysis: From BiLSTM to ModernBERT-TR

Deep Learning course term project. We predict the sentiment (**positive / negative / neutral**) towards each **aspect** of a Turkish review sentence and compare a BiLSTM trained from scratch with three pre-trained Turkish Transformers.

> *"Kargo çok hızlıydı ama kumaşı kalitesiz."* ("Shipping was very fast but the fabric is poor quality.")
> → **kargo** (shipping): positive · **kumaş** (fabric): negative

**Authors:** Yüksel Mert Kırdar · Alper Yılmaz

## Results (test set, 5,798 aspects)

| Model | Params | Accuracy | Macro-F1 | Macro-F1 (3 seeds) |
|---|---|---|---|---|
| BiLSTM + Attention | 4.2M | 0.753 | 0.545 | 0.554 ± 0.009 |
| Cosmos BERT-mini | 11.5M | 0.817 | 0.562 | 0.572 ± 0.009 |
| BERTurk | 110.6M | 0.880 | 0.703 | 0.705 ± 0.003 |
| **ModernBERT-TR** | 149.3M | **0.893** | **0.730** | **0.732 ± 0.010** |
| **ModernBERT-TR + tuned neutral threshold** | 149.3M | 0.884 | **0.764** | **0.771 ± 0.006** |

Macro-F1 is the main metric because the classes are imbalanced (only 3.2% of the training aspects are neutral).

### Key findings
- **Pre-training matters, but only with enough capacity.** ModernBERT-TR beats the BiLSTM by +0.185 macro-F1, while the small BERT-mini is only +0.017 better: it predicted *neutral* for just 1 of 437 neutral test aspects.
- **ModernBERT-TR is better than BERTurk, but by a small margin.** It wins in all 3 seeds and in every hard-case group (largest gain on irony), and a paired bootstrap test finds the difference significant in 2 of 3 seeds (mean +0.026).
- **The neutral class is the main weakness.** Tuning the neutral decision threshold on the validation set raised neutral recall from 0.25 to 0.50 and macro-F1 to 0.764, more than re-training with a class-weighted loss (0.739).
- **The BiLSTM cannot separate aspects.** Its attention looks at the same words for different aspects of the same sentence.

| Confusion matrices | Robustness over 3 seeds |
|---|---|
| ![Confusion matrices](figures/confusion_matrices.png) | ![Seed robustness](figures/seed_robustness.png) |

More figures: [learning curves](figures/learning_curves.png) · [hard cases](figures/hard_cases.png) · [BiLSTM attention](figures/bilstm_attention.png) · [neutral-class fix](figures/neutral_fix_confusion.png)

## Dataset

[ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr) (YTU COSMOS, 2026, CC BY-SA 4.0): 16,031 Turkish review sentences (e-commerce, supplements, movies) with 24,439 aspects. Official splits: 17,423 / 1,218 / 5,798 aspects (train / validation / test). The data is downloaded automatically by the notebook and is not stored in this repository.

## Models and methods

- **BiLSTM + Attention** (from scratch): word + segment embeddings → 2-layer BiLSTM → additive attention → linear classifier.
- **Fine-tuned Transformers:** [Cosmos Turkish BERT-mini](https://huggingface.co/ytu-ce-cosmos/turkish-mini-bert-uncased), [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased), [ModernBERT-TR](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base).
- **Input:** sentence-pair format `[CLS] sentence [SEP] aspect [SEP]`.
- **Training:** AdamW, linear warm-up and decay, gradient clipping, fp16, best epoch selected by validation macro-F1.
- **Neutral-class experiments:** class-weighted loss (1/√frequency) and a validation-tuned neutral logit bias.
- **Evaluation:** accuracy, macro-/weighted-F1, confusion matrices, hard-case groups (negation, irony, contrast, implicit aspects), 3 random seeds and a paired bootstrap test (2,000 resamples).

## Repository structure

```
ABSA_TR_Deep_Learning_Project.ipynb   # full, executed notebook (code, explanations, results)
report/report.pdf                     # PDF export of the executed notebook
figures/                              # key figures used in this README
requirements.txt
```

## How to run

1. Open `ABSA_TR_Deep_Learning_Project.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The full run, including the 3-seed analysis, takes about 65–70 minutes on a T4.

To run locally instead: `pip install -r requirements.txt` (a CUDA GPU is strongly recommended).

## References

1. YTU COSMOS – [ABSA-TR dataset](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr) and [ModernBERT-TR](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base)
2. Kesgin, H. T., Yüce, M. K., Amasyalı, M. F. (2023). *Developing and Evaluating Tiny to Medium-Sized Turkish BERT Models.* arXiv:2307.14134
3. Schweter, S. (2020). *BERTurk – BERT models for Turkish.*
4. Warner, B. et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT).* arXiv:2412.13663
5. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL

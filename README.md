# CS Study Question Classifier (`distilbert-base-uncased`)

This project tests whether `distilbert-base-uncased` can classify computer science study questions across three core subfields: **Programming**, **Machine Learning**, and **Data Science**. Automated routing helps organize study notes, tag tutoring forums, and build adaptive quiz banks, but shared vocabulary—like Python, arrays, algorithms, and functions—makes short-text classification non-trivial.

## Dataset & Split

To test this, I built a balanced dataset of 201 computer science questions (`cs_questions_dataset.csv`) combining self-authored questions with AI-assisted generation, with exactly 67 questions per class:

* **Programming (67 questions):** Data structures, memory management, object-oriented design, concurrency, networking, version control, and software debugging.
* **Machine Learning (67 questions):** Neural network optimization, regularization, Transformers, ensemble methods, loss functions, and model evaluation metrics.
* **Data Science (67 questions):** Exploratory data analysis, pandas data wrangling, statistical hypothesis testing, data visualization, and experimental bias.

To prevent data leakage and keep class ratios consistent across every stage, I used a two-step stratified split (`random_state=42`): **141 training** questions (47 per class, 70.1%), **30 validation** questions (10 per class, 14.9%), and **30 held-out test** questions (10 per class, 14.9%).

## Model & Training Setup

* **Pre-Trained Model:** Both experiments use `distilbert-base-uncased` (66.96 million total parameters, 6 Transformer encoder layers, 768 hidden size) with a sequence classification head (`pre_classifier` dense layer, dropout, and a 3-class linear output layer).
* **Freezing Strategy:** In the Frozen DistilBERT baseline, all parameters in the 6-layer encoder backbone were frozen (`requires_grad = False`), training only the classification head (592,899 trainable parameters, or 0.89% of total parameters). In the Fine-Tuned DistilBERT model, both the encoder backbone and classification head remained unfrozen (66,955,779 trainable parameters, or 100%), letting self-attention heads adapt to computer science terminology.
* **Learning Rates & Optimization:** Both regimes trained for 8 epochs (`batch_size = 16`) with AdamW (`weight_decay = 0.01`), gradient norm clipping (`max_norm = 1.0`), and a linear warmup/decay scheduler (10% warmup). The frozen setup used a learning rate of `1e-3` to fit the newly initialized head quickly, while the fine-tuned setup used `3e-5` to update pre-trained weights without catastrophic forgetting.
* **Preprocessing:** Questions were tokenized using DistilBERT's WordPiece `AutoTokenizer` (lowercasing, `[CLS]` and `[SEP]` special tokens, subword tokenization for domain terms), padded and truncated to `max_length = 64`, and paired with binary `attention_mask` tensors.

## Results

Following the HW12 evaluation setup, both models were benchmarked against random guessing and majority-class baselines on the unseen 30-question test set. End-to-end fine-tuning outperformed the frozen encoder approach, raising test accuracy from **63.33% (19/30)** to **83.33% (25/30)**.

## Error Analysis

Error analysis on the fine-tuned DistilBERT model shows how shared domain vocabulary drives boundary mistakes across subfields:

1. **Question:** “How do decorators modify function behavior in Python?” — **True:** Programming | **Predicted:** Data Science (Confidence: 41.2%)
   **Analysis:** Decorators are a Python programming construct, but `Python` frequently co-occurs with `pandas` and `numpy` in Data Science examples. Lacking explicit programming or systems cues (such as `compiler` or `memory`), the model leaned on `Python` as a surface shortcut and misrouted the item to Data Science.

2. **Question:** “How do support vector machines use kernel functions to separate non-linear data?” — **True:** Machine Learning | **Predicted:** Programming (Confidence: 44.8%)
   **Analysis:** `Kernel` and `functions` overlap with operating systems and low-level coding terms (OS kernels and functions). With 47 training samples per class, those surface tokens outweighed `support vector machines` and pulled the prediction toward Programming.

3. **Question:** “What is multicollinearity in statistical regression and how does VIF detect it?” — **True:** Data Science | **Predicted:** Machine Learning (Confidence: 47.5%)
   **Analysis:** Regression spans both statistical Data Science and supervised Machine Learning. Because regression and feature-related terms appear in both classes, the model conflated statistical multicollinearity diagnostics (VIF) with predictive Machine Learning.

## Limitations

* **High variance on a small test set:** With only 30 test questions (10 per class), each question shifts accuracy by 3.33 percentage points—making 83.33% a proof of concept rather than a tight estimate of real-world performance.
* **Cleaner wording than real student prompts:** Because the dataset blends self-authored and AI-generated questions, the phrasing is more structured and self-contained than messy forum threads or multi-sentence homework questions.
* **Single-label limits on overlap:** Assigning one exclusive label forces borderline topics—like Python data cleaning or linear regression—into a single bucket even when they span multiple domains.

## Future Work

* **Expand and Diversify the Corpus:** Gather 600–1,000 authentic student questions from course discussion forums and StackOverflow tags to test how well the model handles noisy, informal phrasing.
* **5-Fold Stratified Cross-Validation:** Swap out the single 30-question test split for 5-fold cross-validation so I can report mean accuracy and standard deviation across all 201 questions.
* **Multi-Label Classification & Layer-Wise Unfreezing:** Add support for multiple labels (like `[Programming, Data Science]`) on overlapping topics, and test unfreezing just the top two DistilBERT encoder layers to balance compute cost against accuracy.

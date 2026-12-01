# NLP Projects

A collection of natural language processing projects covering spelling correction, sequence labeling, neural machine translation, parameter-efficient fine-tuning, and sentiment analysis. Each project starts from a weak baseline, and the work is about finding what limits it and improving it step by step. Every step is measured on a held-out dev set.

Built with **Python, PyTorch, and Hugging Face Transformers**. These were group projects.

## Projects at a Glance

| Project | Task | Key Techniques | Result (dev) |
|---|---|---|---|
| [Robust Phrasal Chunking](robust_phrasal_chunking/) | Sequence labeling on noisy text | DistilBERT, typo augmentation, MLP + CRF head | **F1 61.5 → 95.8** |
| [Prefix Tuning](prefix_tuning/) | Table-to-text generation | Prefix tuning written from scratch, beam search, coverage reranking | **BLEU 1.2 → 53.5** |
| [Neural Machine Translation](neural_machine_translation/) | German → English | Attention, beam search, checkpoint ensemble | **BLEU 13.6 → 16.6** |
| [Spelling Correction](spelling_correction/) | Context-aware typo correction | Masked LM + Damerau-Levenshtein ranking | **Accuracy 23% → 76%** |
| [Word Segmentation](word_segmentation/) | Splitting text with no spaces into words | N-gram model, unknown-word length penalty | **F-score 0.82 → 1.0** |
| [YouTube Sentiment Analysis](youtube_sentiment_analysis/) | 3-class sentiment classification | Data cleaning, token-length analysis, BiLSTM | In progress |

---

## Robust Phrasal Chunking with BERT

**Folder:** [`robust_phrasal_chunking/`](robust_phrasal_chunking/) · **Main file:** `answer/bertchunker.py` · **Report:** `answer/bertchunker.ipynb`

The task is to tag each word with a BIO chunk label (NP, VP, PP, and so on) using DistilBERT. The model is trained on clean CoNLL-2000 text and tested on sentences with artificial misspellings.

**What we did**

- **Typo augmentation:** each training word is misspelled with probability 0.15 by inserting, substituting, dropping, or swapping a letter in the middle of the word. New typos are generated every epoch.
- **Layer mixing:** a learned, softmax-weighted mix of all 7 DistilBERT hidden states replaces the last layer alone.
- **Subword pooling:** the subword vectors of each word are averaged, so the model predicts one tag per word.
- **Better heads:** we compared linear, MLP, CRF, and MLP + CRF heads. The CRF learns which tags can follow which.
- **Training fixes:** padding is masked out of the loss, there is a separate learning rate for each part of the model, warm-up with linear decay, and gradient clipping.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Baseline (frozen encoder, linear head) | 58.77 | 64.38 | 61.45 |
| + typo augmentation | 66.47 | 72.05 | 69.15 |
| **Final (MLP + CRF)** | **95.87** | **95.81** | **95.84** |

The baseline never predicted 5 of the 9 chunk types. The final model gets all 9 right, including ADJP (80.0), ADVP (84.6), and SBAR (92.6).

---

## Prefix Tuning for Table-to-Text Generation

**Folder:** [`prefix_tuning/`](prefix_tuning/) · **Main file:** `answer/prefixtune.py` · **Report:** `answer/prefixtune.ipynb`

The task is to turn restaurant data tables (e.g. `name : The Vaults | Type : pub`) into English descriptions using DistilGPT-2. The base model's weights stay frozen; only a small prefix is trained.

**What we did**

- **Prefix tuning written from scratch** (without the `peft` library): 5 learned vectors are added to the keys and values of every attention layer.
- **MLP prefix projection:** a small network builds the prefix during training, which makes learning much more stable. In a quick test, loss fell to 0.65 with the projection versus 3.25 without it. Only the final prefix is saved.
- **Prefix initialization** from the embeddings of real words (`Table to text:`), following Li & Liang (2021).
- **Beam search** (5 beams) with length normalization.
- **Coverage reranking:** from the final beams, we pick the sentence that leaves out the fewest table values.

| Version | BLEU |
|---|---|
| Baseline (instruction only, no training) | 1.2 |
| + prefix tuning, greedy decoding | 6.1 |
| **+ projection, beam search, coverage reranking** | **53.5** (dev), 69.9 (small set) |

---

## German–English Neural Machine Translation

**Folder:** [`neural_machine_translation/`](neural_machine_translation/) · **Main file:** `answer/neuralmt.py` · **Report:** `answer/neuralmt.ipynb`

The task is to improve a pretrained seq2seq German-to-English model. The attention module we were given was broken: it gave every source word equal weight.

**What we did**

- **Fixed attention:** additive (Bahdanau-style) attention, `α = softmax(V · tanh(W_enc·h_enc + W_dec·h_dec))`.
- **Beam search** with length normalization (score / length^α) to avoid favoring short outputs.
- **Ensemble** of 5 checkpoints (E045–E049), averaging their next-word probabilities.
- **Unknown-word replacement:** each `<unk>` is replaced with the source word that got the most attention at that step.
- **Output fixes:** the maximum length depends on the source length, and contraction tokens (`'m`, `'ve`) are joined back together.

| Version | BLEU (first 300 dev sentences) |
|---|---|
| Fixed attention, greedy, 1 model | 13.55 |
| + beam search (beam 5, α = 1.0) | 15.46 |
| + ensemble of 5 checkpoints | 16.35 |
| **Final: beam 10, α = 1.5** | **16.66** |

The final settings score **16.59 BLEU on the full dev set**.

> The pretrained checkpoints (`seq2seq_E045.pt` to `seq2seq_E049.pt`) are not stored in this repo. See `neural_machine_translation/README.md` for the download link and setup.

---

## Context-Aware Spelling Correction

**Folder:** [`spelling_correction/`](spelling_correction/) · **Main file:** `answer/spellchk.py` · **Report:** `answer/spellchk.ipynb`

The task is to correct a typo at a known position in a sentence. The typo is masked, and a masked language model suggests replacements.

**Approach:** take the model's top 300 guesses and pick the one with the lowest cost:

```
cost = DamerauLevenshtein(typo, guess) − 0.1 × log P(guess | context)
```

Edit distance does most of the work, and the language model breaks ties between equally close guesses. If the typo started with a capital letter, the answer is capitalized too.

| Version | Accuracy |
|---|---|
| Baseline (the model's top guess) | 0.23 |
| Same first letter as the typo | 0.42 |
| Smallest Levenshtein distance | 0.52 |
| Mixed similarity + probability score | 0.68 |
| **Damerau-Levenshtein + log-prob penalty + capitals** | **0.76** |

---

## Word Segmentation

**Folder:** [`word_segmentation/`](word_segmentation/) · **Main file:** `answer/ensegment.py` · **Report:** `answer/ensegment.ipynb`

The task is to split strings with no spaces (e.g. `nowthatcherisdead`) into words using unigram counts from the Google n-gram corpus.

**Approach:** unknown words get a probability that shrinks with their length, `10 / (N · 50^len(word))`, so a series of known short words wins over one long unknown word. We tested several values for the base of the penalty (5, 10, 20, and 50), and 50 handled the hardest test cases best.

**Result:** F-score went from **0.82 to 1.0** on dev.

---

## YouTube Comment Sentiment Analysis

**Folder:** [`youtube_sentiment_analysis/`](youtube_sentiment_analysis/)

This project classifies YouTube comments as Negative, Neutral, or Positive, using the [`AmaanP314/youtube-comment-sentiment`](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment) dataset.

**So far**

- **Preprocessing** (`preprocessing.py`): decodes HTML entities, replaces links with `[URL]` and usernames with `@USER`, normalizes whitespace, removes duplicates, and makes stratified 80/10/10 train/val/test splits.
- **Data analysis** (`data_inspection.py`): looks at the label balance, duplicates, comment lengths, and BERT token-length percentiles to choose the maximum input length. The plots are in `data_visualizations/`.
- **Baseline** (`rnn.py`): a bidirectional LSTM classifier with its own word vocabulary, dropout, and gradient clipping.

---

## Setup

Each project has its own `requirements.txt`. To set one up:

```bash
cd robust_phrasal_chunking   # or any other project folder
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Each project folder has the same tools for running and checking results:

```bash
python3 zipout.py           # run answer/*.py on the dev and test inputs and write output/
python3 check.py            # score the dev output against the reference
```

Some projects need extra downloads (spaCy models and pretrained checkpoints for `neural_machine_translation`). See the README in each folder.

## Repository Structure

```
.
├── word_segmentation/          # Word segmentation
├── spelling_correction/        # Spelling correction
├── robust_phrasal_chunking/    # BERT phrasal chunking
├── neural_machine_translation/ # Neural machine translation
├── prefix_tuning/              # Prefix tuning
└── youtube_sentiment_analysis/ # YouTube sentiment analysis
```

Each project folder contains `answer/`, which holds our solution (`.py`) and a report notebook (`.ipynb`) with the method, experiments, and error analysis.

# YouTube Comment Sentiment Analysis

This project classifies YouTube comments as **Negative**, **Neutral**, or **Positive**. It uses the [`AmaanP314/youtube-comment-sentiment`](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment) dataset from Hugging Face.

> **Status:** in progress. Data analysis, preprocessing, and a BiLSTM baseline are done.

## Pipeline

### 1. Preprocessing (`preprocessing.py`)

- Removes rows where both the comment text and the sentiment are duplicates.
- Cleans each comment:
  - decodes HTML entities (`&amp;` → `&`)
  - replaces links with `[URL]` and usernames with `@USER`
  - normalizes whitespace
- Encodes labels: `Negative → 0`, `Neutral → 1`, `Positive → 2`.
- Makes **stratified** 80 / 10 / 10 train / validation / test splits (seed 10), so each split has the same label balance.

### 2. Data analysis (`data_inspection.py`)

- Dataset size, missing values, and duplicate counts.
- Label distribution.
- Comment length statistics, in characters.
- **BERT token-length percentiles** (50th–99th) and the share of comments longer than 64, 128, 256, and 512 tokens, used to choose the maximum input length.
- The 10 longest comments, to check for outliers.

The plots are saved in `data_visualizations/`:

| Plot | Shows |
|---|---|
| `comment_len_distribution.png` | Histogram of comment lengths (characters) |
| `token_len_percentiles_graph.png` | Token-length percentiles |
| `token_limit_graph.png` | Share of comments over each token limit |

### 3. Baseline model (`rnn.py`)

A **bidirectional LSTM** classifier written in PyTorch:

- Vocabulary built from training-set words that appear at least twice, plus `<PAD>` and `<UNK>`.
- Inputs cut or padded to 256 tokens.
- Embedding (128) → BiLSTM (128 per direction) → concatenated final hidden states → linear layer to 3 classes.
- Dropout 0.3, Adam (LR 1e-3), gradient clipping at 1.0, batch size 128, 7 epochs.
- Prints training loss and validation accuracy after each epoch.

## Usage

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python3 data_inspection.py        # dataset statistics + plots
python3 rnn.py                    # train and evaluate the BiLSTM baseline
```

The dataset is downloaded from the Hugging Face Hub the first time you run a script.

## Next Steps

- [ ] Report the baseline's validation and test results
- [ ] Fine-tune a transformer (e.g. BERT) and compare it with the BiLSTM
- [ ] Per-class metrics and error analysis

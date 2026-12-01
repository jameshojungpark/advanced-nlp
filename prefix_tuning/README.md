# Prefix Tuning for Table-to-Text Generation

This project teaches **DistilGPT-2** to turn restaurant data tables into fluent English descriptions using **prefix tuning**. The base model's weights never change; only a small set of prefix vectors is trained.

```
Table:  name : Alimentum | area : city centre | family friendly : no | near : Burger King
Output: Alimentum is located in the city centre near Burger King . It is not family - friendly .
```

## Approach

1. **Prefix tuning written from scratch,** without the `peft` library. Five learned vectors are added to the keys and values of every attention layer as a past key-value cache:

   ```python
   def prefix_cache(self, batch_size):
       kv = self.prefix_activations().view(self.num_virtual_tokens, self.n_layer, 2, self.n_head, self.head_dim)
       kv = kv.permute(1, 2, 3, 0, 4)
       return make_cache([
           (kv[i, 0].expand(batch_size, -1, -1, -1), kv[i, 1].expand(batch_size, -1, -1, -1))
           for i in range(self.n_layer)
       ])
   ```

2. **MLP prefix projection** (`-p`). A small network builds the prefix during training, which makes learning faster and more stable. In a quick test, loss fell to 0.65 with the projection versus 3.25 without it. After training, only the final prefix is saved.
3. **Prefix initialization** from the embeddings of real words (`Table to text:`) instead of random values, following [Li & Liang, 2021](https://arxiv.org/abs/2101.00190).
4. **Input format:** `Convert the following table into English text: <table>\nEnglish text: <description>`. The loss is only computed on the description.
5. **Beam search** (5 beams) with length normalization.
6. **Coverage reranking.** From the final beams, we pick the sentence that leaves out the fewest table values. Ties go to the higher model score.
7. **Bug fixes** in the starter code: `-v` now takes a number (it was `bool`), and the missing `import logging` was added.

## Results

| Version | What changed | BLEU |
|---|---|---|
| Baseline | Instruction only, no training, random sampling | 1.2 |
| Attempt 2 | + prefix tuning (no projection), greedy decoding | 6.1 |
| **Final** | **+ projection, beam search, coverage reranking** | **53.5** (dev) · 69.9 (small) |

Training used the same settings as the baseline: 1 epoch, batch size 16, LR 5e-5, 5 prefix tokens. It took about 1 min 46 s, and 6.3% of the model's parameter count is trained.

## Files

| Path | Description |
|---|---|
| `answer/prefixtune.py` | Our solution |
| `answer/prefixtune.ipynb` | Report: method, attempts, and results |
| `bleu.py` | BLEU scoring |
| `data/train.txt.gz` | E2E NLG training data (42,061 examples) |
| `data/input/` | Dev, test, and small inputs |
| `data/reference/` | Correct dev and small outputs |
| `data/peft.pt/` | Trained prefix (`prefix.pt`) and its config |

## Usage

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train a new prefix (with projection) and overwrite data/peft.pt
python3 answer/prefixtune.py -f -p

# Generate with the saved prefix
python3 answer/prefixtune.py -i data/input/small.txt

python3 zipout.py                 # run on dev + test, write output/
python3 check.py                  # BLEU on dev
```

**Options:** `-v` number of prefix tokens · `-p` prefix projection · `--prefixhidden` projection size · `--randominit` · `-k` beam size · `--norerank` · `-e` epochs · `-b` batch size · `-r` learning rate · `-f` force retraining

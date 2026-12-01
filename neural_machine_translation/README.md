# German–English Neural Machine Translation

This project improves a pretrained seq2seq model that translates German into English. The attention module we were given was broken: it gave every source word the same weight. We fixed it, then improved how translations are decoded.

```
DE:   Sie war eine 26-jährige Frau namens Alex .
REF:  she was a 26-year - old woman named alex .
Base: she was a female woman .
Ours: she was a female woman named alex .
```

## Approach

1. **Fixed attention.** We used additive (Bahdanau-style) attention:

   ```
   score_i = W_enc(h_enc_i) + W_dec(h_dec)
   α       = softmax(V_att · tanh(score))
   context = Σ α_i · h_enc_i
   ```

   ```python
   def calcAlpha(self, decoder_hidden, encoder_out):
       score = self.W_enc(encoder_out) + self.W_dec(decoder_hidden)
       energy = self.V_att(torch.tanh(score))
       return torch.nn.functional.softmax(energy.permute(1, 0, 2), dim=1)
   ```

2. **Beam search** keeps the *k* best partial translations instead of choosing one word at a time.
3. **Length normalization.** Finished translations are ranked by `log P / length^α`, so short outputs don't win just because they are short.
4. **Checkpoint ensemble.** All 5 checkpoints (E045–E049) predict each next word, and we average their probabilities:

   ```python
   log_prob = torch.logsumexp(torch.stack(log_probs), dim=0) - math.log(len(models))
   ```

5. **Unknown-word replacement.** Each `<unk>` is replaced with the German word that got the most attention at that step, following [Luong et al., 2015](https://www.aclweb.org/anthology/P15-1002/).
6. **Output fixes.** The maximum length is 1.5 × the source length + 10 (instead of a fixed 50), and split contractions (`' m` → `'m`) are joined back together.

## Results

BLEU on the first 300 dev sentences:

| Version | Changes | BLEU |
|---|---|---|
| Baseline | Fixed attention, greedy search, 1 model | 13.55 |
| Attempt 2 | + unknown-word replacement | 13.55 |
| Attempt 3 | + beam search (beam 5, α = 1.0) | 15.46 |
| Attempt 4 | + ensemble of 2 checkpoints | 16.04 |
| Attempt 5 | + ensemble of all 5 checkpoints | 16.35 |
| **Final** | **Beam 10, α = 1.5** | **16.66** |

The final settings score **16.59 BLEU on the full dev set**.

**Trade-off:** the final setup is slower than greedy search with one model (about 3 vs. 33 sentences per second).

## Files

| Path | Description |
|---|---|
| `answer/neuralmt.py` | Our solution |
| `answer/neuralmt.ipynb` | Report: method, attempts, results, and examples |
| `utils.py` | `alphaPlot` for drawing attention heatmaps |
| `validator.py` | Example of attention visualization with TensorBoard |
| `data/input/` | German dev and test inputs |
| `data/reference/dev.out` | Correct English dev translations |
| `data/train.tok.{de,en}` | Tokenized parallel training data |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python3 -m spacy download de_core_news_sm
python3 -m spacy download en_core_web_sm
```

The pretrained checkpoints are **not stored in this repo**. Download them from [this Google Drive folder](https://drive.google.com/drive/folders/1d-cyNMrHcrxwb60EKDw8TR0_NPsWhe3l?usp=sharing) and put the 5 model files in `data/`:

```
data/seq2seq_E045.pt  ...  data/seq2seq_E049.pt
```

## Usage

```bash
python3 answer/neuralmt.py -i data/input/dev.txt > dev.out   # final settings
python3 answer/neuralmt.py -n 300 -k 1 -e none               # greedy, 1 model, first 300 lines
python3 zipout.py                                            # run on dev + test, write output/
python3 check.py                                             # BLEU on dev
```

**Options:** `-m` main model · `-e` ensemble models (`auto` / `none` / comma-separated files) · `-k` beam size (1 = greedy) · `-a` length-normalization α · `-u` turn off `<unk>` replacement · `-n` number of input lines

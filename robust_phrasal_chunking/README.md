# Robust Phrasal Chunking with BERT

This project gives each word a BIO chunk tag (`B-NP`, `I-VP`, `B-PP`, and so on) using **DistilBERT**. The model is trained on clean CoNLL-2000 data and tested on sentences with **artificial misspellings**, so it has to handle noisy input it never saw during training.

```
Confidence/B-NP in/B-PP the/B-NP pound/I-NP is/B-VP widely/I-VP expected/I-VP ...
```

## Approach

Every change below can be switched on or off from the command line, so each one can be tested separately.

| Component | Baseline | Our solution |
|---|---|---|
| Noise handling | None | **Typo augmentation:** each word is misspelled with probability 0.15 (insert / substitute / drop / swap a letter in the middle of the word). New typos every epoch; the correct tags stay the same |
| Layers used | Last layer only | **Learned softmax-weighted mix of all 7 hidden states**, with a learned scale |
| Subword → word | First subword's prediction | **Mean of the word's subword vectors**, so there is one prediction per word |
| Head | Linear + softmax | **MLP** (Linear → GELU → Dropout → Linear) + **linear-chain CRF** |
| Optimization | One Adam, constant LR | AdamW with a separate learning rate for each part (encoder 5e-5, head 1e-3, CRF 1e-2), 10% warm-up + linear decay, gradient clipping |
| Batching | Padding included in the loss | Attention mask, padding left out of the loss, every sentence used each epoch |

The **CRF** learns scores for which tag can follow which, and it decodes the best tag sequence for the whole sentence with Viterbi. This stops impossible sequences like `B-NP → I-VP`.

## Results

| Model | Accuracy | Precision | Recall | **F1** |
|---|---|---|---|---|
| Baseline | 73.57 | 58.77 | 64.38 | 61.45 |
| + typo augmentation | 79.42 | 66.47 | 72.05 | 69.15 |
| **Final (MLP + CRF)** | **97.28** | **95.87** | **95.81** | **95.84** |

F1 by chunk type:

| Type | Baseline | + Typos | Final |
|---|---|---|---|
| NP | 60.50 | 68.27 | **96.76** |
| VP | 51.14 | 63.06 | **95.41** |
| PP | 85.43 | 87.83 | **98.02** |
| SBAR | 4.13 | 58.43 | **92.60** |
| ADVP | 0.00 | 66.47 | **84.58** |
| ADJP | 0.00 | 0.00 | **80.00** |
| PRT | 0.00 | 0.00 | **76.00** |
| CONJP | 0.00 | 0.00 | **66.67** |
| INTJ | 0.00 | 0.00 | **100.00** |

The baseline never predicted 5 of the 9 chunk types. The final model finds all of them, and its precision and recall are nearly equal.

## Files

| Path | Description |
|---|---|
| `answer/bertchunker.py` | Our solution |
| `answer/bertchunker.ipynb` | Report: method, comparisons, and error analysis |
| `answer/default.py` | Baseline model, used for comparison |
| `conlleval.py` | Chunk-level F1 scoring |
| `data/train.txt.gz` | Clean CoNLL-2000 training data |
| `data/input/` | Noisy dev and test inputs |
| `data/reference/dev.out` | Correct dev tags |

## Usage

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train (use -f to retrain even if data/chunker.pt exists)
python answer/bertchunker.py -f

# Try a different setup
python answer/bertchunker.py -f --head mlp --layers last --pool first --noise 0

# Predict and score
python answer/bertchunker.py -i data/input/dev.txt > dev.out
python conlleval.py -o dev.out
```

**Main options:** `--head {linear,mlp,crf,mlp-crf}` · `--layers {last,mix}` · `--pool {first,mean}` · `--noise` · `-e` epochs · `-b` batch size · `-r` encoder LR · `--head-lr` · `--crf-lr` · `--warmup` · `--seed`

> Model checkpoints (`data/chunker.pt`) are not stored in the repo. Train one with `-f`.

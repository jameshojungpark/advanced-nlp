# Context-Aware Spelling Correction

This project fixes a typo at a known position in a sentence. The typo is masked, and a masked language model suggests replacements. We then pick the guess that both looks like the typo and fits the sentence.

```
Input:  There is ooe problem with tee bread .   (typos at positions 2 and 5)
Output: There is one problem with the bread .
```

## Approach

1. Replace the typo with `[MASK]` and get the model's **top 300** guesses (the baseline used 20).
2. Give each guess a cost, and pick the guess with the lowest cost:

   ```
   cost = DamerauLevenshtein(typo, guess) − 0.1 × log P(guess | context)
   ```

   - **Damerau-Levenshtein distance** counts the inserted, deleted, substituted, and swapped letters, so `thier → their` costs 1.
   - **Log-probability penalty** makes guesses that don't fit the sentence cost more. With a weight of 0.1, spelling counts most, and the model mostly breaks ties between equally close guesses.
3. **Restore capitalization.** The model only returns lowercase words, so if the typo started with a capital letter, the answer does too.

```python
def select_correction(typo, predict):
    best = min(predict, key=lambda p: pylev.damerau_levenshtein(typo.lower(), p['token_str'])
                                      - 0.1 * math.log(p['score']))
    ...
```

## Results

| Version | How the guess is chosen | top_k | Dev accuracy |
|---|---|---|---|
| Baseline | The model's top guess | 20 | 0.23 |
| Attempt 1 | First guess with the same first letter as the typo | 20 | 0.42 |
| Attempt 2 | Smallest Levenshtein distance | 20 | 0.52 |
| Attempt 3 | Similarity scores + model probability | 300 | 0.68 |
| **Final** | **Damerau-Levenshtein + log-prob penalty + capitals** | **300** | **0.76** |

## Files

| Path | Description |
|---|---|
| `answer/spellchk.py` | Our solution |
| `answer/spellchk.ipynb` | Report: method, attempts, results, and error analysis |
| `data/input/` | Dev and test inputs (TSV: typo positions + sentence) |
| `data/reference/dev.out` | Correct dev output |

## Usage

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python3 answer/spellchk.py -i data/input/dev.tsv
python3 zipout.py                 # run on dev + test, write output/
python3 check.py                  # score dev output
```

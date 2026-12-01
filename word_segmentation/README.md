# Word Segmentation

This project splits strings with no spaces, like hashtags and URLs, into the most likely sequence of English words, using unigram counts from the Google n-gram corpus.

```
nowthatcherisdead  →  now thatcher is dead
30secondstoearth   →  30 seconds to earth
worstbossin5words  →  worst boss in 5 words
```

## Approach

The baseline segmenter gives every unknown word the same small probability, so it often returns one long unknown "word" instead of splitting it. We added a penalty that makes an unknown word less likely the longer it is:

```python
def avoid_long_words(word, N):
    return 10. / (N * 50 ** len(word))
```

Each extra letter makes the word 50 times less likely, so a series of known short words wins over one long unknown string.

## Results

| Penalty base | `top3favouritecomics` | `worstbossin5words` | Dev F-score |
|---|---|---|---|
| Baseline | top3favouritecomics | worstbossin5words | 0.82 |
| 5 | top3 favourite comics | worstbossin5words | 0.97 |
| 10 | to p3 favourite comics | worst bossin5 words | 1.0 |
| 20 | to p3 favourite comics | worst boss in 5 words | 1.0 |
| **50 (final)** | **top 3 favourite comics** | **worst boss in 5 words** | **1.0** |

Bases below 10 did worse. A larger penalty handled the hardest test cases correctly.

## Files

| Path | Description |
|---|---|
| `answer/ensegment.py` | Our solution |
| `answer/ensegment.ipynb` | Report: method, experiments, and analysis |
| `default.py` | Baseline segmenter provided with the course |
| `data/count_1w.txt` | Unigram counts from the Google n-gram corpus |
| `data/input/` | Dev and test inputs |
| `data/reference/dev.out` | Correct dev output |

## Usage

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python3 answer/ensegment.py -i data/input/dev.txt   # segment one file
python3 zipout.py                                   # run on dev + test, write output/
python3 check.py                                    # score dev output
```

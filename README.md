# TrustRec-HMM

Code of the paper *TrustRec-HMM: A Temporal Framework Based on a Hidden Markov Model for Trust Inference for Recommendation* 

## Requirements

Python 3.9 or later.

```
pip install -r requirements.txt
```

`trustrec_hmm.py` only needs NumPy, pandas, and SciPy. PyTorch is needed for the baselines.

## Data

| Dataset | Source | File |
|---|---|---|
| MovieLens-10M | https://grouplens.org/datasets/movielens/10m/ | `ml-10M100K/ratings.dat` |
| MovieLens-25M | https://grouplens.org/datasets/movielens/25m/ | `ml-25m/ratings.csv` |
| Goodreads (Comics & Graphic) | https://mengtingwan.github.io/data/goodreads.html | `goodreads_interactions_comics_graphic.json.gz` |

Put the files in `data/`. Goodreads is converted to a csv file first.



## Usage

One run of TrustRec-HMM on ML-10M (last two years, users with 100 to 1000 ratings):

```
python trustrec_hmm.py --ratings data/ml-10M100K/ratings.dat --format ml10m \
    --last-years 2 --min-ratings 100 --max-ratings 1000 \
    --classes 20 --half-life 1 --modes pop,full --out results/ml10m
```



Main options:

| Option | Default | |
|---|---|---|
| `--intervals` | 30 | number of training intervals T |
| `--half-life` | 1 | recency half-life H, in intervals |
| `--classes` | 20 | number of preference classes K |
| `--lam` | 0.7 | weight of the preference forecast |
| `--theta-c`, `--theta-p`, `--theta-rel` | 3.5, 4, 3 | candidate, profile and relevance thresholds |
| `--eta` | 1e-8 | time decay per second |
| `--eval-on validation` | | evaluates on the last 10% of the training ratings instead of the test set |
| `--neighbors static` | | static trust instead of the trust HMM |

Modes (`--modes`):

| Mode | |
|---|---|
| `full` | TrustRec-HMM |
| `pop` | most popular items |
| `nopref` | no preference model |
| `static_classes` | same classes without transitions |
| `shuffled` | preference HMM on the user's intervals in random order |
| `latest_group` | group of the user's latest item instead of the preference HMM |
| `hmmcf` | preference HMM alone (HMM-CF) |
| `static_classes_only` | static classes alone |
| `last_interval` | neighbors' ratings of the last interval only, no preference model |





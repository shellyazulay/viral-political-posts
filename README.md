# Predicting the Virality of Political Posts Using Lexical Features

Code and results for the article by **Shelly Lavian**, *Applied Research Seminar: Textual Analysis of Large Databases* (HIT, Prof. Jonathan Schler, 2026–2027).

## Research question
Does a textual (TF-IDF) representation of Israeli politicians' Facebook posts improve the prediction of viral posts (the top 5% in number of comments, calculated separately for each politician), beyond a baseline model of metadata and form features?

## Data
The data are **not** included in this repository. Download them from the ILElectionData repository:

1. Go to https://github.com/jschler/ILElectionData and download `dataset/posts/AllPosts201811_202003.csv.zip`.
2. Unzip it into `data/raw/AllPosts201811_202003.csv` (the file is only read, never changed).

Please cite: Schler, J., Bonchek-Dokow, E., Vainstein, T., Gotam, M., & Teplitsky, M. (2020). Profiling astroturfing Facebook users during three contiguous Israeli election periods. *2020 IEEE International Conference on Big Data*, 4331–4340. https://doi.org/10.1109/BigData50022.2020.9378207

## What the code does
| Step | Script | Output (article table) |
|---|---|---|
| Data audit: record count, dates, missing text, duplicates | `scripts/audit_data.py` | printed to the screen |
| Models 0–3: main split, time-based split, run without text cleaning | `scripts/run_experiments.py` | `results/results.json` (Tables 1–3) |
| Automatic error analysis | `scripts/error_analysis.py` | `results/error_analysis.json` (Table 5) |
| Alternative text representations (exploratory) | `scripts/improve.py` | `results/improve.json` (Table 3, last row) |
| Significance of the discriminative words (Fisher's exact test + Holm) | `scripts/word_significance.py` | `results/word_significance.json` (Table 4) |
| How often the combined model beats the baseline in the 1,000 resamples | `scripts/bootstrap_wins.py` | `results/bootstrap_wins.json` |
| Confidence intervals for the run without text cleaning | `scripts/noclean_diff.py` | `results/noclean_diff.json` (Section 5.3) |

Run the scripts in this order: `run_experiments.py` must run before the others.

## Design in short (article, Section 4)
- **Exclusions:** 585 posts whose text is the placeholder "No Text", and 570 posts from 3.3.2020 on (comment counts were not collected after election day) → 12,415 posts by 26 politicians.
- **Viral post:** number of comments above the politician's 95th percentile, computed on training posts only.
- **Main split:** random, 80% training / 20% test within each politician; posts with identical text are kept in the same set; the test set is used only once.
- **Models:** 0 = majority class; 1 = baseline (politician, hour, weekday, length in words, number of ! and ?); 2 = TF-IDF only; 3 = baseline + TF-IDF. Models 1–3 are logistic regression with a higher weight for the viral class.
- **Text cleaning:** links and punctuation removed; Hebrew acronyms (e.g., צה"ל) joined into one word; words in fewer than five training posts dropped.
- **Settings:** regularization strength (by mean PR-AUC) and decision threshold (by F1) are chosen with 5-fold cross-validation on the training data only; the 5% threshold and IDF are recomputed in every fold.
- **Uncertainty:** 95% confidence intervals from 1,000 bootstrap resamples of politicians.
- **Reproducibility:** fixed random seed (0), so a rerun gives the same split and the same numbers.

## Important: install the exact library versions
The numbers in the article are reproduced exactly only with these versions, which are pinned in `requirements.txt`:

| Library | Version |
|---|---|
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |

With other versions, the random train/test split and the cross-validation folds can come out differently, and then every number in the results changes (the conclusions were the same in a test with older versions, but the numbers were not). Always install with `pip install -r requirements.txt`. The code was tested with Python 3.12 and 3.14. The full list of packages in the environment used for the article is in `results/requirements.lock`.

## How to run on a computer
Python 3.12 or later is required.
```
pip install -r requirements.txt
python scripts/audit_data.py
python scripts/run_experiments.py
python scripts/error_analysis.py
python scripts/improve.py
python scripts/word_significance.py
python scripts/bootstrap_wins.py
python scripts/noclean_diff.py
```
`run_experiments.py` takes about 10–15 minutes on a laptop.

## How to run in Google Colab
1. Open https://colab.research.google.com → *New notebook*.
2. First cell (replace the address with this repository's address):
   ```
   !git clone https://github.com/USER/REPOSITORY.git
   %cd REPOSITORY
   !pip install -r requirements.txt
   ```
3. Second cell – download the data:
   ```
   !mkdir -p data/raw
   !wget -q -O data/raw/posts.zip https://github.com/jschler/ILElectionData/raw/main/dataset/posts/AllPosts201811_202003.csv.zip
   !unzip -o -q data/raw/posts.zip -d data/raw
   ```
4. Then one cell per script, for example `!python scripts/run_experiments.py`.

## Files
- `check_code.ipynb` – a Google Colab notebook that downloads the data, runs all the scripts, and checks that every number matches the article.
- `scripts/` – all the code.
- `results/` – the outputs used in the article; the experiment log (`experiment_log.csv`, every run, including those that did not improve the results); the frozen test-set post IDs (`frozen_test_ids.csv`); the exact library versions (`requirements.lock`).
- `requirements.txt` – the exact library versions needed to reproduce the article's numbers.

## Main results (test set: 2,483 posts, 5.5% viral)
| Model | F1 | PR-AUC |
|---|---|---|
| 0: majority class | 0.000 | 0.055 |
| 1: baseline | 0.119 | 0.067 |
| 2: TF-IDF only | 0.138 | 0.137 |
| 3: combined | 0.198 | 0.133 |

Difference in F1 between Model 3 and Model 1: 0.079 (95% CI 0.010 to 0.139). In the time-based split (training up to 31.12.2019, test 1.1.2020–2.3.2020) the difference is 0.012 (95% CI −0.057 to 0.074).

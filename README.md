# Imposter Syndrome Detector

A small NLP project that tries to detect imposter-syndrome-style self-doubt in Reddit posts, using rule-based labeling, TF-IDF features and logistic regression.

**This is a research baseline, not a diagnostic tool.** It cannot tell whether a person has imposter syndrome.

## What it does

1. **Collects** posts from r/impostersyndrome (positive-leaning) and four other subreddits (r/CasualConversation, r/careerguidance, r/college, r/jobs) as a contrast class, using the Reddit API (PRAW).
2. **Labels** each post with transparent, rule-based patterns (`label_posts.py`). A post is labeled 1 if the author expresses imposter-style self-doubt about themselves. The rules follow themes from the Clance Impostor Phenomenon Scale: feeling like a fraud, fear of being exposed, "not good enough", and attributing success to luck or discounting achievements. Surveys, news, and posts about other people are excluded.
3. **Trains** a TF-IDF (1-2 grams) + logistic regression classifier on the rule labels (`main_fixed.py`).
4. **Evaluates** on a separate set of 150 posts labeled by hand (with AI assistance), which is kept out of training.

## Results

Class 1 = imposter-style post.

| Evaluation | Precision | Recall | F1 |
|---|---|---|---|
| Internal 80/20 split (rule labels) | 0.75 | 0.77 | 0.76 |
| Hand-labeled test set (150 posts) | 0.80 | 0.75 | 0.78 |
| Hand-labeled, unambiguous labels only (118 posts) | 0.97 | 0.79 | 0.87 |
| Rule-based labeler alone, same 150 posts | 0.82 | 0.78 | 0.80 |

The model reproduces the rules about as well as it matches human judgement; it does not beat the rules. Most errors are on borderline posts (low self-esteem, general anxiety) where reasonable people disagree.

## Limitations

- **Weak labels.** Training labels come from keyword/phrase rules, so the model largely learns those patterns.
- **AI-assisted evaluation labels.** The 60-post review set and the 150-post test set were labeled with AI assistance, not by independent human annotators. The rules were tuned on the 60-post set only, not on the test set.
- **Small test set.** 150 posts with 65 positives; scores can move several points with a few changed predictions.
- **Test set is not representative.** About 43% of the test set is positive, versus roughly 22% of the training data and far less on a typical Reddit feed. Precision will be lower on natural data.
- **Source bias.** Data comes only from Reddit, and most positives come from r/impostersyndrome, so the model may partly recognize the community's style.
- **No clinical validity.** Posts express feelings; they are not diagnoses.

## Setup

```
pip install -r requirements.txt
```

Create a "script" app at https://www.reddit.com/prefs/apps and set these environment variables (never commit them):

```
REDDIT_CLIENT_ID
REDDIT_CLIENT_SECRET
REDDIT_USER_AGENT
REDDIT_USERNAME
REDDIT_PASSWORD
```

Run:

```
python main_fixed.py
```

The first run scrapes Reddit and writes `reddit_raw.csv`; later runs reuse it (delete it to re-scrape).

## Data and ethics

Reddit post text is **not** included in this repository. The scraped files (`reddit_raw.csv`, labeled CSVs and the test set) stay local because they contain personal posts, many about mental health. The final evaluation in `main_fixed.py` expects a local `test_manual.csv` (columns: `URL`, `Title`, `Selftext`, `true_label`, `my_confidence`); without it, remove the last evaluation block.

## Files

- `label_posts.py` - rule-based labeling
- `main_fixed.py` - data collection, labeling, training and evaluation
- `requirements.txt` - dependencies

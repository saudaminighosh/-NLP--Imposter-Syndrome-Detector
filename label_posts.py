"""
Rule-based (weak) labeling for imposter-syndrome posts.

Label 1 = the author expresses imposter-style self-doubt about THEMSELVES.
Label 0 = anything else (news/jokes about someone else, surveys/ads, neutral posts).

Rules follow the themes of the Clance Impostor Phenomenon Scale:
fear of being exposed, feeling like a fraud, attributing success to luck,
discounting achievements, feeling less capable than peers.
Matching is done on the RAW text (apostrophes kept), not the cleaned text.
"""
import re
import pandas as pd

THEMES = {
    "fraud_fake": [
        r"\b(imposter|impostor|fraud|fake|phony)\b",
        r"\bfak(e|ing) (it|my|being|have|having)\b",
        r"\b(fool(ed|ing)|trick(ed|ing)) (everyone|them|people|my)\b",
    ],
    "fear_exposed": [
        r"\b(found|figure[sd]?|find) (me )?out\b",
        r"\bexposed\b",
        r"\b(realize|realise|notice|see) (that )?i('m| am) (not|a)\b",
        r"\bgo(ing)? (completely )?blank\b",
    ],
    "not_good_enough": [
        r"\bnot (good|smart|talented|qualified|capable|skilled) enough\b",
        r"\bdon'?t (deserve|belong)\b",
        r"\b(feel|am|i'?m|feeling) (so |really |very |just )?(stupid|dumb|inadequate|incompetent|worthless|a loser)\b",
        r"\bnot as (good|smart|capable) as\b",
        r"\b(everyone|everybody|others?) (else )?(is|are|seems?) (so much )?(smarter|better|more capable|ahead)\b",
        r"\bi'?m (stupid|dumb)\b",
        r"\bhow (dumb|stupid|inadequate) i feel\b",
        r"\bfeel(ing)? (so |really |very )?(dumb|stupid)\b",
        r"\bfeel adequate\b",
    ],
    "luck_discount": [
        r"\b(just|pure|only) (luck|lucky)\b",
        r"\bgot lucky\b",
        r"\bfluke\b",
        r"\bdon'?t (know )?how i (even )?(got|survived|made it)\b",
        r"\binternali[sz]e (my |the |your )?(success|achievements?|accomplishments?)\b",
        r"\b(can'?t|cannot|couldn'?t|fail to) (internalize|accept|own) (my )?(success|achievement|accomplishment)s?\b",
        r"\bdon'?t (deserve|earn(ed)?) (it|this|my)\b",
    ],
}

FIRST_PERSON = re.compile(r"\b(i|i'm|i’m|i've|i’ve|my|me|myself)\b")

# Posts that are not a personal imposter experience
EXCLUDE = [
    r"\b(survey|dissertation|participants?|questionnaire|study)\b.*\b(participate|participants|fill out|interested)\b",
    r"\bfill out the survey\b",
    r"^\[(removed|deleted)\]$",
]

def normalise(s: str) -> str:
    return str(s).replace("’", "'").lower()

def score_post(title: str, body: str) -> dict:
    text = normalise(f"{title}. {body}")
    hits = {t: any(re.search(p, text) for p in pats) for t, pats in THEMES.items()}
    n_themes = sum(hits.values())
    excluded = any(re.search(p, text, flags=re.S) for p in EXCLUDE)
    first_person = len(FIRST_PERSON.findall(text)) >= 3
    long_enough = len(text.split()) >= 25

    if excluded or not long_enough or not first_person:
        label, confidence = 0, "high" if excluded else "medium"
    elif n_themes >= 2:
        label, confidence = 1, "high"
    elif n_themes == 1:
        label, confidence = 1, "low"       # single theme -> check by hand
    else:
        label, confidence = 0, "medium"
    return {"label": label, "label_confidence": confidence,
            "themes_matched": ",".join(t for t, h in hits.items() if h)}

def label_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    res = df.apply(lambda r: pd.Series(score_post(r["Title"], r["Selftext"])), axis=1)
    return pd.concat([df.drop(columns=[c for c in res.columns if c in df], errors="ignore"), res], axis=1)

if __name__ == "__main__":
    df = pd.read_csv("reddit_posts.csv").dropna(subset=["Selftext"])
    out = label_dataframe(df)
    out.to_csv("reddit_posts_labeled.csv", index=False, encoding="utf-8")
    print(out[["Title", "label", "label_confidence", "themes_matched"]].to_string())
    print(out["label"].value_counts())

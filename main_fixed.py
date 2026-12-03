import os, re
import pandas as pd
import praw
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from label_posts import label_dataframe

# ---------- 1. Collect ----------
# Credentials from environment variables (never hard-code them)
reddit = praw.Reddit(
    client_id=os.getenv("REDDIT_CLIENT_ID"),
    client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
    user_agent=os.getenv("REDDIT_USER_AGENT"),
    username=os.getenv("REDDIT_USERNAME"),
    password=os.getenv("REDDIT_PASSWORD"),
)

def fetch(sub, limit):
    rows = []
    s = reddit.subreddit(sub)
    for listing in (s.hot, s.top, s.new):          # different listings -> more posts
        for p in listing(limit=limit):
            rows.append({"Title": p.title, "Score": p.score, "URL": p.url,
                         "Selftext": p.selftext, "subreddit": sub})
    return rows

if not os.path.exists("reddit_raw.csv"):
    rows = fetch("impostersyndrome", 400)
    # Contrast class: posts from OTHER subreddits about similar life areas,
    # otherwise there are almost no genuine negatives to learn from.
    for sub in ["CasualConversation", "careerguidance", "college", "jobs"]:
        rows += fetch(sub, 150)
    pd.DataFrame(rows).drop_duplicates("URL").to_csv("reddit_raw.csv", index=False, encoding="utf-8")

# ---------- 2. Label (on RAW text) ----------
df = pd.read_csv("reddit_raw.csv")
df = df[df["Selftext"].notna() & ~df["Selftext"].isin(["[removed]", "[deleted]"])]
df = label_dataframe(df)
df.to_csv("reddit_posts_labeled.csv", index=False, encoding="utf-8")   # review this file by hand!

# ---------- 3. Clean (only for the model, labels untouched) ----------
def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    return re.sub(r"[^a-z\s]", "", t)

df["clean_text"] = (df["Title"].fillna("") + " " + df["Selftext"]).apply(clean_text)

# Only train on confident labels; keep low-confidence ones for manual review
train_df = df[df["label_confidence"] != "low"]
print(train_df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    train_df["clean_text"], train_df["label"],
    test_size=0.2, random_state=42, stratify=train_df["label"])

vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(vec.fit_transform(X_train), y_train)
print(classification_report(y_test, clf.predict(vec.transform(X_test))))

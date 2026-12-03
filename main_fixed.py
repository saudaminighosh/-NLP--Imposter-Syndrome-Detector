import os, re
import pandas as pd
import praw
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from label_posts import label_dataframe

# ---------- 1. Collect ----------
if not os.path.exists("reddit_raw.csv"):
    import praw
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
        for listing in (s.hot, s.top, s.new):
            for p in listing(limit=limit):
                rows.append({"Title": p.title, "Score": p.score, "URL": p.url,
                             "Selftext": p.selftext, "subreddit": sub})
        return rows

    rows = fetch("impostersyndrome", 400)
    for sub in ["CasualConversation", "careerguidance", "college", "jobs"]:
        rows += fetch(sub, 150)
    pd.DataFrame(rows).drop_duplicates("URL").to_csv("reddit_raw.csv", index=False, encoding="utf-8")

# ---------- 2. Label (on RAW text) ----------
df = pd.read_csv("reddit_raw.csv")
df = df[df["Selftext"].notna() & ~df["Selftext"].isin(["[removed]", "[deleted]"])]
df = df.drop_duplicates(subset=["Title", "Selftext"])   # crossposts would leak between train and test
df = label_dataframe(df)
df.to_csv("reddit_posts_labeled.csv", index=False, encoding="utf-8")   # review this file by hand!

# ---------- 3. Clean (only for the model, labels untouched) ----------
def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    return re.sub(r"[^a-z\s]", "", t)

df["clean_text"] = (df["Title"].fillna("") + " " + df["Selftext"]).apply(clean_text)

# "medium" labels (single theme match) are the ones to spot-check by hand
train_df = df.copy()
manual = pd.read_csv("test_manual.csv")
train_df = train_df[~train_df["URL"].isin(manual["URL"]) & ~train_df["Title"].isin(manual["Title"])]
print(train_df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    train_df["clean_text"], train_df["label"],
    test_size=0.2, random_state=42, stratify=train_df["label"])

vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(vec.fit_transform(X_train), y_train)
print(classification_report(y_test, clf.predict(vec.transform(X_test))))

manual["clean_text"] = (manual["Title"].fillna("") + " " + manual["Selftext"].fillna("")).apply(clean_text)
pred = clf.predict(vec.transform(manual["clean_text"]))
print("--- Hand-labeled test set (all 150) ---")
print(classification_report(manual["true_label"], pred))

clear = manual["my_confidence"] == "clear"
print("--- Only clear labels ---")
print(classification_report(manual.loc[clear, "true_label"], pred[clear]))
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib


# 1. Load dataset with robust encoding/fallbacks
csv_path = "emotions.csv"

def load_dataset(csv_path: str) -> pd.DataFrame:
    # Fast path: already has text/label columns
    try:
        return pd.read_csv(csv_path, usecols=["text", "label"])
    except Exception:
        pass

    # Try common encodings with text/label present
    for enc in ["utf-8-sig", "cp1252", "ISO-8859-1", "latin1"]:
        try:
            return pd.read_csv(
                csv_path,
                encoding=enc,
                usecols=["text", "label"],
                on_bad_lines="skip",
            )
        except Exception:
            continue

    # Fallback: Sentiment140-style CSV (no header, 6 columns)
    # Columns: polarity, id, date, query, user, text
    names = ["polarity", "id", "date", "query", "user", "text"]
    df_raw = pd.read_csv(
        csv_path,
        header=None,
        names=names,
        encoding="latin1",
        on_bad_lines="skip",
    )
    # Map numeric polarity to string labels
    polarity_map = {0: "negative", 2: "neutral", 4: "positive"}
    df_raw["label"] = df_raw["polarity"].map(polarity_map).fillna("unknown")
    return df_raw[["text", "label"]]

df = load_dataset(csv_path)

print(df.head())

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# Clean and optionally sample for faster training
df = df.dropna(subset=["text", "label"]).query("label != 'unknown'")

max_rows = 200000
if len(df) > max_rows:
    df = df.sample(n=max_rows, random_state=42)

# 3. Build pipeline (TF-IDF + Logistic Regression)
vectorizer = TfidfVectorizer(max_features=50000, min_df=2, ngram_range=(1, 1))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# 4. Evaluate
preds = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, preds))

# 5. Save model + vectorizer
joblib.dump(model, "emotion_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("✅ Model trained & saved!")

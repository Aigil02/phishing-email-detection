from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "emails.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
SUSPICIOUS = ["urgent", "verify", "password", "otp", "suspended", "blocked",
              "claim", "prize", "refund", "click", "immediately", "account", "bank"]

def extract_features(text):
    text = str(text)
    urls = re.findall(r"https?://\S+|www\.\S+", text, flags=re.I)
    lower = text.lower()
    return {
        "url_count": len(urls),
        "has_url": int(bool(urls)),
        "suspicious_keyword_count": sum(lower.count(word) for word in SUSPICIOUS),
        "has_urgent_language": int(any(w in lower for w in ["urgent", "immediately", "final warning", "act now"])),
        "has_credential_request": int(any(w in lower for w in ["password", "otp", "pin", "bank details"])),
    }

class CombinedFeatures(BaseEstimator, TransformerMixin):
    """Adds readable feature tokens to the email text before TF-IDF."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        output = []
        for value in X:
            text = str(value)
            f = extract_features(text)
            tokens = [
                f"url_count_{min(f['url_count'], 5)}",
                f"suspicious_count_{min(f['suspicious_keyword_count'], 10)}",
                f"urgent_{f['has_urgent_language']}",
                f"credential_request_{f['has_credential_request']}",
            ]
            output.append(text + " " + " ".join(tokens))
        return output

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH).dropna(subset=["email_text", "label"])
    if not {"email_text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain email_text and label columns.")
    X = df["email_text"].astype(str)
    y = df["label"].astype(str)
    if set(y.unique()) != {"Safe", "Phishing"}:
        raise ValueError("Labels must be exactly 'Safe' and 'Phishing'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("features", CombinedFeatures()),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"Test accuracy: {accuracy:.2%}")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; order: Phishing, Safe):")
    labels = ["Phishing", "Safe"]
    cm = confusion_matrix(y_test, predictions, labels=labels)
    print(cm)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(ROOT / "confusion_matrix.png", dpi=160)
    print(f"\\nSaved model: {MODEL_PATH}")
    print(f"Saved confusion matrix: {ROOT / 'confusion_matrix.png'}")

if __name__ == "__main__":
    main()

import pandas as pd
import string
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

# ---------- SPAM KEYWORDS ----------
spam_keywords = [
    "free", "win", "winner", "prize", "money",
    "cash", "offer", "urgent", "click", "buy",
    "lottery", "gift", "congratulations"
]

# ---------- CLEAN TEXT ----------
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ---------- LOAD DATA ----------
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df['clean'] = df['message'].apply(clean_text)

# ---------- VECTORIZER ----------
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
X = vectorizer.fit_transform(df['clean'])
y = df['label']

# ---------- TRAIN ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

print("\nModel trained successfully!\n")

# ---------- PREDICT ----------
def predict_spam(text):
    cleaned = clean_text(text)

    # 🔥 Rule-based check (IMPORTANT FIX)
    for word in spam_keywords:
        if word in cleaned:
            return "Spam"

    # ML prediction
    vector = vectorizer.transform([cleaned])
    result = model.predict(vector)

    return "Spam" if result[0] == 1 else "Ham"

# ---------- USER INPUT ----------
while True:
    msg = input("Enter message (type 'exit' to stop): ")

    if msg.lower() == 'exit':
        break

    print("Prediction:", predict_spam(msg))
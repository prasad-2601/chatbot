from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

X = ["admission process", "fee details", "college timing", "contact info"]
y = ["admission", "fees", "timings", "contact"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vec, y)

def predict_intent(text):
    return model.predict(vectorizer.transform([text]))[0]

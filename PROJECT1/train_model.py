import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Training data
texts = [
    "how to get admission", "apply for college", "admission process",
    "fee structure", "college fees", "tuition cost",
    "college timing", "working hours", "college schedule",
    "contact number", "email address", "how to reach college"
]

labels = [
    "admission", "admission", "admission",
    "fees", "fees", "fees",
    "timings", "timings", "timings",
    "contact", "contact", "contact"
]

# TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Logistic Regression
model = LogisticRegression()
model.fit(X, labels)

# Save model
pickle.dump(model, open("intent_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved successfully")

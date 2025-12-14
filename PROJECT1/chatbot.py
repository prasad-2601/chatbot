import pickle
import numpy as np

model = pickle.load(open("intent_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

CONFIDENCE_THRESHOLD = 0.35

intents = {
    "admission": {
        "keywords": ["admission", "apply", "join", "enroll"],
        "label": "Admission Information",
        "message": "Admissions are open from June. Eligibility and application details are below.",
        "link": "https://www.examplecollege.edu/admissions"
    },
    "fees": {
        "keywords": ["fee", "fees", "cost", "tuition"],
        "label": "Fee Details",
        "message": "The annual fee for B.Tech is ₹75,000. Full fee structure is available below.",
        "link": "https://www.examplecollege.edu/fees"
    },
    "timings": {
        "keywords": ["timing", "time", "hours", "schedule"],
        "label": "College Timings",
        "message": "College timings are from 9 AM to 4 PM. Schedule details are below.",
        "link": "https://www.examplecollege.edu/timings"
    },
    "contact": {
        "keywords": ["contact", "phone", "email", "reach"],
        "label": "Contact Information",
        "message": "You can contact the college using the details below.",
        "link": "https://www.examplecollege.edu/contact"
    }
}

def get_response(user_input):
    text = user_input.lower().strip()

    # Greeting → show OPTIONS
    if any(greet in text for greet in ["hi", "hello", "hey"]):
        return {
            "type": "options",
            "message": "Hello! Please choose an option or type your question:",
            "options": [
                {"label": intents[key]["label"], "value": key}
                for key in intents
            ]
        }

    # If option button clicked
    if text in intents:
        intent = intents[text]
        return {
            "type": "link",
            "message": intent["message"],
            "url": intent["link"]
        }

    # ML-based intent detection
    X = vectorizer.transform([text])
    probs = model.predict_proba(X)[0]
    max_prob = np.max(probs)
    intent_key = model.classes_[np.argmax(probs)]

    if max_prob >= CONFIDENCE_THRESHOLD:
        intent = intents[intent_key]
        return {
            "type": "link",
            "message": intent["message"],
            "url": intent["link"]
        }

    # Keyword fallback
    for key, intent in intents.items():
        if any(word in text for word in intent["keywords"]):
            return {
                "type": "link",
                "message": intent["message"],
                "url": intent["link"]
            }

    # Final fallback
    return {
        "type": "text",
        "message": "Sorry, I couldn’t understand that. Please choose an option or ask about admissions, fees, timings, or contact."
    }

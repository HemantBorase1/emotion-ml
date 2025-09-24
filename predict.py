import joblib
import random

# Load saved model + vectorizer
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Simple rule-based suggestions per emotion label
SUGGESTIONS = {
    "positive": [
        "Great! Keep doing what works—maybe share your good news with a friend.",
        "Channel this energy into a task you enjoy or a short workout.",
        "Write down what's going well to reinforce the habit."
    ],
    "neutral": [
        "Try a 5‑minute break or a short walk to reset your focus.",
        "Set a tiny goal for the next 10 minutes to build momentum.",
        "Check in with yourself: water, posture, and a quick stretch."
    ],
    "negative": [
        "Take 5 deep breaths—inhale 4s, hold 4s, exhale 6s.",
        "Write down what's bothering you and one small next step.",
        "Reach out to someone you trust or do a brief mindfulness exercise."
    ]
}

def get_suggestion(label: str) -> str:
    options = SUGGESTIONS.get(label, ["Consider a short break and a quick check‑in with yourself."])
    return random.choice(options)

while True:
    text = input("Enter your thought (or 'quit'): ")
    if text.lower() == "quit":
        break
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    print("👉 Predicted emotion:", pred)
    print("💡 Suggestion:", get_suggestion(pred))

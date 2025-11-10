import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("spam.csv")

df.dropna(inplace=True)

X = df['message']
y = df['label']


vectorizer = TfidfVectorizer(stop_words='english')
X_vectors = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectors, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

def predict_message(message):
    msg_vector = vectorizer.transform([message])
    prediction = model.predict(msg_vector)[0]
    print(f"\nMessage: '{message}'")
    print(f"Prediction: {prediction.upper()}")


predict_message("Congratulations! You've won a free iPhone!")
predict_message("Hey, are you coming to the meeting?")

# Fake News Detection without CSV

# Step 1: Import Libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 2: Sample Dataset (Hardcoded)
# 'text' = news content, 'label' = 0 for FAKE, 1 for REAL
data = [
    ("The government announces new healthcare policy today.", 1),
    ("Breaking: Celebrity found alive on Mars!", 0),
    ("Scientists discover cure for common cold.", 1),
    ("Aliens are controlling the world secretly.", 0),
    ("New technology will double smartphone battery life.", 1),
    ("Vaccine contains microchips to track people.", 0),
    ("Stock market hits record high due to tech boom.", 1),
    ("Moon landing was staged in Hollywood.", 0),
    ("Education reforms announced by the ministry.", 1),
    ("Eating chocolate can make you invisible.", 0)
]

# Separate texts and labels
texts, labels = zip(*data)

# Step 3: Split Data
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)

# Step 4: Feature Extraction using TF-IDF
tfidf = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Step 5: Train Model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Step 6: Evaluate Model
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 7: Predict New News
def predict_news(news_text):
    vectorized_text = tfidf.transform([news_text])
    prediction = model.predict(vectorized_text)[0]
    return "REAL" if prediction == 1 else "FAKE"

# Example usage
sample_news = "Aliens have secretly landed on Earth."
print("Prediction:", predict_news(sample_news))
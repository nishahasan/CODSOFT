import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# -----------------------------------
# Load Dataset
# -----------------------------------

train_file = "train_data.txt"

# Read training data
data = []

with open(train_file, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.strip().split(" ::: ")

        if len(parts) >= 4:
            movie_id = parts[0]
            title = parts[1]
            genre = parts[2]
            description = parts[3]

            data.append([title, genre, description])

# Create DataFrame
df = pd.DataFrame(data, columns=["title", "genre", "description"])

print("Dataset Loaded Successfully")
print(df.head())

# -----------------------------------
# Features and Labels
# -----------------------------------

X = df["description"]
y = df["genre"]

# -----------------------------------
# Split Dataset
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Build ML Pipeline
# -----------------------------------

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# -----------------------------------
# Train Model
# -----------------------------------

print("\nTraining Model...")
model.fit(X_train, y_train)

# -----------------------------------
# Predictions
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# Evaluation
# -----------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------------
# Test Custom Input
# -----------------------------------

sample = [
    "A group of friends fight zombies after a virus outbreak in the city."
]

prediction = model.predict(sample)

print("\nPredicted Genre:", prediction[0])
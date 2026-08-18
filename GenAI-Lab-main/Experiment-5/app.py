from transformers import pipeline

# ---------------------------------------
# Sentiment Analysis
# ---------------------------------------

sentiment_analyzer = pipeline("sentiment-analysis")

reviews = [
    "The new smartphone has an amazing camera and battery life!",
    "The delivery was late and the packaging was damaged."
]

print("=" * 60)
print("SENTIMENT ANALYSIS")
print("=" * 60)

for review in reviews:
    result = sentiment_analyzer(review)[0]

    print(f"\nReview : {review}")
    print(f"Sentiment : {result['label']}")
    print(f"Confidence : {round(result['score'],3)}")

# ---------------------------------------
# Zero-Shot Document Classification
# ---------------------------------------

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

document = "The central bank raised interest rates to control rising inflation."

candidate_labels = [
    "Politics",
    "Economy",
    "Sports",
    "Technology"
]

classification = classifier(
    document,
    candidate_labels
)

print("\n" + "=" * 60)
print("ZERO-SHOT DOCUMENT CLASSIFICATION")
print("=" * 60)

print("\nDocument:")
print(document)

print("\nPredicted Categories:\n")

for label, score in zip(
    classification["labels"],
    classification["scores"]
):
    print(f"{label:<12} : {round(score,3)}")
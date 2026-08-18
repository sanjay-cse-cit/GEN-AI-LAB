from transformers import pipeline

# Load GPT-2 model
generator = pipeline("text-generation", model="gpt2")

# ----------------------------
# Zero-shot Prompt
# ----------------------------
zero_shot_prompt = (
    "Classify the sentiment of this review as Positive or Negative:\n"
    "Review: 'The product quality is excellent!'\n"
    "Sentiment:"
)

# ----------------------------
# Few-shot Prompt
# ----------------------------
few_shot_prompt = """
Review: 'I loved this movie, it was fantastic.'
Sentiment: Positive

Review: 'The service was slow and disappointing.'
Sentiment: Negative

Review: 'The product quality is excellent!'
Sentiment:
"""

# ----------------------------
# Chain-of-Thought Prompt
# ----------------------------
cot_prompt = """
Q: A shop had 15 apples. It sold 6 and then received 10 more. How many apples now?
A: Let's think step by step.
15 - 6 = 9
9 + 10 = 19
Answer: 19

Q: A library had 120 books. It lent out 45 and bought 30 new books. How many books now?
A: Let's think step by step.
"""

prompts = [
    ("Zero-shot", zero_shot_prompt),
    ("Few-shot", few_shot_prompt),
    ("Chain-of-Thought", cot_prompt),
]

for name, prompt in prompts:
    output = generator(
        prompt,
        max_length=120,
        num_return_sequences=1,
        do_sample=False
    )

    print("=" * 50)
    print(name)
    print("=" * 50)
    print(output[0]["generated_text"])
    print()
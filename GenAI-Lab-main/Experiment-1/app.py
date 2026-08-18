from transformers import pipeline, set_seed

# Load the GPT-2 model
generator = pipeline(
    "text-generation",
    model="gpt2"
)

# Set random seed
set_seed(42)

# Input prompt
prompt = "Artificial Intelligence will transform the future of"

# Generate text
outputs = generator(
    prompt,
    max_length=60,
    num_return_sequences=2,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    do_sample=True
)

# Print the generated text
for i, output in enumerate(outputs, start=1):
    print(f"\nGenerated Text {i}")
    print("-" * 40)
    print(output["generated_text"])
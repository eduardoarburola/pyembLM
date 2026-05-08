import torch
from transformers import pipeline

print("🔄 Loading TinyLlama (fast, reliable)...")

generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    dtype="auto",
    device_map="auto"
)

print("✅ Model loaded! Ask me anything (type 'exit' to quit).\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    response = generator(
        user_input,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    generated_text = response[0]['generated_text']
    reply = generated_text[len(user_input):].strip()
    print(f"AI: {reply}\n")

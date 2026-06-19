from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-small"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

print("Model loaded successfully!")

test_prompts = [
    "make login api",
    "create ecommerce website",
    "react dashboard",
    "python auth system",
    "node api",
    "mongodb schema"
]

for user_prompt in test_prompts:

    prompt = f"""
    Convert this vague coding request into a professional software engineering prompt:
    {user_prompt}
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("=" * 50)
    print("INPUT:", user_prompt)
    print("OUTPUT:", result)
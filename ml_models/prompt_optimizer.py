"""
prompt_optimizer.py

Purpose:
    Load the fine-tuned FLAN-T5 model and generate
    optimized prompts from user input.
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class PromptOptimizer:
    """Prompt optimization using a fine-tuned FLAN-T5 model."""

    def __init__(self, model_path: str):

        print("Loading model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

        print("Model loaded successfully!")

    def optimize_prompt(
        self,
        prompt: str,
        max_length: int = 128
    ) -> str:
        """
        Generate an optimized prompt.

        Parameters
        ----------
        prompt : str
            User's original prompt.

        max_length : int
            Maximum generated token length.

        Returns
        -------
        str
            Optimized prompt.
        """

        # Format input exactly as the model saw during training
        input_text = f"Improve this coding prompt: {prompt}"

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=64
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_length,
            num_beams=4,
            early_stopping=True
        )

        optimized_prompt = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return optimized_prompt


if __name__ == "__main__":

    MODEL_PATH = "ml_models/trained_models/flan_t5_prompt_optimizer"

    optimizer = PromptOptimizer(MODEL_PATH)

    while True:

        prompt = input("\nEnter Prompt (type 'exit' to quit): ")

        if prompt.lower() == "exit":
            break

        result = optimizer.optimize_prompt(prompt)

        print("\nOptimized Prompt:\n")
        print(result)
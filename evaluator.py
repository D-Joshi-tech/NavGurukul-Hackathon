import ollama
import json

def evaluate_answer(question: str, answer: str) -> dict:
    """
    Evaluates a single candidate answer.
    Returns a JSON-like dictionary with scores and feedback.
    """
    prompt = f"""
Question: {question}
Answer: {answer}

Evaluate on:
- Technical depth (0-10)
- Clarity of explanation (0-10)
- Originality (0-10)
- Understanding of implementation (0-10)

Give short feedback.
Return JSON only.
"""
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        # Convert the response to dictionary (JSON)
        return json.loads(response["message"]["content"])
    except:
        # If LLM doesn't return proper JSON, return raw text
        return {"feedback": response["message"]["content"]}

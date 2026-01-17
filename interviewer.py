import ollama

def ask_next_question(context: str, conversation: str) -> str:
    prompt = f"""
You are an AI technical interviewer.

Project context:
{context}

Conversation so far:
{conversation}

Ask ONE clear, technical interview question.
Avoid repetition.
"""
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

import os
import streamlit as st
from dotenv import load_dotenv

try:
    import groq
except ImportError:
    raise ImportError("Install groq SDK with: pip install groq")

# Load environment variables from .env
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable not set.")


@st.cache_resource(show_spinner=False)
def get_groq_client():
    return groq.Client(api_key=GROQ_API_KEY)


def answer_question(document: str, question: str) -> str:
    client = get_groq_client()

    system_prompt = (
        "You are a helpful assistant. Use ONLY information from the given document to answer the question. "
        "If the answer is not found, say 'Sorry, the answer is not found in the document.'"
    )
    user_prompt = f"Document:\n{document}\n\nQuestion: {question}\nAnswer:"

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # replace with your available model
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=200,
            temperature=0.0,
            stream=False,
            stop=None,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        # Optionally log exception e here
        return "Sorry, there was an error generating the answer."

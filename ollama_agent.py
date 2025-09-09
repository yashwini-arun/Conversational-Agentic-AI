import requests

def query_ollama(prompt: str, model="llama3") -> str:
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60
        )
        response.raise_for_status()
        return response.json()["response"]
    except Exception as e:
        print(f"[Ollama Error] {e}")
        return "Sorry, I couldn't think of a good answer."




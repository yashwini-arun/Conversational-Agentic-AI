from faster_whisper import WhisperModel
model = WhisperModel("small.en")

def transcribe_audio(audio_path: str) -> str:
    segments, _ = model.transcribe(audio_path)
    return " ".join(segment.text for segment in segments)

# === helper function in whisper_module.py or tools.py
def sanitize_transcript(text, last_ai_reply=None):
    # Strip whitespace
    text = text.strip()

    # Optional: remove repeated lines or common AI starter phrases
    if last_ai_reply and last_ai_reply in text:
        text = text.replace(last_ai_reply, "")

    # Remove long responses masquerading as questions
    if len(text.split()) > 100:
        text = "Sorry, could you repeat that in a shorter form?"

    return text.strip()


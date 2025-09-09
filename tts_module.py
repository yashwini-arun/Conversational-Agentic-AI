from TTS.api import TTS
import threading
import queue
import os
import sounddevice as sd
import soundfile as sf
import traceback
import re
import inflect



p = inflect.engine()
# Load multi-speaker model once
# tts = TTS("tts_models/multilingual/multi-dataset/your_tts", gpu=False)
tts = TTS("tts_models/multilingual/multi-dataset/your_tts")
tts.to("cpu")
available_voices = list(set([v.strip() for v in tts.speakers]))  # Clean names

OUTPUT_FILE = "output.wav"
tts_queue = queue.Queue()
tts_thread = None
stop_flag = threading.Event()

voice_language_map = {
    "female-en-5": "en",
    "male-en-2": "en",
    "female-pt-4": "pt",
    "male-pt-3": "pt"
}

def sanitize_for_tts(text: str) -> str:
    def convert_number(match):
        return p.number_to_words(match.group())
    return re.sub(r'\d+', convert_number, text)

def speak(text: str, voice_idx=None, language="en"):
    if voice_idx is None:
        voice_idx = available_voices[0]  # Default
    elif isinstance(voice_idx, int):
        voice_idx = available_voices[voice_idx % len(available_voices)]

    tts_queue.put((text, voice_idx, language))
    global tts_thread
    if tts_thread is None or not tts_thread.is_alive():
        tts_thread = threading.Thread(target=tts_worker, daemon=True)
        tts_thread.start()

def stop_tts():
    stop_flag.set()
    with tts_queue.mutex:
        tts_queue.queue.clear()
    print("TTS stopped")

def tts_worker():
    while not stop_flag.is_set():
        try:
            item = tts_queue.get(timeout=1)
            if item is None:
                break

            text, voice, lang = item

            if not text.strip():
                continue

            sanitized_text = sanitize_for_tts(text)

            print(f"🗣️ Speaking with voice: {voice}, language: {lang}")
            tts.tts_to_file(text=sanitized_text, speaker=voice, language=lang, file_path=OUTPUT_FILE)

            data, samplerate = sf.read(OUTPUT_FILE)
            sd.play(data, samplerate)
            sd.wait()

        except queue.Empty:
            continue
        except Exception as e:
            print("TTS error:", e)
            traceback.print_exc()

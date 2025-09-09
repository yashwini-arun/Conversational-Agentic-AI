from langgraph.graph import StateGraph, END
from ollama_agent import query_ollama
from whisper_module import transcribe_audio
from typing import List, Optional, Dict, TypedDict
from tts_module import speak, stop_tts, voice_language_map
import os
import sounddevice as sd
import numpy as np
import queue
import time
from scipy.io.wavfile import write
import json
from tools import search_duckduckgo, scrape_webpage
import threading
import signal
import sys
import webrtcvad
import pyaudio
from datetime import datetime

# ---------------- GLOBALS ----------------
mic_active = True
MEMORY_FILE = "memory.jsonl"

THRESHOLD = 1000
SILENCE_DURATION = 1.0
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5
CHANNELS = 1

vad = webrtcvad.Vad(3)
audio_queue = queue.Queue()
recording = []
is_speaking = False
silence_start = None
interrupt_detected = False
last_ai_reply = ""

# ---------------- MEMORY ----------------
def save_to_memory(user_text: str, ai_reply: str):
    entry = {"user": user_text, "ai": ai_reply}
    with open(MEMORY_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

def load_recent_memory(limit=3):
    try:
        with open(MEMORY_FILE, "r") as f:
            lines = f.readlines()
            return [json.loads(l) for l in lines[-limit:]]
    except FileNotFoundError:
        return []

# ---------------- AUDIO INTERRUPT ----------------
def monitor_audio_for_interrupt():
    global interrupt_detected
    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=320)
    while is_speaking:
        audio_data = stream.read(320, exception_on_overflow=False)
        if vad.is_speech(audio_data, 16000):
            interrupt_detected = True
            break
    stream.stop_stream()
    stream.close()
    pa.terminate()

def speak_with_interrupt(text, voice_idx="female-en-5", language="en"):
    global is_speaking, interrupt_detected, mic_active
    is_speaking = True
    interrupt_detected = False
    mic_active = False

    interrupt_thread = threading.Thread(target=monitor_audio_for_interrupt, daemon=True)
    interrupt_thread.start()

    try:
        speak(text, voice_idx=voice_idx, language=language)
    finally:
        if interrupt_detected:
            stop_tts()
            print("🔇 Interrupted by user voice")
        silence_start = None
        is_speaking = False
        mic_active = True

# ---------------- LANGGRAPH ----------------
class Agentstate(TypedDict):
    audio_path: str
    transcript: str
    reply: str
    model_context: Optional[List[Dict]]
    memory: Optional[List[Dict]]

def get_langgraph_flow():
    def transcriber_node(state: Agentstate) -> dict:
        audio_path = state["audio_path"]
        transcript = transcribe_audio(audio_path)
        print(f"[user said] {transcript}")
        return {"transcript": transcript}

    def tool_node(state: Agentstate) -> dict:
        """Always enrich query with real-time system/web data"""
        user_text = state["transcript"].lower()

        # Handle date/time
        if "date" in user_text or "time" in user_text:
            now = datetime.now().strftime("%A, %d %B %Y, %H:%M:%S")
            print(f"🕒 Real-time datetime used: {now}")
            return {
                "transcript": f"{state['transcript']}\n\n[Real-time Info]: {now}",
                "model_context": [
                    {
                        "source": "system",
                        "tool": "datetime",
                        "url": None,
                        "confidence": "high",
                        "snippet": now,
                        "timestamp": time.time(),
                    }
                ],
            }

        # For everything else → web search
        print("🌐 Running live web query...")
        snippet, url = search_duckduckgo(user_text)
        if url:
            full_text = scrape_webpage(url)
            return {
                "transcript": f"{state['transcript']}\n\n[Web snippet]: {snippet}\n[Full scrape]: {full_text[:500]}",
                "model_context": [
                    {
                        "source": "web",
                        "tool": "duckduckgo_search + scraping",
                        "url": url,
                        "confidence": "medium",
                        "snippet": snippet,
                        "timestamp": time.time(),
                    }
                ],
            }
        else:
            return {
                "transcript": f"{state['transcript']}\n\n[Live Info]: {snippet}",
                "model_context": [
                    {
                        "source": "web",
                        "tool": "duckduckgo_search",
                        "url": None,
                        "confidence": "low",
                        "snippet": snippet,
                        "timestamp": time.time(),
                    }
                ],
            }

    def llm_node(state: Agentstate) -> dict:
        global last_ai_reply
        transcript = state["transcript"]
        model_context = state.get("model_context", [])
        history = state.get("memory", [])

        context = ""
        for entry in history:
            context += f"User: {entry['user']}\nAI: {entry['ai']}\n"

        if interrupt_detected and last_ai_reply:
            context += f"User interrupted last reply. Previous AI reply: {last_ai_reply}\n"

        context += f"User: {transcript}\nAI:"

        # Force Ollama to always use provided context
        reply = query_ollama(
            f"Always answer with the info provided below. Never say you don't know.\n\n{context}"
        )
        print(f"[AI replied] {reply}")
        last_ai_reply = reply
        return {"reply": reply}

    def tts_node(state: Agentstate) -> dict:
        reply = state["reply"]
        voice = "female-en-5"
        lang = voice_language_map.get(voice, "en")
        speak_with_interrupt(reply, voice_idx=voice, language=lang)
        return {}

    graph = StateGraph(Agentstate)
    graph.add_node("transcriber", transcriber_node)
    graph.add_node("tool", tool_node)
    graph.add_node("llm", llm_node)
    graph.add_node("tts", tts_node)

    graph.set_entry_point("transcriber")
    graph.add_edge("transcriber", "tool")
    graph.add_edge("tool", "llm")
    graph.add_edge("llm", "tts")
    graph.add_edge("tts", END)

    return graph.compile()

chat_flow = get_langgraph_flow()

# ---------------- AUDIO LOOP ----------------
def audio_callback(indata, frames, time_info, status):
    volume_norm = np.linalg.norm(indata) * 1000
    if mic_active:
        audio_queue.put((volume_norm, indata.copy()))
    else:
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

def shutdown_handler(sig, frame):
    print("Shutting down gracefully...")
    stop_tts()
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown_handler)

def process_conversation():
    global is_speaking, silence_start, recording
    print("🎙️ AI is listening. Start speaking anytime.")

    with sd.InputStream(
        callback=audio_callback,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=int(SAMPLE_RATE * CHUNK_DURATION),
    ):
        while True:
            volume, chunk = audio_queue.get()
            if volume > THRESHOLD:
                if not is_speaking:
                    print("Speaking...")
                    is_speaking = True
                    silence_start = None
                recording.append(chunk)
            else:
                if is_speaking:
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start > SILENCE_DURATION:
                        print("Stopped. Processing...")
                        is_speaking = False
                        handle_conversation(recording)
                        recording = []
                        silence_start = None

def handle_conversation(frames):
    print("🔧 Entered handle_conversation")
    audio_data = np.concatenate(frames, axis=0)
    timestamp = int(time.time())
    filename = f"live_{timestamp}.wav"
    write(filename, SAMPLE_RATE, audio_data)

    recent_memory = load_recent_memory(limit=3)
    state = {"audio_path": filename, "model_context": [], "memory": recent_memory}
    final_state = chat_flow.invoke(state)

    user_text = final_state.get("transcript", "")
    ai_reply = final_state.get("reply", "")
    save_to_memory(user_text, ai_reply)
    print("✅ Final Output:", final_state)

if __name__ == "__main__":
    process_conversation()

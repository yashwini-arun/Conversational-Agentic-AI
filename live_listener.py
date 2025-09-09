import sounddevice as sd
import numpy as np
import queue
import time
from scipy.io.wavfile import write
from whisper_module import transcribe_audio

# === SETTINGS ===
THRESHOLD = 300  # adjust based on your mic
SILENCE_DURATION = 2.0  # seconds of silence to stop
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5  # seconds per chunk
CHANNELS = 1

# Buffer + flags
audio_queue = queue.Queue()
recording = []
is_speaking = False
silence_start = None

def audio_callback(indata, frames, time_info, status):
    volume_norm = np.linalg.norm(indata) * 1000
    audio_queue.put((volume_norm, indata.copy()))

def listen_and_process():
    global is_speaking, silence_start, recording

    print("🎤 Listening... Start speaking to activate.")

    with sd.InputStream(callback=audio_callback, samplerate=SAMPLE_RATE,
                        channels=CHANNELS, blocksize=int(SAMPLE_RATE * CHUNK_DURATION)):
        while True:
            volume, chunk = audio_queue.get()

            if volume > THRESHOLD:
                if not is_speaking:
                    print("🎙️ Detected speech. Recording...")
                    is_speaking = True
                    silence_start = None
                recording.append(chunk)
            else:
                if is_speaking:
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start > SILENCE_DURATION:
                        print("⏹️ Silence detected. Processing...")
                        is_speaking = False
                        save_and_transcribe(recording)
                        recording = []
                        silence_start = None

def save_and_transcribe(frames):
    audio_data = np.concatenate(frames, axis=0)
    timestamp = int(time.time())
    filename = f"live_{timestamp}.wav"
    write(filename, SAMPLE_RATE, audio_data)
    print(f"[Saved] {filename}")

    text = transcribe_audio(filename)
    print(f"[Transcript] {text}\n")

# To run this standalone
if __name__ == "__main__":
    listen_and_process()

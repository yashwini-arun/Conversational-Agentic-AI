
# 🌐 Conversational Agentic Flow

> 🧠 A next-gen **Conversational AI Framework** that listens, thinks, remembers, and speaks — enabling **natural, continuous, and context-aware conversations**.
> Built with **Whisper (STT)**, **Ollama (LLMs)**, **JSONL Memory**, **TTS Module**, and **Custom Tools**.

---

## 🚀 Overview

This project is a **modular voice-first conversational agent**.
It combines:

* **Ollama** 🤖 → Large Language Models for reasoning and intelligent replies
* **Whisper** 🎤 → Speech-to-Text for real-time transcription
* **TTS Module** 🔊 → Converts AI responses back into voice
* **JSONL Memory** 💾 → Stores past conversations for context retention
* **Tools Module** 🔌 → Extend agent abilities with external APIs/utilities
* **Python Orchestration** 🐍 → Brings everything together into an **agentic pipeline**

👉 The agent runs in a loop: **Listen → Transcribe → Reason → Respond → Remember → Speak**

---

## ✨ Key Features

* 🎤 **Speech Recognition** → Whisper for live audio transcription
* 🤖 **Reasoning with Ollama** → Integrates with models like LLaMA, Mistral, etc.
* 💾 **Persistent Memory** → Conversations stored in `memory.jsonl`
* 🔊 **Text-to-Speech** → AI responds with a natural voice
* 🔌 **Tool Integration** → Plug in APIs (weather, search, tasks, etc.)
* 🔄 **Agentic Flow** → Structured pipeline for continuous dialogue

---

## 🛠 Architecture

```mermaid
flowchart TD
    A[🎤 User Speaks] --> B[Whisper STT]
    B --> C[Ollama Agent 🧠]
    C --> D[💬 Response Generated]
    D --> E[💾 Memory Saved]
    D --> F[🔊 TTS Output]
    E --> A
    F --> A
```

---

## 📦 Components

Here’s what powers the framework:

| Component         | Description                                                        |
| ----------------- | ------------------------------------------------------------------ |
| **Whisper** 🎤    | Converts live speech → text (Speech-to-Text)                       |
| **Ollama** 🤖     | Runs local LLMs (LLaMA, Mistral, etc.) for reasoning and responses |
| **TTS Module** 🔊 | Converts text → voice for natural spoken responses                 |
| **Memory** 💾     | Saves history in `memory.jsonl` for context continuity             |
| **Tools** 🔌      | Provides API/utility integration for extended agent capabilities   |
| **Python** 🐍     | Orchestrates the entire conversational pipeline                    |

---

## ⚡ Getting Started

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/conversational-agentic-flow.git
cd conversational-agentic-flow
```

### 2️⃣ Setup Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Install Ollama

👉 [Install Ollama](https://ollama.ai)

Pull a model (example: `llama2`):

```bash
ollama pull llama2
```

---

## ▶️ Usage

Run the assistant:

```bash
python main.py
```

Alternative (development mode):

```bash
python main2.py
```

🎧 Speak → AI listens → Thinks → Responds → Speaks → Remembers.

---

## 🔮 Roadmap

* 🌍 Multi-language STT + TTS support
* 📡 More tool integrations (search, calendar, automation)
* 🤝 Multi-agent collaboration
* 📱 Deployable as desktop/mobile app
* ☁️ Cloud/WebSocket support

---






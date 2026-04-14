# 🚀 Gemma Creator Lab

> Turn **Gemma 4** into a real creator app: generate viral YouTube ideas, transform voice notes into scripts, and chat with your own documents — all **locally** and without paying for APIs. 🔥

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange?style=for-the-badge)
![Whisper](https://img.shields.io/badge/Faster--Whisper-Transcription-green?style=for-the-badge)
![RAG](https://img.shields.io/badge/RAG-Embeddings-purple?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

---

## ✨ What is this?

**Gemma Creator Lab** is a local AI workstation for creators.

Instead of using AI as “just another chat,” this project turns **Gemma 4** into a practical content engine with a startup-style interface built for real workflows:

- 🎬 **Video Pack** → Generate titles, hooks, structure, CTA, and thumbnail prompts
- 🎙️ **Audio → Script** → Upload a voice note and turn it into a polished YouTube script
- 📚 **Docs + RAG** → Upload your own files and ask questions grounded in your content

This means you can go from:

**idea → audio → script → content system**

…inside one local app.

---

## 🧠 Why this matters

Most people use AI in the weakest possible way:
open a chat, ask one question, copy the answer, done.

This project shows a better path:

✅ Build a **real application**  
✅ Keep it **local and private**  
✅ Avoid expensive APIs  
✅ Combine multiple AI capabilities in a single workflow  
✅ Create something that actually looks and feels like a product

---

## 🔥 Core Features

### 1) 🎬 Video Pack
Generate a complete YouTube content package from a single idea.

**Input**
- Topic
- Audience
- Tone
- Desired duration
- Differentiating angle

**Output**
- 10 clickable titles
- Opening hook
- Video structure
- Short script
- CTA
- Thumbnail prompt
- YouTube description

---

### 2) 🎙️ Audio → Script
Turn raw spoken ideas into structured content.

**Workflow**
1. Upload an audio file
2. Transcribe locally with faster-whisper
3. Send transcript to Gemma 4
4. Get a cleaner, sharper, more engaging script

Perfect for:
- creators
- founders
- developers
- educators
- anyone who thinks better by speaking

---

### 3) 📚 Documents with RAG
Upload your own files and chat with them.

Supported formats:
- `.pdf`
- `.txt`
- `.md`
- `.py`
- `.json`
- `.csv`

**How it works**
- documents are split into chunks
- embeddings are generated locally
- the most relevant chunks are retrieved
- Gemma 4 answers using that context

This makes the app useful not just for creativity, but for **research, education, internal knowledge, and rapid ideation**.

---

## 🏗️ Tech Stack

- **Gemma 4** → main language model
- **Ollama** → local model runtime
- **embeddinggemma** → embeddings for semantic search
- **faster-whisper** → audio transcription
- **Gradio** → beautiful local web interface
- **NumPy** → vector similarity
- **PyPDF** → PDF text extraction
- **python-dotenv** → environment config

---

## 🖥️ Product Experience

The app is designed as a **mini AI studio** with a clean, modern UI.

### Tabs
- **Video Pack**
- **Audio → Guion**
- **Documentos con RAG**

### Design goals
- sleek
- useful
- creator-first
- demo-friendly
- YouTube-ready

---

## ⚡ Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/YOUR-USER/gemma-creator-lab.git
cd gemma-creator-lab
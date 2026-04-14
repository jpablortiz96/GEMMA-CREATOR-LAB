import os
from pathlib import Path
from typing import List, Tuple

import gradio as gr
import numpy as np
import ollama
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from pypdf import PdfReader

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# Base de conocimiento en memoria
KB = {
    "chunks": [],
    "vectors": [],
    "sources": []
}

_whisper_model = None


def get_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE
        )
    return _whisper_model


def ask_gemma(system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    """Envía una conversación simple a Ollama/Gemma."""
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature}
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"Error al consultar el modelo: {e}"


def split_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> List[str]:
    """Divide texto en chunks con solapamiento."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += max(1, chunk_size - overlap)
    return chunks


def normalize_uploaded_path(file_item) -> str:
    """
    Devuelve una ruta válida tanto si Gradio entrega:
    - string filepath
    - objeto con atributo .name
    """
    if file_item is None:
        return ""

    if isinstance(file_item, str):
        return file_item

    if hasattr(file_item, "name"):
        return file_item.name

    return str(file_item)


def read_file(file_path: str) -> str:
    """Lee TXT, MD, PY, JSON, CSV o PDF."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in [".txt", ".md", ".py", ".json", ".csv"]:
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    return ""


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Como Ollama devuelve embeddings normalizados, el dot product sirve."""
    return matrix @ query_vec


def index_documents(files) -> Tuple[str, str]:
    """Crea embeddings de los archivos cargados."""
    if not files:
        return "No cargaste archivos.", ""

    all_chunks = []
    all_sources = []

    for file in files:
        try:
            file_path = normalize_uploaded_path(file)
            if not file_path:
                continue

            text = read_file(file_path)
            chunks = split_text(text)

            for i, chunk in enumerate(chunks, start=1):
                all_chunks.append(chunk)
                all_sources.append(f"{Path(file_path).name} · chunk {i}")

        except Exception as e:
            return f"Error leyendo archivos: {e}", ""

    if not all_chunks:
        return "No pude extraer texto útil de los archivos.", ""

    try:
        result = ollama.embed(
            model=EMBED_MODEL,
            input=all_chunks
        )
        KB["chunks"] = all_chunks
        KB["vectors"] = result["embeddings"]
        KB["sources"] = all_sources
    except Exception as e:
        return f"Error creando embeddings: {e}", ""

    preview = "\n\n".join(
        f"**{src}**\n{chunk[:300]}..."
        for src, chunk in zip(KB["sources"][:5], KB["chunks"][:5])
    )

    return (
        f"Indexación lista. Se cargaron {len(KB['chunks'])} fragmentos.",
        preview
    )


def answer_from_documents(question: str) -> Tuple[str, str]:
    """Responde usando recuperación semántica simple."""
    if not question.strip():
        return "Escribe una pregunta.", ""

    if not KB["chunks"]:
        return "Primero carga e indexa archivos en la pestaña Documentos.", ""

    try:
        query_result = ollama.embed(
            model=EMBED_MODEL,
            input=question
        )
        query_vec = np.array(query_result["embeddings"][0], dtype=np.float32)
        matrix = np.array(KB["vectors"], dtype=np.float32)

        scores = cosine_similarity(query_vec, matrix)
        top_indices = np.argsort(scores)[::-1][:4]

        context_blocks = []
        source_blocks = []
        for idx in top_indices:
            context_blocks.append(KB["chunks"][idx])
            source_blocks.append(
                f"- {KB['sources'][idx]} | score={scores[idx]:.4f}"
            )

        context = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "Eres un asistente experto en IA y creación de contenido. "
            "Responde solo con base en el contexto suministrado. "
            "Si el contexto no alcanza, dilo con honestidad."
        )

        user_prompt = f"""
PREGUNTA:
{question}

CONTEXTO:
{context}

INSTRUCCIONES:
- Responde claro y en español.
- Usa viñetas cortas cuando ayuden.
- No inventes datos fuera del contexto.
"""

        answer = ask_gemma(system_prompt, user_prompt, temperature=0.2)
        sources = "\n".join(source_blocks)
        return answer, sources

    except Exception as e:
        return f"Error respondiendo con RAG: {e}", ""


def create_video_pack(topic: str, audience: str, tone: str, duration: str, angle: str) -> str:
    """Genera un paquete de contenido para YouTube."""
    if not topic.strip():
        return "Escribe un tema para el video."

    system_prompt = (
        "Eres un YouTuber famoso de tecnología y developer senior con 10 años de experiencia. "
        "Tu trabajo es crear ideas altamente adictivas, claras y útiles para videos de YouTube "
        "sobre IA, programación y productividad."
    )

    user_prompt = f"""
Crea un paquete completo para un video de YouTube.

Tema: {topic}
Audiencia: {audience}
Tono: {tone}
Duración objetivo: {duration}
Ángulo diferenciador: {angle}

Devuélvelo con esta estructura exacta:

# TÍTULOS
10 títulos potentes, muy clicables pero creíbles.

# HOOK DE APERTURA
Un hook de 20-30 segundos para abrir el video con máxima retención.

# ESTRUCTURA DEL VIDEO
Una estructura por bloques con tiempos aproximados.

# GUION BREVE
Un guion base listo para grabar.

# CTA
Un llamado a la acción natural y persuasivo.

# PROMPT DE MINIATURA
Un prompt ultra visual para generar miniatura tipo YouTube viral.

# TEXTO PARA DESCRIPCIÓN
Una descripción corta para YouTube con enfoque SEO.
"""

    return ask_gemma(system_prompt, user_prompt, temperature=0.85)


def transcribe_audio(audio_path: str) -> str:
    """Transcribe un archivo de audio localmente."""
    if not audio_path:
        return "Sube un audio primero."

    try:
        model = get_whisper_model()
        segments, _ = model.transcribe(audio_path, vad_filter=True)

        lines = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                lines.append(text)

        transcript = "\n".join(lines).strip()
        return transcript if transcript else "No pude extraer texto del audio."

    except Exception as e:
        return f"Error transcribiendo audio: {e}"


def audio_to_script(audio_path: str, audience: str, style: str) -> Tuple[str, str]:
    """Convierte audio a transcripción + guion pulido."""
    real_path = normalize_uploaded_path(audio_path)
    transcript = transcribe_audio(real_path)

    if transcript.startswith("Error") or transcript in [
        "Sube un audio primero.",
        "No pude extraer texto del audio."
    ]:
        return transcript, ""

    system_prompt = (
        "Eres un guionista experto para YouTube de tecnología, IA y desarrollo. "
        "Transformas ideas habladas en guiones claros, entretenidos y con buena retención."
    )

    user_prompt = f"""
Toma esta transcripción de una idea hablada y conviértela en:

1. Resumen claro de la idea
2. Guion mejorado para YouTube
3. Lista de capítulos
4. 5 títulos posibles
5. 1 CTA final

Audiencia: {audience}
Estilo: {style}

TRANSCRIPCIÓN:
{transcript}
"""

    polished = ask_gemma(system_prompt, user_prompt, temperature=0.7)
    return transcript, polished


CSS = """
:root{
  --bg:#0a0f1f;
  --card:#10172b;
  --card2:#17213c;
  --text:#f5f7ff;
  --muted:#aab7d4;
  --accent1:#5eead4;
  --accent2:#60a5fa;
  --accent3:#a78bfa;
}
.gradio-container{
  background: radial-gradient(circle at top left, #12203d 0%, #0a0f1f 40%, #070b16 100%) !important;
  color: var(--text) !important;
}
.hero{
  padding:24px;
  border-radius:24px;
  background: linear-gradient(135deg, rgba(96,165,250,.18), rgba(167,139,250,.18), rgba(94,234,212,.12));
  border:1px solid rgba(255,255,255,.08);
  box-shadow: 0 20px 50px rgba(0,0,0,.35);
  margin-bottom: 16px;
}
.hero h1{
  font-size: 2.2rem;
  margin:0 0 10px 0;
}
.hero p{
  color: var(--muted);
  margin:0;
  font-size: 1rem;
}
.note{
  padding:14px 16px;
  border-radius:18px;
  background: rgba(255,255,255,.04);
  border:1px solid rgba(255,255,255,.06);
}
"""

with gr.Blocks(css=CSS, title="Gemma Creator Lab") as demo:
    gr.HTML("""
    <div class="hero">
      <h1>Gemma Creator Lab</h1>
      <p>
        App local para creadores: ideas de video, transcripción de audio y respuestas sobre tus documentos,
        todo con IA ejecutándose en tu equipo.
      </p>
    </div>
    """)

    gr.Markdown(
        f"""
**Modelo principal:** `{MODEL}`  
**Modelo de embeddings:** `{EMBED_MODEL}`  
**Modelo de voz:** `{WHISPER_MODEL}`
"""
    )

    with gr.Tabs():
        with gr.Tab("1) Video Pack"):
            with gr.Row():
                topic = gr.Textbox(
                    label="Tema del video",
                    placeholder="Ej: Gemma 4 vs otras IA gratuitas"
                )
                audience = gr.Textbox(
                    label="Audiencia",
                    value="Creadores y developers que quieren usar IA gratis"
                )

            with gr.Row():
                tone = gr.Dropdown(
                    ["Amistoso", "Didáctico", "Agresivo", "Premium", "Técnico"],
                    value="Didáctico",
                    label="Tono"
                )
                duration = gr.Dropdown(
                    ["5-8 min", "8-12 min", "12-20 min", "20+ min"],
                    value="8-12 min",
                    label="Duración"
                )

            angle = gr.Textbox(
                label="Ángulo diferenciador",
                placeholder="Ej: Todo local, gratis y con una interfaz brutal"
            )
            generate_btn = gr.Button("Generar paquete de video", variant="primary")
            video_output = gr.Markdown()

            generate_btn.click(
                fn=create_video_pack,
                inputs=[topic, audience, tone, duration, angle],
                outputs=video_output
            )

        with gr.Tab("2) Audio → Guion"):
            gr.Markdown(
                "Sube un audio en formato `.mp3`, `.wav`, `.m4a`, `.webm` o similar. "
                "Aquí usamos carga de archivo para evitar conflictos del navegador con el componente de grabación."
            )

            audio_file = gr.File(
                label="Sube una nota de voz",
                file_types=[".mp3", ".wav", ".m4a", ".webm", ".mp4", ".mpeg", ".mpga"],
                type="filepath"
            )
            audio_audience = gr.Textbox(
                label="Audiencia",
                value="Personas interesadas en IA y productividad"
            )
            audio_style = gr.Textbox(
                label="Estilo",
                value="Enérgico, claro y entretenido"
            )
            audio_btn = gr.Button("Transcribir y convertir en guion", variant="primary")

            transcript_output = gr.Textbox(label="Transcripción", lines=10)
            script_output = gr.Markdown()

            audio_btn.click(
                fn=audio_to_script,
                inputs=[audio_file, audio_audience, audio_style],
                outputs=[transcript_output, script_output]
            )

        with gr.Tab("3) Documentos con RAG"):
            gr.Markdown(
                "Carga archivos `.pdf`, `.txt`, `.md`, `.py`, `.json` o `.csv` y luego haz preguntas sobre ellos."
            )

            docs = gr.File(
                label="Archivos",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md", ".py", ".json", ".csv"],
                type="filepath"
            )

            index_btn = gr.Button("Indexar documentos", variant="primary")
            index_status = gr.Textbox(label="Estado")
            index_preview = gr.Markdown()

            question = gr.Textbox(
                label="Pregunta sobre tus documentos",
                placeholder="Ej: ¿Qué ventajas menciona este documento sobre Gemma 4?"
            )
            ask_btn = gr.Button("Preguntar a los documentos")
            answer_output = gr.Markdown()
            source_output = gr.Textbox(label="Fuentes recuperadas", lines=6)

            index_btn.click(
                fn=index_documents,
                inputs=docs,
                outputs=[index_status, index_preview]
            )

            ask_btn.click(
                fn=answer_from_documents,
                inputs=question,
                outputs=[answer_output, source_output]
            )

    gr.HTML("""
    <div class="note">
      Consejo de demo: empieza con la pestaña <b>Video Pack</b>, luego pasa a <b>Audio → Guion</b>
      y cierra con <b>Documentos con RAG</b>. Así el video va escalando en impacto.
    </div>
    """)

demo.queue()

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        show_error=True,
        debug=True
    )
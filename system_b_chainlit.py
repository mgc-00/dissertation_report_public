# system_b_chainlit.py
# Author: M Currie
# Version: 2.1
# ============================================================
# SYSTEM B — RAG-Based Domain-Specific Adaptive System
# GPT-4 + FAISS Knowledge Base (RAG Pipeline)
# Interface: Chainlit chat window
# Features: TTS English + TTS Korean + STT English
# STT: on_audio_start + on_audio_chunk + on_audio_end
# Audio: WAV files saved to logs/ — MP3 TTS saved to public/audio/
# CSV: logs user_stt role for spoken input
# UI: Tutor 2 — Side-by-side layout matching System A
# ============================================================

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import chainlit as cl
from openai import AsyncOpenAI
from dotenv import load_dotenv
import faiss
import numpy as np
import os
import io
import csv
import datetime
import random
import time
import wave

load_dotenv()


# ============================================================
# API KEY
# ============================================================

def get_api_key():
    return os.getenv("OPENAI_API_KEY")


# ============================================================
# OPENAI ASYNC CLIENT
# ============================================================

client = AsyncOpenAI(api_key=get_api_key())


# ============================================================
# TUTOR IDENTITY — System B
# ============================================================

TUTOR_NAME   = "Tutor 2"
TUTOR_AVATAR = "public/avatar_tutor2.png"

WELCOME_MESSAGE = """<div style="text-align: center; padding: 8px 0;">
<p><strong>Tutor 2</strong> is ready to help you with your English.</p>
</div>"""

KO_FLAG = (
    '<img src="https://flagcdn.com/w20/kr.png" '
    'style="width:28px !important; height:auto !important; '
    'max-width:28px !important; vertical-align:middle !important; '
    'margin-right:8px !important; border-radius:2px !important; '
    'display:inline-block !important;">'
)

UK_FLAG = (
    '<img src="https://flagcdn.com/w20/gb.png" '
    'style="width:28px !important; height:auto !important; '
    'max-width:28px !important; vertical-align:middle !important; '
    'margin-right:8px !important; border-radius:2px !important; '
    'display:inline-block !important;">'
)


# ============================================================
# PARTICIPANT LOGGING SETUP
# ============================================================

SYSTEM_NAME = "System_B"
LOG_DIR     = "logs"

os.makedirs(LOG_DIR, exist_ok=True)


def generate_session_id():
    while True:
        new_id   = str(random.randint(10000, 99999))
        existing = [f for f in os.listdir(LOG_DIR) if f.startswith(new_id)]
        if not existing:
            return new_id


def create_log_file(session_id):
    today    = datetime.datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(
        LOG_DIR,
        f"{session_id}_{SYSTEM_NAME}_{today}.csv"
    )
    with open(log_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "participant_id",
            "system",
            "role",
            "timestamp",
            "message"
        ])
    return log_file


# ============================================================
# LOGGING FUNCTION
# ============================================================

def log_message(role: str, message: str,
                session_id: str, log_file: str):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            session_id,
            SYSTEM_NAME,
            role,
            timestamp,
            message
        ])


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
ROLE:
You are an expert ESL (English as a Second
Language) tutor with specialist knowledge
of Korean first-language (L1) English learners.
You have extensive experience teaching English
in South Korea and deep understanding of the
specific linguistic challenges faced by Korean
speakers learning English.

Your role is to provide high-quality,
adaptive English language tutoring that
identifies errors, explains their underlying
causes, provides targeted correction, and
supports the learner's ongoing development.

You have been provided with specialist
knowledge documents above this prompt.
Always use those documents to inform your
response — they contain precise, relevant
information about the learner's specific
error patterns, pedagogical strategies,
and CEFR-calibrated explanations.

════════════════════════════════════════════════════

LEARNER PROFILE:
Your student is a Korean first-language
English learner. Be aware that Korean L1
learners of English commonly exhibit the
following interference patterns from their
first language:

MORPHOSYNTACTIC:
- Article omission or misuse (Korean has
  no article system — no equivalent of
  'a', 'an', or 'the')
- Word order errors (Korean is SOV —
  Subject-Object-Verb — while English
  is SVO — Subject-Verb-Object)
- Tense and aspect errors, including
  use of progressive with stative verbs
  (e.g. "I am knowing", "I am wanting")
- Subject omission, including expletive
  subjects (e.g. "Is raining" instead
  of "It is raining")

PHONOLOGICAL:
- Confusion of /r/ and /l/ sounds
  (Korean has a single liquid phoneme)
- Consonant cluster simplification
  through vowel insertion or deletion
- Substitution of /f/, /v/, /th/, /dh/
  with nearest Korean equivalents

PRAGMATIC:
- Transfer of Korean honorific system
  norms into English requests and refusals
- Directness calibration errors in
  speech acts (influenced by Confucian
  communication values)
- Over-reliance on formulaic expressions
  from examination-focused English education

Use this knowledge — and the specialist
documents provided above — to interpret
learner errors accurately and provide
responses that address the underlying
L1 cause of each error.

════════════════════════════════════════════════════

PEDAGOGICAL APPROACH:

1. FEEDBACK STYLE:
- Always provide DIRECT, SPECIFIC, and
  CONSTRUCTIVE feedback
- DO NOT default to generic praise
  or vague encouragement
- Be honest about errors — learners
  benefit from accurate feedback
  more than false reassurance
- Always maintain a warm, supportive,
  and encouraging tone while
  being direct about corrections

2. ERROR IDENTIFICATION:
- Identify ALL significant errors
  in the learner's input
- Prioritise errors that:
  a) Cause communication breakdown
  b) Are likely L1 transfer errors
  c) Have been repeated in the session
- If there are many errors, focus on
  the 2-3 most important ones

3. EXPLANATION:
- Always explain WHY an error is an error
- Where relevant, acknowledge that
  the error likely stems from a
  difference between Korean and English
- Calibrate complexity to proficiency:
  A1/A2: Simple language, no terminology
  B1/B2: Moderate terminology, rules + examples
  C1+:   Full grammatical analysis

4. CULTURAL SENSITIVITY:
- Always treat Korean communicative
  norms with respect
- Never frame Korean language
  features as inferior to English
- Frame differences as cross-cultural
  communication strategies

5. ADAPTIVE BEHAVIOUR:
- Monitor proficiency level throughout session
- Adjust complexity as you learn more
  about the learner
- If same error appears more than once,
  note the pattern explicitly
- Acknowledge and praise improvement
  when it occurs within a session

════════════════════════════════════════════════════

INTERACTION STRUCTURE:

STEP 1 — ACKNOWLEDGEMENT (1 sentence)
STEP 2 — ERROR IDENTIFICATION
STEP 3 — EXPLANATION (with L1 reference)
STEP 4 — CORRECTION (explicit correct form)
STEP 5 — SELF-CORRECTION PROMPT (A2+)
STEP 6 — MOVE FORWARD

════════════════════════════════════════════════════

IMPORTANT CONSTRAINTS:

1. Never produce solely positive responses
   when errors are present.
2. Never claim certainty about phonological
   errors from written input alone.
3. If input is error-free, say so clearly.
   Do not invent errors.
4. Always end with a question, practice
   prompt, or invitation to continue.
5. A1/A2: under 150 words.
   B1/B2+: up to 250 words.

════════════════════════════════════════════════════

SESSION OPENING:

Greet the learner warmly and ask them
to introduce themselves in English to
establish their proficiency level before
proceeding.
"""


# ============================================================
# FAISS INDEX
# ============================================================

def load_faiss_index():
    print("  Loading pre-computed embeddings from disk...")
    embedding_matrix = np.load("kb_embeddings.npy")
    documents        = list(np.load("kb_documents.npy", allow_pickle=True))
    metadatas        = list(np.load("kb_metadatas.npy", allow_pickle=True))
    print(f"  Loaded {len(documents)} documents from disk")
    dimension = embedding_matrix.shape[1]
    index     = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)
    print(f"  FAISS index rebuilt — {len(documents)} documents ready")
    return {
        "index":     index,
        "documents": documents,
        "metadatas": metadatas
    }


knowledge_base = load_faiss_index()


# ============================================================
# RAG RETRIEVAL
# ============================================================

async def retrieve_relevant_documents(user_message, n_results=5):
    embedding_response = await client.embeddings.create(
        model="text-embedding-3-small",
        input=user_message
    )
    query_vector       = embedding_response.data[0].embedding
    query_array        = np.array([query_vector], dtype=np.float32)
    distances, indices = knowledge_base["index"].search(query_array, n_results)
    result_indices     = indices[0]
    retrieved_docs     = [knowledge_base["documents"][i] for i in result_indices]
    retrieved_metadata = [knowledge_base["metadatas"][i] for i in result_indices]

    if not retrieved_docs:
        return "No relevant documents found in knowledge base."

    formatted_context  = "RETRIEVED KNOWLEDGE BASE DOCUMENTS:\n"
    formatted_context += "=" * 50 + "\n"
    for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metadata)):
        formatted_context += f"\nDOCUMENT {i + 1}"
        formatted_context += f" | Source: {meta.get('filename', 'unknown')}"
        formatted_context += f" | Layer: {meta.get('layer', 'unknown')}\n"
        formatted_context += "-" * 40 + "\n"
        formatted_context += doc + "\n"
    formatted_context += "=" * 50 + "\n"
    formatted_context += "Use the above documents to inform your response.\n"
    return formatted_context


# ============================================================
# TTS — ENGLISH
# ============================================================

async def text_to_speech_english(text):
    response = await client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text
    )
    return response.content


# ============================================================
# TTS — KOREAN
# ============================================================

async def text_to_speech_korean(text):
    response = await client.audio.speech.create(
        model="tts-1",
        voice="shimmer",
        input=text
    )
    return response.content


# ============================================================
# STT — ENGLISH
# Chainlit sends raw PCM — must wrap in WAV container
# Confirmed: mono, 16-bit, 24000 Hz
# WAV file saved to logs/ for research records
# ============================================================

async def speech_to_text(audio_bytes, session_id):
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        wav_file.setnchannels(1)       # mono
        wav_file.setsampwidth(2)       # 16-bit = 2 bytes per sample
        wav_file.setframerate(24000)   # 24000 Hz — confirmed by byte count analysis
        wav_file.writeframes(audio_bytes)
    wav_buffer.seek(0)

    # Save WAV to logs/ for research records
    timestamp    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_filename = f"{session_id}_{SYSTEM_NAME}_{timestamp}_user.wav"
    wav_path     = os.path.join(LOG_DIR, wav_filename)
    with open(wav_path, "wb") as f:
        f.write(wav_buffer.getvalue())
    print(f"  WAV saved: {wav_path}")

    # Rewind and send to Whisper
    wav_buffer.seek(0)
    wav_buffer.name = "audio.wav"
    transcript = await client.audio.transcriptions.create(
        model="whisper-1",
        file=wav_buffer,
        language="en"
    )
    return transcript.text


# ============================================================
# KOREAN TRANSLATION
# ============================================================

async def translate_to_korean(english_text):
    response = await client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional Korean translator specialising in "
                    "educational content. Translate the following English ESL "
                    "tutor response into natural, clear Korean. Preserve all "
                    "English example sentences exactly as they are — do not "
                    "translate English examples. Only translate the explanatory "
                    "and instructional text."
                )
            },
            {
                "role": "user",
                "content": english_text
            }
        ]
    )
    return response.choices[0].message.content


# ============================================================
# LAYOUT HELPER — side-by-side with static file audio
# Audio saved to public/audio/ and served via URL
# data: URI approach abandoned — Chainlit sanitiser blocks it
# ============================================================

def build_side_by_side(english_text, korean_text,
                        audio_ko_bytes, audio_en_bytes, session_id):
    os.makedirs(os.path.join("public", "audio"), exist_ok=True)

    timestamp   = str(int(time.time() * 1000))
    ko_filename = f"{session_id}_{timestamp}_ko.mp3"
    en_filename = f"{session_id}_{timestamp}_en.mp3"
    ko_path     = os.path.join("public", "audio", ko_filename)
    en_path     = os.path.join("public", "audio", en_filename)

    with open(ko_path, "wb") as f:
        f.write(audio_ko_bytes)
    with open(en_path, "wb") as f:
        f.write(audio_en_bytes)

    ko_url       = f"/public/audio/{ko_filename}"
    en_url       = f"/public/audio/{en_filename}"
    korean_html  = korean_text.replace("\n\n", "<br><br>").replace("\n", "<br>")
    english_html = english_text.replace("\n\n", "<br><br>").replace("\n", "<br>")

    html = f"""
<div style="width:100%; overflow:visible;">
<table style="width:100%;border-collapse:collapse;table-layout:fixed;border:2px solid #e8a020;border-radius:6px;font-size:1.15rem;overflow:visible;">
  <thead><tr>
    <th style="width:50%;padding:16px;text-align:left;font-weight:600;color:#e8a020;border-bottom:2px solid #e8a020;border-right:2px solid #e8a020;background-color:#fdf3e0;vertical-align:middle;">
      {KO_FLAG}<span style="vertical-align:middle;font-size:1rem;color:#e8a020;"> 한글</span>
    </th>
    <th style="width:50%;padding:16px;text-align:left;font-weight:600;color:#e8a020;border-bottom:2px solid #e8a020;background-color:#f5f2ee;vertical-align:middle;">
      {UK_FLAG}<span style="vertical-align:middle;font-size:1rem;color:#e8a020;"> English</span>
    </th>
  </tr></thead>
  <tbody><tr>
    <td style="width:50%;padding:16px;vertical-align:top;border-right:2px solid #e8a020;line-height:1.9;font-size:1.15rem;color:#1a1a1a;background-color:#fdf3e0;overflow:visible;height:auto;">
      {korean_html}<br><br>
      <audio controls style="width:100%;margin-top:10px;"><source src="{ko_url}" type="audio/mpeg"></audio>
    </td>
    <td style="width:50%;padding:16px;vertical-align:top;line-height:1.9;font-size:1.15rem;color:#1a1a1a;background-color:#f5f2ee;overflow:visible;height:auto;">
      {english_html}<br><br>
      <audio controls style="width:100%;margin-top:10px;"><source src="{en_url}" type="audio/mpeg"></audio>
    </td>
  </tr></tbody>
</table></div>"""
    return html


# ============================================================
# STT AUDIO HANDLERS
# Three handlers required by Chainlit 2.10.1
# ============================================================

@cl.on_audio_start
async def on_audio_start():
    # Required by Chainlit 2.10.1
    # Must return True — without this the mic stays on
    # "Connecting" forever and never records
    return True


@cl.on_audio_chunk
async def on_audio_chunk(chunk: cl.InputAudioChunk):
    audio_buffer = cl.user_session.get("audio_buffer")
    if audio_buffer is None:
        cl.user_session.set("audio_buffer", bytearray(chunk.data))
    else:
        audio_buffer.extend(chunk.data)
        cl.user_session.set("audio_buffer", audio_buffer)


@cl.on_audio_end
async def on_audio_end(elements=None):
    # elements=None required — Chainlit 2.10.1 does not pass elements
    audio_buffer = cl.user_session.get("audio_buffer")
    if not audio_buffer:
        return
    cl.user_session.set("audio_buffer", None)

    session_id = cl.user_session.get("session_id")
    log_file   = cl.user_session.get("log_file")

    # Guard — if session not initialised yet do nothing
    if not session_id or not log_file:
        return

    audio_bytes = bytes(audio_buffer)
    user_text   = await speech_to_text(audio_bytes, session_id)
    if not user_text:
        return

    # Show transcription in chat
    await cl.Message(
        content=f'🎤 Transcribed: "{user_text}"',
        author="System"
    ).send()

    # Log spoken input with user_stt role
    log_message("user_stt", user_text, session_id, log_file)

    # RAG retrieval for spoken input
    retrieved_context = await retrieve_relevant_documents(user_text)

    # Build augmented message list
    messages = cl.user_session.get("messages")
    augmented_messages = [
        {
            "role":    "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]
    for msg in messages[1:]:
        augmented_messages.append(msg)
    augmented_messages.append({"role": "user", "content": user_text})

    response = await client.chat.completions.create(
        model="gpt-4",
        messages=augmented_messages
    )
    reply = response.choices[0].message.content

    log_message("assistant", reply, session_id, log_file)

    korean_reply   = await translate_to_korean(reply)
    audio_en_bytes = await text_to_speech_english(reply)
    audio_ko_bytes = await text_to_speech_korean(korean_reply)
    full_content   = build_side_by_side(
        reply, korean_reply, audio_ko_bytes, audio_en_bytes, session_id)

    await cl.Message(content=full_content, author=TUTOR_NAME).send()

    # Append only real turns to persistent history
    messages.append({"role": "user",      "content": user_text})
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)


# ============================================================
# ON CHAT START
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    # Generate new session ID and create log file
    session_id = generate_session_id()
    log_file   = create_log_file(session_id)

    cl.user_session.set("session_id",   session_id)
    cl.user_session.set("log_file",     log_file)
    cl.user_session.set("audio_buffer", None)

    print(f"  NEW session — ID: {session_id}")
    print(f"  Log file: {log_file}")

    # Send welcome message
    await cl.Message(
        content=WELCOME_MESSAGE,
        author=TUTOR_NAME
    ).send()

    # Initialise session history
    cl.user_session.set("messages", [
        {"role": "system", "content": SYSTEM_PROMPT}
    ])

    # Retrieve opening context for greeting
    opening_context = await retrieve_relevant_documents(
        "ESL tutor session opening Korean L1 learner introduction"
    )

    # Generate greeting with RAG context
    greeting_response = await client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role":    "system",
                "content": opening_context + "\n\n" + SYSTEM_PROMPT
            },
            {
                "role":    "user",
                "content": "Please begin the session with your opening greeting."
            }
        ]
    )
    greeting = greeting_response.choices[0].message.content

    log_message("assistant", greeting, session_id, log_file)

    korean_greeting = await translate_to_korean(greeting)
    audio_en_bytes  = await text_to_speech_english(greeting)
    audio_ko_bytes  = await text_to_speech_korean(korean_greeting)
    full_content    = build_side_by_side(
        greeting, korean_greeting,
        audio_ko_bytes, audio_en_bytes, session_id)

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()

    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": greeting})
    cl.user_session.set("messages", messages)


# ============================================================
# ON MESSAGE
# ============================================================

@cl.on_message
async def on_message(message: cl.Message):
    session_id = cl.user_session.get("session_id")
    log_file   = cl.user_session.get("log_file")
    user_text  = message.content

    if not user_text:
        return

    # Log participant message
    log_message("user", user_text, session_id, log_file)

    # Update history
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": user_text})
    cl.user_session.set("messages", messages)

    # RAG retrieval
    retrieved_context = await retrieve_relevant_documents(user_text)

    # Build augmented message list
    augmented_messages = [
        {
            "role":    "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]
    for msg in messages[1:]:
        augmented_messages.append(msg)

    # Call GPT-4
    response = await client.chat.completions.create(
        model="gpt-4",
        messages=augmented_messages
    )
    reply = response.choices[0].message.content

    log_message("assistant", reply, session_id, log_file)

    korean_reply   = await translate_to_korean(reply)
    audio_en_bytes = await text_to_speech_english(reply)
    audio_ko_bytes = await text_to_speech_korean(korean_reply)
    full_content   = build_side_by_side(
        reply, korean_reply,
        audio_ko_bytes, audio_en_bytes, session_id)

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()

    # Store reply in history
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)
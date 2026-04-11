# system_b_chainlit.py
# Author: M Currie
# Version: 1.4 (CSV Logging Added)
# ============================================================
# SYSTEM B — RAG-Based Domain-Specific Adaptive System
# GPT-4 + FAISS Knowledge Base (RAG Pipeline)
# Interface: Chainlit chat window
# Features: TTS English + TTS Korean + STT English
# UI: Tutor 2 — Warm amber theme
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
import base64
import csv                                                    # ← NEW
import datetime                                               # ← NEW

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

TUTOR_NAME = "Tutor 2"
TUTOR_AVATAR = "public/avatar_tutor2.png"

# Latin filler welcome message — replace with real content later
WELCOME_MESSAGE = """
Lorem ipsum dolor sit amet, consectetur adipiscing elit.

Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.
Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris.

**Tutor 2** is ready to help you with your English.

*Type your message below to begin.*
"""


# ============================================================
# PARTICIPANT LOGGING SETUP                                   # ← NEW SECTION
# ── Change PARTICIPANT_ID before each new participant session
# ============================================================

PARTICIPANT_ID = "P001"   # ← CHANGE THIS before each new participant session  # ← NEW
SYSTEM_NAME    = "System_B"                                   # ← NEW

# ── Create the logs/ folder automatically if it does not exist
LOG_DIR = "logs"                                              # ← NEW
os.makedirs(LOG_DIR, exist_ok=True)                           # ← NEW

# ── Build the log filename: e.g. logs/P001_System_B_2026-04-09.csv
today    = datetime.datetime.now().strftime("%Y-%m-%d")       # ← NEW
LOG_FILE = os.path.join(                                      # ← NEW
    LOG_DIR,                                                  # ← NEW
    f"{PARTICIPANT_ID}_{SYSTEM_NAME}_{today}.csv"             # ← NEW
)                                                             # ← NEW

# ── Write the header row — only if the file does not already exist
if not os.path.exists(LOG_FILE):                              # ← NEW
    with open(LOG_FILE, mode="w", newline="",                 # ← NEW
              encoding="utf-8") as f:                         # ← NEW
        writer = csv.writer(f)                                # ← NEW
        writer.writerow([                                     # ← NEW
            "participant_id",                                 # ← NEW
            "system",                                         # ← NEW
            "role",                                           # ← NEW
            "timestamp",                                      # ← NEW
            "message"                                         # ← NEW
        ])                                                    # ← NEW


# ============================================================
# LOGGING FUNCTION                                            # ← NEW SECTION
# ============================================================

def log_message(role: str, message: str):                     # ← NEW
    """Write one message row to the participant's CSV file.""" # ← NEW
    timestamp = datetime.datetime.now().strftime(             # ← NEW
        "%Y-%m-%d %H:%M:%S"                                   # ← NEW
    )                                                         # ← NEW
    with open(LOG_FILE, mode="a", newline="",                 # ← NEW
              encoding="utf-8") as f:                         # ← NEW
        writer = csv.writer(f)                                # ← NEW
        writer.writerow([                                     # ← NEW
            PARTICIPANT_ID,                                   # ← NEW
            SYSTEM_NAME,                                      # ← NEW
            role,                                             # ← NEW
            timestamp,                                        # ← NEW
            message                                           # ← NEW
        ])                                                    # ← NEW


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
    print("Loading pre-computed embeddings from disk...")
    embedding_matrix = np.load("kb_embeddings.npy")
    documents = list(np.load("kb_documents.npy", allow_pickle=True))
    metadatas = list(np.load("kb_metadatas.npy", allow_pickle=True))
    print(f"  Loaded {len(documents)} documents from disk")
    dimension = embedding_matrix.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)
    print(f"  FAISS index rebuilt — {len(documents)} documents ready")
    print("  Zero API calls used on startup")
    return {
        "index": index,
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
    query_vector = embedding_response.data[0].embedding
    query_array = np.array([query_vector], dtype=np.float32)
    distances, indices = knowledge_base["index"].search(query_array, n_results)
    result_indices = indices[0]
    retrieved_docs = [knowledge_base["documents"][i] for i in result_indices]
    retrieved_metadata = [knowledge_base["metadatas"][i] for i in result_indices]

    if not retrieved_docs:
        return "No relevant documents found in knowledge base."

    formatted_context = "RETRIEVED KNOWLEDGE BASE DOCUMENTS:\n"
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
    return io.BytesIO(response.content)


# ============================================================
# TTS — KOREAN
# ============================================================

async def text_to_speech_korean(text):
    response = await client.audio.speech.create(
        model="tts-1",
        voice="shimmer",
        input=text
    )
    return io.BytesIO(response.content)


# ============================================================
# STT — ENGLISH
# ============================================================

async def speech_to_text(audio_bytes):
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "audio.wav"
    transcript = await client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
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
# LAYOUT HELPER — side-by-side with embedded audio
# ============================================================

def build_side_by_side(english_text, korean_text, audio_ko_bytes, audio_en_bytes):
    """
    Builds an HTML table with:
    - Korean text + Korean audio player on the left
    - English text + English audio player on the right
    - Vertical dividing line between columns
    Audio is embedded as base64 so it renders inside the table cells.
    """

    ko_b64 = base64.b64encode(audio_ko_bytes).decode("utf-8")
    en_b64 = base64.b64encode(audio_en_bytes).decode("utf-8")

    html = f"""
<table style="
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
">
  <thead>
    <tr>
      <th style="
          width: 50%;
          padding: 6px 12px;
          text-align: left;
          font-size: 0.85em;
          color: #aaa;
          border-bottom: 1px solid #444;
          border-right: 1px solid #555;
      ">
        Korean translation
      </th>
      <th style="
          width: 50%;
          padding: 6px 12px;
          text-align: left;
          font-size: 0.85em;
          color: #aaa;
          border-bottom: 1px solid #444;
      ">
        English
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="
          width: 50%;
          padding: 12px;
          vertical-align: top;
          border-right: 1px solid #555;
          line-height: 1.6;
      ">
        {korean_text}
        <br><br>
        <audio controls style="width: 100%; margin-top: 8px;">
          <source src="data:audio/mp3;base64,{ko_b64}" type="audio/mp3">
        </audio>
      </td>
      <td style="
          width: 50%;
          padding: 12px;
          vertical-align: top;
          line-height: 1.6;
      ">
        {english_text}
        <br><br>
        <audio controls style="width: 100%; margin-top: 8px;">
          <source src="data:audio/mp3;base64,{en_b64}" type="audio/mp3">
        </audio>
      </td>
    </tr>
  </tbody>
</table>
"""
    return html


# ============================================================
# ON CHAT START
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    """
    Runs once when a new chat session begins.
    Sends welcome message then opening greeting.
    """

    # ── Set custom avatar — disabled until Photoshop files are ready
    # await cl.Avatar(
    #     name=TUTOR_NAME,
    #     path=TUTOR_AVATAR
    # ).send()

    # ── Send welcome message
    await cl.Message(
        content=WELCOME_MESSAGE,
        author=TUTOR_NAME
    ).send()

    # ── Initialise session history
    cl.user_session.set("messages", [
        {"role": "system", "content": SYSTEM_PROMPT}
    ])

    # ── Retrieve opening context — processing is silent
    opening_context = await retrieve_relevant_documents(
        "ESL tutor session opening Korean L1 learner introduction"
    )

    # ── Generate greeting with RAG context — processing is silent
    greeting_response = await client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role": "system",
                "content": opening_context + "\n\n" + SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": "Please begin the session with your opening greeting."
            }
        ]
    )
    greeting = greeting_response.choices[0].message.content

    # ── Log the opening greeting                             # ← NEW
    log_message("assistant", greeting)                        # ← NEW

    # ── Translate
    korean_greeting = await translate_to_korean(greeting)

    # ── Generate audio
    audio_en = await text_to_speech_english(greeting)
    audio_ko = await text_to_speech_korean(korean_greeting)

    # ── Read bytes for base64 embedding
    audio_en_bytes = audio_en.read()
    audio_ko_bytes = audio_ko.read()

    # ── Build side-by-side layout with embedded audio
    full_content = build_side_by_side(
        greeting,
        korean_greeting,
        audio_ko_bytes,
        audio_en_bytes
    )

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()

    # ── Store greeting in history
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": greeting})
    cl.user_session.set("messages", messages)


# ============================================================
# ON MESSAGE
# ============================================================

@cl.on_message
async def on_message(message: cl.Message):
    """
    Fires on every user message.
    Runs full RAG pipeline: retrieve -> augment -> generate -> translate -> audio.
    """

    user_text = message.content

    # ── STT check
    if message.elements:
        for element in message.elements:
            if "audio" in element.mime:
                user_text = await speech_to_text(element.content)
                await cl.Message(
                    content=f'Transcribed: "{user_text}"',
                    author="System"
                ).send()
                break

    if not user_text:
        return

    # ── Log the participant's message                        # ← NEW
    log_message("user", user_text)                            # ← NEW

    # ── Update history
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": user_text})
    cl.user_session.set("messages", messages)

    # ── RAG retrieval — silent
    retrieved_context = await retrieve_relevant_documents(user_text)

    # ── Build augmented message list
    augmented_messages = [
        {
            "role": "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]
    for msg in messages[1:]:
        augmented_messages.append(msg)

    # ── Call GPT-4 — silent
    response = await client.chat.completions.create(
        model="gpt-4",
        messages=augmented_messages
    )
    reply = response.choices[0].message.content

    # ── Log the tutor's reply                                # ← NEW
    log_message("assistant", reply)                           # ← NEW

    # ── Translate
    korean_reply = await translate_to_korean(reply)

    # ── Generate audio
    audio_en = await text_to_speech_english(reply)
    audio_ko = await text_to_speech_korean(korean_reply)

    # ── Read bytes for base64 embedding
    audio_en_bytes = audio_en.read()
    audio_ko_bytes = audio_ko.read()

    # ── Build side-by-side layout with embedded audio
    full_content = build_side_by_side(
        reply,
        korean_reply,
        audio_ko_bytes,
        audio_en_bytes
    )

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()

    # ── Store reply in history
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)
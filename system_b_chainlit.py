# system_b_chainlit.py
# Author: M Currie
# Version: 1.0 (Chainlit + FAISS)
# ============================================================
# SYSTEM B — RAG-Based Domain-Specific Adaptive System
# GPT-4 + FAISS Knowledge Base (RAG Pipeline)
# Interface: Chainlit chat window
# Features: TTS English + TTS Korean + STT English
# ============================================================

import asyncio
import sys

# ── Windows async fix ──────────────────────────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import chainlit as cl
from openai import AsyncOpenAI
from dotenv import load_dotenv
import faiss
import numpy as np
import os
import io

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
# FAISS INDEX — built once at module load time
# ============================================================

def build_faiss_index():
    """
    Builds the FAISS vector index from knowledge_base/ documents
    at startup. Runs synchronously at module load — before any
    Chainlit handlers fire — so the index is ready immediately
    when the first user connects.

    Uses the synchronous OpenAI client here specifically because
    this runs outside of any async context. All other API calls
    in this file use the async client.

    Returns:
        dict: 'index', 'documents', 'metadatas' — parallel lists.
    """
    from openai import OpenAI
    sync_client = OpenAI(api_key=get_api_key())

    print("Building FAISS index from knowledge base...")

    kb_documents = []
    kb_metadatas = []
    kb_embeddings = []

    base_path = "knowledge_base"
    layers = {
        "layer1": os.path.join(base_path, "layer1"),
        "layer2": os.path.join(base_path, "layer2"),
        "layer3": os.path.join(base_path, "layer3")
    }

    for layer_name, layer_path in layers.items():
        files = sorted([f for f in os.listdir(layer_path) if f.endswith(".txt")])

        for filename in files:
            file_path = os.path.join(layer_path, filename)

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            embedding_response = sync_client.embeddings.create(
                model="text-embedding-3-small",
                input=content
            )
            embedding = embedding_response.data[0].embedding

            kb_documents.append(content)
            kb_metadatas.append({
                "layer": layer_name,
                "filename": filename,
                "source": file_path
            })
            kb_embeddings.append(embedding)
            print(f"  Loaded: {filename} ({layer_name})")

    embedding_matrix = np.array(kb_embeddings, dtype=np.float32)
    dimension = embedding_matrix.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)

    print(f"FAISS index ready — {len(kb_documents)} documents indexed.")

    return {
        "index": index,
        "documents": kb_documents,
        "metadatas": kb_metadatas
    }


# Build index once at startup
knowledge_base = build_faiss_index()


# ============================================================
# RAG RETRIEVAL (async)
# ============================================================

async def retrieve_relevant_documents(user_message, n_results=5):
    """
    Embeds the user message and retrieves the most semantically
    similar documents from the FAISS index.

    Returns a formatted string ready to inject into GPT-4's
    system message as retrieved context.
    """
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
# TTS — ENGLISH (async)
# ============================================================

async def text_to_speech_english(text):
    response = await client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text
    )
    return io.BytesIO(response.content)


# ============================================================
# TTS — KOREAN (async)
# ============================================================

async def text_to_speech_korean(text):
    response = await client.audio.speech.create(
        model="tts-1",
        voice="shimmer",
        input=text
    )
    return io.BytesIO(response.content)


# ============================================================
# STT — ENGLISH (async)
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
# KOREAN TRANSLATION (async)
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
# ON CHAT START
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    """
    Fires once when a user opens the app.
    Initialises session history and sends the opening greeting
    with RAG context already injected.
    """

    cl.user_session.set("messages", [
        {"role": "system", "content": SYSTEM_PROMPT}
    ])

    # ── Retrieve opening context ───────────────────────────
    async with cl.Step(name="Searching knowledge base..."):
        opening_context = await retrieve_relevant_documents(
            "ESL tutor session opening Korean L1 learner introduction"
        )

    # ── Generate greeting with RAG context ────────────────
    async with cl.Step(name="Generating opening greeting..."):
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

    # ── Translate ──────────────────────────────────────────
    async with cl.Step(name="Translating to Korean..."):
        korean_greeting = await translate_to_korean(greeting)

    # ── Generate audio ─────────────────────────────────────
    async with cl.Step(name="Generating audio..."):
        audio_en = await text_to_speech_english(greeting)
        audio_ko = await text_to_speech_korean(korean_greeting)

    # ── Send ───────────────────────────────────────────────
    elements = [
        cl.Audio(
            name="🔊 Listen to tutor (English)",
            content=audio_en.read(),
            mime="audio/mp3",
            display="inline"
        ),
        cl.Audio(
            name="🔊 한국어 듣기 (Korean)",
            content=audio_ko.read(),
            mime="audio/mp3",
            display="inline"
        )
    ]

    full_content = (
        f"{greeting}\n\n"
        f"---\n"
        f"🇰🇷 **한국어 번역:**\n\n{korean_greeting}"
    )

    await cl.Message(
        content=full_content,
        elements=elements,
        author="👩‍🏫 ESL Tutor (System B)"
    ).send()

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
    Runs full RAG pipeline: retrieve → augment → generate → translate → audio.
    """

    user_text = message.content

    # ── STT check ─────────────────────────────────────────
    if message.elements:
        for element in message.elements:
            if "audio" in element.mime:
                async with cl.Step(name="Transcribing speech..."):
                    user_text = await speech_to_text(element.content)
                await cl.Message(
                    content=f'🎤 Transcribed: *"{user_text}"*',
                    author="System"
                ).send()
                break

    if not user_text:
        return

    # ── Update history ─────────────────────────────────────
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": user_text})
    cl.user_session.set("messages", messages)

    # ── RAG retrieval ──────────────────────────────────────
    async with cl.Step(name="Searching knowledge base..."):
        retrieved_context = await retrieve_relevant_documents(user_text)

    # ── Build augmented message list ───────────────────────
    augmented_messages = [
        {
            "role": "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]
    for msg in messages[1:]:
        augmented_messages.append(msg)

    # ── Call GPT-4 ─────────────────────────────────────────
    async with cl.Step(name="Tutor is thinking..."):
        response = await client.chat.completions.create(
            model="gpt-4",
            messages=augmented_messages
        )
    reply = response.choices[0].message.content

    # ── Translate ──────────────────────────────────────────
    async with cl.Step(name="Translating to Korean..."):
        korean_reply = await translate_to_korean(reply)

    # ── Audio ──────────────────────────────────────────────
    async with cl.Step(name="Generating audio..."):
        audio_en = await text_to_speech_english(reply)
        audio_ko = await text_to_speech_korean(korean_reply)

    # ── Send ───────────────────────────────────────────────
    elements = [
        cl.Audio(
            name="🔊 Listen to tutor (English)",
            content=audio_en.read(),
            mime="audio/mp3",
            display="inline"
        ),
        cl.Audio(
            name="🔊 한국어 듣기 (Korean)",
            content=audio_ko.read(),
            mime="audio/mp3",
            display="inline"
        )
    ]

    full_content = (
        f"{reply}\n\n"
        f"---\n"
        f"🇰🇷 **한국어 번역:**\n\n{korean_reply}"
    )

    await cl.Message(
        content=full_content,
        elements=elements,
        author="👩‍🏫 ESL Tutor (System B)"
    ).send()

    # ── Store reply ────────────────────────────────────────
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)
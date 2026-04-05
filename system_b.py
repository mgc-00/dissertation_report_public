# system_b.py
# Author: Michael Currie 
# Updated: 22/03/2026
# ============================================================
# SYSTEM B — RAG-Based Domain-Specific Adaptive System
# GPT-4 + ChromaDB Knowledge Base (RAG Pipeline)
# Interface: Streamlit chat window
# Features: TTS English + TTS Korean + STT English
# ============================================================

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import chromadb
import os
import io

load_dotenv()

# ============================================================
# API KEY — supports both local .env and Streamlit Cloud secrets
# ============================================================

def get_api_key():
    """
    Returns the OpenAI API key.
    Checks Streamlit secrets first (cloud deployment),
    then falls back to .env file (local development).
    """
    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return os.getenv("OPENAI_API_KEY")

# ============================================================
# OPENAI CLIENT — cached so it is only created once per session
# ============================================================

@st.cache_resource
def get_openai_client():
    """
    Creates and returns the OpenAI client.
    Cached by Streamlit so this only runs once.
    """
    return OpenAI(api_key=get_api_key())

client = get_openai_client()

# ============================================================
# SECTION 1 — CONNECT TO CHROMADB
# ============================================================
# On Streamlit Cloud, chroma_db/ does not exist on disk.
# This function builds the ChromaDB collection automatically
# at startup by reading the knowledge_base/ documents from
# GitHub and embedding them using OpenAI.
#
# @st.cache_resource means this only runs ONCE per session —
# not on every user interaction. After the first build,
# the collection is reused from memory.

@st.cache_resource
def load_chroma_collection():
    """
    Builds the ChromaDB collection in memory from
    the knowledge_base/ documents.
    Uses EphemeralClient — stores in memory, not on disk.
    Works on both local machines and Streamlit Cloud.
    """

    print("Building ChromaDB collection from knowledge base...")

    # EphemeralClient stores data in memory
    # Works on Streamlit Cloud where disk access is restricted
    chroma_client = chromadb.EphemeralClient()

    # Create the collection
    collection = chroma_client.get_or_create_collection(
        name="esl_knowledge_base"
    )

    # Knowledge base folder paths
    base_path = "knowledge_base"
    layers = {
        "layer1": os.path.join(base_path, "layer1"),
        "layer2": os.path.join(base_path, "layer2"),
        "layer3": os.path.join(base_path, "layer3")
    }

    document_count = 0

    for layer_name, layer_path in layers.items():

        # Get all .txt files in this layer, sorted
        files = [f for f in os.listdir(layer_path) if f.endswith(".txt")]
        files.sort()

        for filename in files:

            file_path = os.path.join(layer_path, filename)

            # Read document content
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Create unique ID from filename
            doc_id = filename.replace(".txt", "")

            # Create embedding using OpenAI
            embedding_response = client.embeddings.create(
                model="text-embedding-3-small",
                input=content
            )
            embedding = embedding_response.data[0].embedding

            # Store in ChromaDB
            collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[{
                    "layer": layer_name,
                    "filename": filename,
                    "source": file_path
                }]
            )

            document_count += 1
            print(f"  Loaded: {filename} ({layer_name})")

    print(f"ChromaDB ready — {document_count} documents loaded.")
    return collection


# Load the collection — builds automatically on first run
collection = load_chroma_collection()

# ============================================================
# SECTION 2 — SYSTEM PROMPT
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
# SECTION 3 — RAG RETRIEVAL FUNCTION
# ============================================================
# Searches ChromaDB for documents relevant to the learner's
# message and returns them as a formatted string for
# injection into GPT-4's context.

def retrieve_relevant_documents(user_message, n_results=5):
    """
    Takes the learner's message as a string.
    Returns a formatted string of the most relevant
    knowledge base documents to inject into GPT-4's context.
    """

    # Convert the user message into a vector embedding
    embedding_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=user_message
    )
    query_vector = embedding_response.data[0].embedding

    # Search ChromaDB for the most similar documents
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas"]
    )

    # Format the retrieved documents into a readable string
    retrieved_docs = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]

    if not retrieved_docs:
        return "No relevant documents found in knowledge base."

    formatted_context = "RETRIEVED KNOWLEDGE BASE DOCUMENTS:\n"
    formatted_context += "=" * 50 + "\n"

    for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metadata)):
        formatted_context += f"\nDOCUMENT {i+1}"
        formatted_context += f" | Source: {meta.get('filename', 'unknown')}"
        formatted_context += f" | Layer: {meta.get('layer', 'unknown')}\n"
        formatted_context += "-" * 40 + "\n"
        formatted_context += doc + "\n"

    formatted_context += "=" * 50 + "\n"
    formatted_context += "Use the above documents to inform your response.\n"

    return formatted_context

# ============================================================
# SECTION 4 — TTS FUNCTION (ENGLISH)
# ============================================================
# Converts the tutor's English response into spoken audio.
# Uses the "nova" voice — warm and clear, suits a tutor role.

def text_to_speech_english(text):
    """
    Takes an English text string.
    Returns audio bytes (MP3) for st.audio() to play.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text
    )
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes

# ============================================================
# SECTION 5 — TTS FUNCTION (KOREAN)
# ============================================================
# Converts the Korean translation into spoken audio.
# Uses the "shimmer" voice — softer tone, suits Korean delivery.
# OpenAI TTS supports Korean text natively.

def text_to_speech_korean(text):
    """
    Takes a Korean text string.
    Returns audio bytes (MP3) for st.audio() to play.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="shimmer",
        input=text
    )
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes

# ============================================================
# SECTION 6 — STT FUNCTION (ENGLISH)
# ============================================================
# Transcribes the learner's recorded English speech to text.
# Uses OpenAI Whisper (whisper-1).
# Language is set to "en" — the learner practises English.

def speech_to_text(audio_bytes):
    """
    Takes audio bytes from st.audio_input().
    Returns a transcribed English text string.
    """
    audio_file = io.BytesIO(audio_bytes.getvalue())
    audio_file.name = "audio.wav"

    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        language="en"
    )
    return transcript.text

# ============================================================
# SECTION 7 — KOREAN TRANSLATION FUNCTION
# ============================================================

def translate_to_korean(english_text):
    """
    Translates the tutor's English response into Korean.
    Preserves English example sentences as-is.
    """
    translation_response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role": "system",
                "content": """You are a professional Korean translator
                specialising in educational content.
                Translate the following English ESL tutor response
                into natural, clear Korean.
                Preserve all English example sentences exactly
                as they are — do not translate English examples.
                Only translate the explanatory and instructional text."""
            },
            {
                "role": "user",
                "content": english_text
            }
        ]
    )
    return translation_response.choices[0].message.content

# ============================================================
# SECTION 8 — PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ESL Tutor — System B",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ESL Tutor — System B")
st.caption("RAG-Based Domain-Specific System | Korean L1 Learner Support")
st.divider()

# ============================================================
# SECTION 9 — SESSION STATE INITIALISATION
# ============================================================
# tts_audio_english: English audio keyed by message index
# tts_audio_korean:  Korean audio keyed by message index
# last_stt_text:     tracks last STT result to avoid reprocessing

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]
    st.session_state.show_greeting = True
    st.session_state.korean_translations = {}
    st.session_state.tts_audio_english = {}
    st.session_state.tts_audio_korean = {}
    st.session_state.last_stt_text = ""
else:
    st.session_state.show_greeting = False

# ============================================================
# SECTION 10 — OPENING GREETING
# ============================================================
# RAG is used even for the greeting — we retrieve documents
# relevant to a session opening so GPT-4 starts with context.

if st.session_state.show_greeting:

    with st.spinner("Your tutor is getting ready..."):

        # Retrieve documents relevant to session opening
        opening_context = retrieve_relevant_documents(
            "ESL tutor session opening Korean L1 learner introduction"
        )

        # Build messages with retrieved context injected
        greeting_messages = [
            {
                "role": "system",
                "content": opening_context + "\n\n" + SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": "Please begin the session with your opening greeting."
            }
        ]

        greeting_response = client.chat.completions.create(
            model="gpt-4",
            messages=greeting_messages
        )
        greeting = greeting_response.choices[0].message.content

    with st.spinner("Translating to Korean..."):
        korean_greeting = translate_to_korean(greeting)

    with st.spinner("Generating English audio..."):
        greeting_audio_en = text_to_speech_english(greeting)

    with st.spinner("Generating Korean audio..."):
        greeting_audio_ko = text_to_speech_korean(korean_greeting)

    st.session_state.messages.append({
        "role": "assistant",
        "content": greeting
    })
    st.session_state.korean_translations[1] = korean_greeting
    st.session_state.tts_audio_english[1] = greeting_audio_en
    st.session_state.tts_audio_korean[1] = greeting_audio_ko

# ============================================================
# SECTION 11 — DISPLAY CONVERSATION HISTORY
# ============================================================
# Korean column: Korean text + Korean audio player
# English column: English text + English audio player

for i, message in enumerate(st.session_state.messages[1:]):
    actual_index = i + 1

    if message["role"] == "assistant":
        with st.chat_message("assistant", avatar="👩‍🏫"):
            col_korean, col_english = st.columns(2)

            # ── Korean column ──────────────────────────────
            with col_korean:
                st.markdown("🇰🇷 **한국어 번역 (Korean Translation)**")
                korean_text = st.session_state.korean_translations.get(
                    actual_index,
                    "*(Translation unavailable)*"
                )
                st.info(korean_text)

                # Korean audio player
                korean_audio = st.session_state.tts_audio_korean.get(
                    actual_index
                )
                if korean_audio is not None:
                    st.markdown("🔊 **한국어 듣기 (Listen in Korean):**")
                    korean_audio.seek(0)
                    st.audio(korean_audio, format="audio/mp3")

            # ── English column ─────────────────────────────
            with col_english:
                st.markdown("🇬🇧 **English**")
                st.markdown(message["content"])

                # English audio player
                english_audio = st.session_state.tts_audio_english.get(
                    actual_index
                )
                if english_audio is not None:
                    st.markdown("🔊 **Listen to tutor:**")
                    english_audio.seek(0)
                    st.audio(english_audio, format="audio/mp3")

    elif message["role"] == "user":
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(message["content"])

# ============================================================
# SECTION 12 — SPEECH INPUT (STT)
# ============================================================

st.markdown("---")
st.markdown("🎤 **Speak your message** *(or type below)*")

audio_input = st.audio_input("Click to record your English")

stt_result = ""
if audio_input is not None:
    with st.spinner("Transcribing your speech..."):
        stt_result = speech_to_text(audio_input)
    if stt_result:
        st.success(f"🎤 Transcribed: *\"{stt_result}\"*")

# ============================================================
# SECTION 13 — TEXT INPUT AND RAG RESPONSE GENERATION
# ============================================================
# RAG pipeline runs on every user message —
# whether spoken (via STT) or typed.

user_input = st.chat_input("Type your message here...")

# Use STT result if new, otherwise use typed input
if stt_result and stt_result != st.session_state.last_stt_text:
    final_input = stt_result
    st.session_state.last_stt_text = stt_result
elif user_input:
    final_input = user_input
else:
    final_input = None

if final_input:

    # Display user message
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(final_input)

    # Add to conversation history
    st.session_state.messages.append({
        "role": "user",
        "content": final_input
    })

    # ----------------------------------------------------------
    # RAG STEP — Retrieve relevant documents from ChromaDB
    # ----------------------------------------------------------
    with st.spinner("Searching knowledge base..."):
        retrieved_context = retrieve_relevant_documents(final_input)

    # ----------------------------------------------------------
    # BUILD AUGMENTED MESSAGES WITH RETRIEVED CONTEXT
    # ----------------------------------------------------------
    # Retrieved documents injected as first system message,
    # followed by main system prompt,
    # followed by full conversation history.

    augmented_messages = [
        {
            "role": "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]

    # Add conversation history (skip index 0 — original system prompt)
    for message in st.session_state.messages[1:]:
        augmented_messages.append(message)

    # ----------------------------------------------------------
    # CALL GPT-4 WITH AUGMENTED CONTEXT
    # ----------------------------------------------------------
    with st.spinner("Tutor is thinking..."):
        response = client.chat.completions.create(
            model="gpt-4",
            messages=augmented_messages
        )

    reply = response.choices[0].message.content

    # ----------------------------------------------------------
    # TRANSLATE, GENERATE AUDIO, DISPLAY
    # ----------------------------------------------------------
    with st.spinner("Translating to Korean..."):
        korean_reply = translate_to_korean(reply)

    with st.spinner("Generating English audio..."):
        reply_audio_en = text_to_speech_english(reply)

    with st.spinner("Generating Korean audio..."):
        reply_audio_ko = text_to_speech_korean(korean_reply)

    # Store everything in session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": reply
    })

    new_index = len(st.session_state.messages) - 1
    st.session_state.korean_translations[new_index] = korean_reply
    st.session_state.tts_audio_english[new_index] = reply_audio_en
    st.session_state.tts_audio_korean[new_index] = reply_audio_ko

    # Display response in two-column layout
    with st.chat_message("assistant", avatar="👩‍🏫"):
        col_korean, col_english = st.columns(2)

        with col_korean:
            st.markdown("🇰🇷 **한국어 번역 (Korean Translation)**")
            st.info(korean_reply)
            st.markdown("🔊 **한국어 듣기 (Listen in Korean):**")
            reply_audio_ko.seek(0)
            st.audio(reply_audio_ko, format="audio/mp3")

        with col_english:
            st.markdown("🇬🇧 **English**")
            st.markdown(reply)
            st.markdown("🔊 **Listen to tutor:**")
            reply_audio_en.seek(0)
            st.audio(reply_audio_en, format="audio/mp3")
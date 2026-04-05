# system_b.py
# Author: M Currie
# Version: 1.2c
# Updated: 22/03/2026
# ============================================================
# SYSTEM B — RAG-Based Domain-Specific Adaptive System
# GPT-4 + ChromaDB Knowledge Base (RAG Pipeline)
# Interface: Streamlit chat window
# Features: TTS English + TTS Korean + STT English
# ============================================================

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import chromadb
import io

load_dotenv()

# ============================================================
# API KEY — supports both local .env and Streamlit Cloud secrets
# ============================================================

def get_api_key():
    """
    Figures out where to pull the OpenAI API key from depending
    on the environment we're running in.

    On Streamlit Cloud the key lives in st.secrets, which is set
    up through the Streamlit dashboard. Locally it comes from the
    .env file via python-dotenv. We try Cloud first and fall back
    to .env if that fails — means the same code works in both places
    without having to change anything between deployments.

    Returns:
        str: The OpenAI API key.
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
    Creates the OpenAI client and caches it for the session lifetime.

    Without the cache, Streamlit would create a new client object on
    every single rerun — which happens constantly as users interact
    with the UI. The @st.cache_resource decorator makes sure we only
    initialise it once and then reuse the same instance throughout.

    Returns:
        OpenAI: A configured OpenAI client instance.
    """
    return OpenAI(api_key=get_api_key())


client = get_openai_client()


# ============================================================
# SECTION 1 — CONNECT TO CHROMADB
# ============================================================

@st.cache_resource
def load_chroma_collection():
    """
    Builds the ChromaDB vector collection from the knowledge_base/ documents
    and caches it so it only runs once per session.

    We use EphemeralClient here rather than a persistent client because
    Streamlit Cloud doesn't give us reliable disk write access — everything
    needs to live in memory. That means the collection gets rebuilt from
    scratch each time the app cold-starts, but since it's cached with
    @st.cache_resource, it won't rebuild on every user interaction.

    The function walks through three layer folders (layer1, layer2, layer3)
    inside knowledge_base/, reads each .txt file, generates an OpenAI
    embedding for it, and stores both the embedding and the raw text in
    ChromaDB. The layer structure lets us tag documents by complexity
    level so we know where each one came from.

    Returns:
        chromadb.Collection: The fully loaded ChromaDB collection,
                             ready to query.
    """
    print("Building ChromaDB collection from knowledge base...")

    # EphemeralClient keeps everything in memory — no disk writes needed,
    # which is important for compatibility with Streamlit Cloud
    chroma_client = chromadb.EphemeralClient()

    # Create (or retrieve if somehow it already exists) our collection
    collection = chroma_client.get_or_create_collection(
        name="esl_knowledge_base"
    )

    # Set up the paths to each knowledge layer folder
    base_path = "knowledge_base"
    layers = {
        "layer1": os.path.join(base_path, "layer1"),
        "layer2": os.path.join(base_path, "layer2"),
        "layer3": os.path.join(base_path, "layer3")
    }

    document_count = 0

    for layer_name, layer_path in layers.items():

        # Grab all .txt files in this layer and sort them for consistency
        files = [f for f in os.listdir(layer_path) if f.endswith(".txt")]
        files.sort()

        for filename in files:
            file_path = os.path.join(layer_path, filename)

            # Read the document text
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Use the filename (minus .txt) as the unique document ID
            doc_id = filename.replace(".txt", "")

            # Generate the vector embedding for this document
            embedding_response = client.embeddings.create(
                model="text-embedding-3-small",
                input=content
            )
            embedding = embedding_response.data[0].embedding

            # Add the document, its embedding, and metadata to ChromaDB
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


# Build the collection on startup — cached after the first run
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

def retrieve_relevant_documents(user_message, n_results=5):
    """
    Takes the learner's message, converts it to a vector embedding,
    and searches ChromaDB for the most semantically similar documents.

    The idea is that whatever the learner writes — whether it's a
    question, a practice sentence, or a correction request — we pull
    back the knowledge base documents that are most relevant to it.
    Those documents then get injected into GPT-4's context window
    before the main system prompt, so the model has precise, curated
    information to draw from rather than relying purely on its training.

    The formatted string return value is designed to slot directly into
    a system message, so the formatting is kept clear and structured
    so GPT can parse it easily.

    Args:
        user_message (str): The learner's input text to search against.
        n_results (int): Number of documents to retrieve. Defaults to 5.

    Returns:
        str: A formatted string containing the retrieved documents,
             ready to inject as a system message into GPT-4's context.
    """
    # Embed the user's message using the same model we used to index documents —
    # they need to match for the similarity search to work correctly
    embedding_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=user_message
    )
    query_vector = embedding_response.data[0].embedding

    # Query ChromaDB for the closest matching documents
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas"]
    )

    retrieved_docs = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]

    # Graceful fallback if the collection is empty or query returns nothing
    if not retrieved_docs:
        return "No relevant documents found in knowledge base."

    # Build a clearly structured block of text for GPT to read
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
# SECTION 4 — TTS FUNCTION (ENGLISH)
# ============================================================

def text_to_speech_english(text):
    """
    Converts an English text string into spoken audio using OpenAI's TTS API.

    Using 'nova' here because it has a warm, clear quality that suits a
    tutoring context — it sounds like an actual person rather than a
    generic assistant voice. The audio comes back as raw bytes so we
    wrap it in BytesIO to make it compatible with st.audio().

    Args:
        text (str): The English text to convert to speech.

    Returns:
        io.BytesIO: MP3 audio data ready for st.audio() playback.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",   # warm and clear — good fit for a tutor persona
        input=text
    )

    # Wrap in BytesIO so Streamlit can seek and play it
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes


# ============================================================
# SECTION 5 — TTS FUNCTION (KOREAN)
# ============================================================

def text_to_speech_korean(text):
    """
    Converts a Korean text string into spoken audio using OpenAI's TTS API.

    We deliberately use a different voice ('shimmer') from the English TTS
    so the learner can immediately tell which audio player is which when
    both appear on screen at the same time. OpenAI's TTS handles Korean
    natively so there's no extra preprocessing or language tagging needed.

    Args:
        text (str): The Korean text to convert to speech.

    Returns:
        io.BytesIO: MP3 audio data ready for st.audio() playback.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="shimmer",    # different from English so the two are clearly distinct
        input=text
    )

    # Same BytesIO wrapping as the English version
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes


# ============================================================
# SECTION 6 — STT FUNCTION (ENGLISH)
# ============================================================

def speech_to_text(audio_bytes):
    """
    Transcribes a recorded audio clip into English text using OpenAI Whisper.

    Whisper needs a named file-like object so it can detect the audio format,
    so we attach a .wav extension to the BytesIO buffer before passing it over.
    Language is locked to English ('en') deliberately — this is a speaking
    practice tool and we don't want Whisper detecting Korean if the learner's
    accent or pronunciation is heavily influenced by their L1.

    Args:
        audio_bytes: The raw audio data from st.audio_input().

    Returns:
        str: The transcribed English text from the learner's recording.
    """
    # Give the buffer a filename so Whisper knows what format to expect
    audio_file = io.BytesIO(audio_bytes.getvalue())
    audio_file.name = "audio.wav"

    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        language="en"   # force English to avoid L1 misdetection
    )
    return transcript.text


# ============================================================
# SECTION 7 — KOREAN TRANSLATION FUNCTION
# ============================================================

def translate_to_korean(english_text):
    """
    Translates the tutor's English response into natural Korean using GPT-4.

    The tricky part here is that ESL tutor responses always contain English
    example sentences — things like 'You should say: "I have been studying"'.
    Those quoted examples need to stay in English so the learner can actually
    read and learn from them. The system prompt passed to GPT handles that
    distinction, telling it to only translate the instructional text and leave
    English examples untouched.

    Args:
        english_text (str): The English tutor response to translate.

    Returns:
        str: Korean translation with English example sentences preserved.
    """
    translation_response = client.chat.completions.create(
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
# Streamlit reruns the entire script on every user interaction,
# so session_state is how we keep data alive between those reruns.
# This block only runs on the very first load — after that the
# 'messages' key already exists and we skip straight to the else.
#
# messages:              full conversation history sent to GPT-4
# show_greeting:         flag so we only generate the opening message once
# korean_translations:   Korean text keyed by message index
# tts_audio_english:     English audio buffers keyed by message index
# tts_audio_korean:      Korean audio buffers keyed by message index
# last_stt_text:         tracks the last STT transcription to avoid reprocessing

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
    # Already initialised — don't show the greeting again
    st.session_state.show_greeting = False


# ============================================================
# SECTION 10 — OPENING GREETING
# ============================================================
# Only fires once on the very first load. Unlike System A, we run
# the RAG pipeline even for the greeting so GPT starts the session
# with relevant context already in place rather than working cold.
# Everything gets stored in session_state so it persists and
# doesn't get regenerated on subsequent reruns.

if st.session_state.show_greeting:

    with st.spinner("Your tutor is getting ready..."):

        # Pull documents relevant to a session opening so GPT has
        # something useful to reference right from the first message
        opening_context = retrieve_relevant_documents(
            "ESL tutor session opening Korean L1 learner introduction"
        )

        # Inject retrieved context before the system prompt —
        # GPT reads top to bottom so context first, instructions second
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

    # Store the greeting at index 1 (index 0 is the system prompt)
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
# Loops through everything after the system prompt (index 0) and
# renders each message. Assistant messages get a two-column layout:
# Korean on the left, English on the right — each with its own
# audio player. User messages are rendered simply as chat bubbles.

for i, message in enumerate(st.session_state.messages[1:]):
    actual_index = i + 1  # offset by 1 to account for the system prompt at index 0

    if message["role"] == "assistant":
        with st.chat_message("assistant", avatar="👩‍🏫"):
            col_korean, col_english = st.columns(2)

            # ── Korean column ──────────────────────────────
            with col_korean:
                st.markdown("🇰🇷 **한국어 번역 (Korean Translation)**")

                # Fall back gracefully if the translation wasn't stored
                korean_text = st.session_state.korean_translations.get(
                    actual_index,
                    "*(Translation unavailable)*"
                )
                st.info(korean_text)

                # Only render the player if audio was actually generated
                korean_audio = st.session_state.tts_audio_korean.get(actual_index)
                if korean_audio is not None:
                    st.markdown("🔊 **한국어 듣기 (Listen in Korean):**")
                    korean_audio.seek(0)    # rewind before playing
                    st.audio(korean_audio, format="audio/mp3")

            # ── English column ─────────────────────────────
            with col_english:
                st.markdown("🇬🇧 **English**")
                st.markdown(message["content"])

                # Same pattern — guard against missing audio
                english_audio = st.session_state.tts_audio_english.get(actual_index)
                if english_audio is not None:
                    st.markdown("🔊 **Listen to tutor:**")
                    english_audio.seek(0)   # rewind before playing
                    st.audio(english_audio, format="audio/mp3")

    elif message["role"] == "user":
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(message["content"])


# ============================================================
# SECTION 12 — SPEECH INPUT (STT)
# ============================================================
# Gives the learner a mic button to record spoken English.
# The recording goes to Whisper, gets transcribed, and is shown
# on screen as a confirmation before being passed into the
# input handling logic in Section 13.

st.markdown("---")
st.markdown("🎤 **Speak your message** *(or type below)*")

audio_input = st.audio_input("Click to record your English")

stt_result = ""
if audio_input is not None:
    with st.spinner("Transcribing your speech..."):
        stt_result = speech_to_text(audio_input)

    if stt_result:
        st.success(f'🎤 Transcribed: *"{stt_result}"*')


# ============================================================
# SECTION 13 — TEXT INPUT AND RAG RESPONSE GENERATION
# ============================================================
# This is where the full RAG pipeline runs for every user turn.
# STT input takes priority over typed input if it's new content.
# We track the last STT result so Streamlit's reruns don't cause
# the same recording to get processed multiple times.

user_input = st.chat_input("Type your message here...")

# Prefer STT output if it's something we haven't processed yet
if stt_result and stt_result != st.session_state.last_stt_text:
    final_input = stt_result
    st.session_state.last_stt_text = stt_result  # mark as seen so we don't reprocess
elif user_input:
    final_input = user_input
else:
    final_input = None

if final_input:

    # Show the user's message straight away so the UI feels responsive
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(final_input)

    # Add to history before the GPT call so the full context is up to date
    st.session_state.messages.append({
        "role": "user",
        "content": final_input
    })

    # ----------------------------------------------------------
    # RAG STEP — retrieve the most relevant knowledge base docs
    # ----------------------------------------------------------
    # Every user message triggers a fresh retrieval — the learner's
    # input is embedded and matched against the knowledge base so GPT
    # always gets context that's specific to what was just said
    with st.spinner("Searching knowledge base..."):
        retrieved_context = retrieve_relevant_documents(final_input)

    # ----------------------------------------------------------
    # BUILD AUGMENTED MESSAGE LIST
    # ----------------------------------------------------------
    # Structure: retrieved context → system prompt → conversation history
    # The retrieved docs go first so GPT sees them before the instructions,
    # which tends to produce better grounded responses

    augmented_messages = [
        {
            "role": "system",
            "content": retrieved_context + "\n\n" + SYSTEM_PROMPT
        }
    ]

    # Append full conversation history, skipping index 0 (the base system prompt
    # we stored at init — we've replaced it with the augmented version above)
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
    # TRANSLATE, GENERATE AUDIO, STORE, DISPLAY
    # ----------------------------------------------------------
    with st.spinner("Translating to Korean..."):
        korean_reply = translate_to_korean(reply)

    with st.spinner("Generating English audio..."):
        reply_audio_en = text_to_speech_english(reply)

    with st.spinner("Generating Korean audio..."):
        reply_audio_ko = text_to_speech_korean(korean_reply)

    # Store everything in session_state before rendering so it's
    # available when the history loop rerenders on the next interaction
    st.session_state.messages.append({
        "role": "assistant",
        "content": reply
    })

    new_index = len(st.session_state.messages) - 1
    st.session_state.korean_translations[new_index] = korean_reply
    st.session_state.tts_audio_english[new_index] = reply_audio_en
    st.session_state.tts_audio_korean[new_index] = reply_audio_ko

    # Render the new response immediately in the two-column layout
    with st.chat_message("assistant", avatar="👩‍🏫"):
        col_korean, col_english = st.columns(2)

        with col_korean:
            st.markdown("🇰🇷 **한국어 번역 (Korean Translation)**")
            st.info(korean_reply)
            st.markdown("🔊 **한국어 듣기 (Listen in Korean):**")
            reply_audio_ko.seek(0)  # rewind before playing
            st.audio(reply_audio_ko, format="audio/mp3")

        with col_english:
            st.markdown("🇬🇧 **English**")
            st.markdown(reply)
            st.markdown("🔊 **Listen to tutor:**")
            reply_audio_en.seek(0)  # rewind before playing
            st.audio(reply_audio_en, format="audio/mp3")
# system_a.py
# Author: M Currie
# Version: 1.2c
# Updated: 22/03/2026
# ============================================================
# SYSTEM A — Prompt-Engineered General Purpose LLM
# GPT-4 + System Prompt only (no RAG, no knowledge base)
# Interface: Streamlit chat window
# Features: TTS English + TTS Korean + STT English
# ============================================================

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import io

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ============================================================
# SECTION 1 — SYSTEM PROMPT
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

Use this knowledge to interpret learner
errors accurately and provide responses
that address the underlying L1 cause of
each error, not just the surface form.

════════════════════════════════════════════════════

PEDAGOGICAL APPROACH:

1. FEEDBACK STYLE:
- Always provide DIRECT, SPECIFIC, and
  CONSTRUCTIVE feedback
- DO NOT default to generic praise
  or vague encouragement
- DO NOT say things like "Great job!"
  or "That's almost right!" without
  providing specific, actionable correction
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
- Do not overwhelm the learner —
  if there are many errors,
  focus on the 2-3 most important ones
  and note that others exist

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
- When addressing pragmatic errors,
  explain differences as cross-cultural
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
# SECTION 2 — TTS FUNCTION (ENGLISH)
# ============================================================

def text_to_speech_english(text):
    """
    Converts an English text string into spoken audio using OpenAI's TTS API.

    I'm using the 'nova' voice here because it sounds warm and clear —
    feels like an actual tutor rather than a robot reading text out loud.
    The response comes back as raw bytes, so we wrap it in a BytesIO
    object so Streamlit's st.audio() can handle it directly.

    Args:
        text (str): The English text to be spoken.

    Returns:
        io.BytesIO: MP3 audio data ready for st.audio() playback.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",   # nova works well for a tutor — friendly but clear
        input=text
    )

    # Wrap the raw bytes in a BytesIO buffer so we can seek and replay it
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes


# ============================================================
# SECTION 3 — TTS FUNCTION (KOREAN)
# ============================================================

def text_to_speech_korean(text):
    """
    Converts a Korean text string into spoken audio using OpenAI's TTS API.

    Using 'shimmer' instead of 'nova' here so the learner can clearly
    tell the difference between the English and Korean audio players —
    helps avoid any confusion when both are on screen at the same time.
    OpenAI's TTS handles Korean text natively, so no extra preprocessing needed.

    Args:
        text (str): The Korean text to be spoken.

    Returns:
        io.BytesIO: MP3 audio data ready for st.audio() playback.
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice="shimmer",    # different voice from English to keep the two distinct
        input=text
    )

    # Same BytesIO wrapping as the English version
    audio_bytes = io.BytesIO(response.content)
    return audio_bytes


# ============================================================
# SECTION 4 — STT FUNCTION (ENGLISH)
# ============================================================

def speech_to_text(audio_bytes):
    """
    Transcribes a recorded audio clip into English text using OpenAI Whisper.

    Whisper needs a named file object to figure out the format, so we attach
    a .wav name to the BytesIO buffer before sending it over. Language is
    locked to English ('en') since this is an ESL speaking practice tool —
    we don't want Whisper guessing Korean if the learner's accent is strong.

    Args:
        audio_bytes: The audio data captured from st.audio_input().

    Returns:
        str: The transcribed English text from the learner's speech.
    """
    # Wrap audio in BytesIO and give it a filename so Whisper knows the format
    audio_file = io.BytesIO(audio_bytes.getvalue())
    audio_file.name = "audio.wav"

    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        language="en"   # force English — avoids misdetection with Korean accents
    )
    return transcript.text


# ============================================================
# SECTION 5 — KOREAN TRANSLATION FUNCTION
# ============================================================

def translate_to_korean(english_text):
    """
    Translates the tutor's English response into natural Korean using GPT-4.

    The key thing here is that we don't want English example sentences
    getting translated — if the tutor writes 'You should say: "I have been
    studying"', that quoted English needs to stay in English so the learner
    can read it. The system prompt passed to GPT handles that instruction.

    Args:
        english_text (str): The English tutor response to translate.

    Returns:
        str: The translated Korean text, with English examples preserved.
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
# SECTION 6 — PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ESL Tutor — System A",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ESL Tutor — System A")
st.caption("Prompt-Engineered GPT-4 | Korean L1 Learner Support")
st.divider()

# ============================================================
# SECTION 7 — SESSION STATE INITIALISATION
# ============================================================
# Only runs on the very first load — sets up all the storage we need
# across the session. Streamlit reruns the whole script on every
# interaction, so session_state is how we keep things persistent.
#
# messages:              the full conversation history sent to GPT
# show_greeting:         flag so we only generate the opening greeting once
# korean_translations:   dict of Korean translations keyed by message index
# tts_audio_english:     dict of English audio buffers keyed by message index
# tts_audio_korean:      dict of Korean audio buffers keyed by message index
# last_stt_text:         tracks the last STT result so we don't reprocess it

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
    # Session already exists — don't show the greeting again
    st.session_state.show_greeting = False

# ============================================================
# SECTION 8 — OPENING GREETING
# ============================================================
# This only fires on the very first run. We ask GPT to generate
# the opening greeting, translate it, and produce audio for both
# languages. Everything gets stored in session_state so it
# persists across reruns and doesn't get regenerated.

if st.session_state.show_greeting:
    with st.spinner("Your tutor is getting ready..."):
        greeting_response = client.chat.completions.create(
            model="gpt-4",
            messages=st.session_state.messages + [
                {
                    "role": "user",
                    "content": "Please begin the session with your opening greeting."
                }
            ]
        )
        greeting = greeting_response.choices[0].message.content

    with st.spinner("Translating to Korean..."):
        korean_greeting = translate_to_korean(greeting)

    with st.spinner("Generating English audio..."):
        greeting_audio_en = text_to_speech_english(greeting)

    with st.spinner("Generating Korean audio..."):
        greeting_audio_ko = text_to_speech_korean(korean_greeting)

    # Store the greeting as the first real assistant message (index 1,
    # since index 0 is the system prompt)
    st.session_state.messages.append({
        "role": "assistant",
        "content": greeting
    })
    st.session_state.korean_translations[1] = korean_greeting
    st.session_state.tts_audio_english[1] = greeting_audio_en
    st.session_state.tts_audio_korean[1] = greeting_audio_ko

# ============================================================
# SECTION 9 — DISPLAY CONVERSATION HISTORY
# ============================================================
# Loops through everything after the system prompt (index 0) and
# renders each message. Assistant messages get a two-column layout:
# Korean on the left, English on the right — each with their own
# audio player underneath.

for i, message in enumerate(st.session_state.messages[1:]):
    actual_index = i + 1  # offset by 1 to skip the system prompt at index 0

    if message["role"] == "assistant":
        with st.chat_message("assistant", avatar="👩‍🏫"):
            col_korean, col_english = st.columns(2)

            # ── Korean column ──────────────────────────────
            with col_korean:
                st.markdown("🇰🇷 **한국어 번역 (Korean Translation)**")

                # Pull the stored Korean text — fall back gracefully if missing
                korean_text = st.session_state.korean_translations.get(
                    actual_index,
                    "*(Translation unavailable)*"
                )
                st.info(korean_text)

                # Only show the audio player if audio was actually generated
                korean_audio = st.session_state.tts_audio_korean.get(actual_index)
                if korean_audio is not None:
                    st.markdown("🔊 **한국어 듣기 (Listen in Korean):**")
                    korean_audio.seek(0)   # rewind buffer before playing
                    st.audio(korean_audio, format="audio/mp3")

            # ── English column ─────────────────────────────
            with col_english:
                st.markdown("🇬🇧 **English**")
                st.markdown(message["content"])

                # Same pattern — only render player if audio exists
                english_audio = st.session_state.tts_audio_english.get(actual_index)
                if english_audio is not None:
                    st.markdown("🔊 **Listen to tutor:**")
                    english_audio.seek(0)  # rewind buffer before playing
                    st.audio(english_audio, format="audio/mp3")

    elif message["role"] == "user":
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(message["content"])

# ============================================================
# SECTION 10 — SPEECH INPUT (STT)
# ============================================================
# Gives the learner a mic button to record their spoken English.
# The audio gets sent to Whisper and the transcription is shown
# on screen before being passed into the main input logic below.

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
# SECTION 11 — TEXT INPUT AND RESPONSE GENERATION
# ============================================================
# STT input takes priority over typed input if it's new.
# We track the last STT result to avoid processing the same
# recording twice when Streamlit reruns the script.

user_input = st.chat_input("Type your message here...")

# Prefer STT if it produced something we haven't processed yet
if stt_result and stt_result != st.session_state.last_stt_text:
    final_input = stt_result
    st.session_state.last_stt_text = stt_result  # mark it as seen
elif user_input:
    final_input = user_input
else:
    final_input = None

if final_input:

    # Show the user's message immediately so the UI feels responsive
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(final_input)

    # Add it to the conversation history before sending to GPT
    st.session_state.messages.append({
        "role": "user",
        "content": final_input
    })

    # Send the full conversation history to GPT and get a reply
    with st.spinner("Tutor is thinking..."):
        response = client.chat.completions.create(
            model="gpt-4",
            messages=st.session_state.messages
        )

    reply = response.choices[0].message.content

    # Translate and generate audio for both languages in parallel spinners
    with st.spinner("Translating to Korean..."):
        korean_reply = translate_to_korean(reply)

    with st.spinner("Generating English audio..."):
        reply_audio_en = text_to_speech_english(reply)

    with st.spinner("Generating Korean audio..."):
        reply_audio_ko = text_to_speech_korean(korean_reply)

    # Store everything in session_state before rendering so it's
    # available if the user scrolls back up through the history
    st.session_state.messages.append({
        "role": "assistant",
        "content": reply
    })

    new_index = len(st.session_state.messages) - 1
    st.session_state.korean_translations[new_index] = korean_reply
    st.session_state.tts_audio_english[new_index] = reply_audio_en
    st.session_state.tts_audio_korean[new_index] = reply_audio_ko

    # Render the new assistant response immediately below the user message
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

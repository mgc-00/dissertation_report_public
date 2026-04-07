# system_a_chainlit.py
# Author: M Currie
# Version: 1.1 (Chainlit - Windows async fix)
# ============================================================
# SYSTEM A — Prompt-Engineered General-Purpose LLM
# GPT-4 + System Prompt only (no knowledge base)
# Interface: Chainlit chat window
# Features: TTS English + TTS Korean + STT English
# ============================================================

import asyncio
import sys

# ── Windows async fix ──────────────────────────────────────
# Chainlit uses anyio which conflicts with the default Windows
# event loop policy. This must be set before anything else runs.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import chainlit as cl
from openai import AsyncOpenAI   # ← AsyncOpenAI not OpenAI
from dotenv import load_dotenv
import os
import io

load_dotenv()


# ============================================================
# API KEY
# ============================================================

def get_api_key():
    """
    Pulls the OpenAI API key from environment.
    Tries Chainlit/system environment first, then .env file.
    """
    return os.getenv("OPENAI_API_KEY")


# ============================================================
# OPENAI ASYNC CLIENT
# ============================================================

# AsyncOpenAI allows us to use await on all API calls,
# which is required inside Chainlit's async handler functions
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
# TTS — ENGLISH (async)
# ============================================================

async def text_to_speech_english(text):
    """
    Converts English text to speech using OpenAI TTS (nova voice).
    Async because it runs inside Chainlit's async handlers.
    Returns a BytesIO MP3 buffer.
    """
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
    """
    Converts Korean text to speech using OpenAI TTS (shimmer voice).
    Async because it runs inside Chainlit's async handlers.
    Returns a BytesIO MP3 buffer.
    """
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
    """
    Transcribes English audio using OpenAI Whisper.
    Async because it runs inside Chainlit's async handlers.
    Returns the transcribed string.
    """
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
    """
    Translates the tutor's English response to Korean using GPT-4.
    English example sentences are preserved untranslated.
    Async because it runs inside Chainlit's async handlers.
    """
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
# ON CHAT START — fires once when a user opens the app
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    """
    Runs once when a new chat session begins.
    Initialises conversation history and sends the opening greeting.
    """

    # Initialise conversation history in Chainlit session storage
    cl.user_session.set("messages", [
        {"role": "system", "content": SYSTEM_PROMPT}
    ])

    # ── Generate opening greeting ──────────────────────────
    async with cl.Step(name="Generating opening greeting..."):
        greeting_response = await client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Please begin the session with your opening greeting."}
            ]
        )
    greeting = greeting_response.choices[0].message.content

    # ── Translate to Korean ────────────────────────────────
    async with cl.Step(name="Translating to Korean..."):
        korean_greeting = await translate_to_korean(greeting)

    # ── Generate audio ─────────────────────────────────────
    async with cl.Step(name="Generating audio..."):
        audio_en = await text_to_speech_english(greeting)
        audio_ko = await text_to_speech_korean(korean_greeting)

    # ── Build and send the message ─────────────────────────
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
        author="👩‍🏫 ESL Tutor"
    ).send()

    # Store the greeting in conversation history
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": greeting})
    cl.user_session.set("messages", messages)


# ============================================================
# ON MESSAGE — fires every time the user sends a message
# ============================================================

@cl.on_message
async def on_message(message: cl.Message):
    """
    Runs every time the user sends a message.
    Handles both typed text and voice recordings.
    """

    user_text = message.content

    # ── Check for audio attachment (STT) ───────────────────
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

    # ── Update conversation history ────────────────────────
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": user_text})
    cl.user_session.set("messages", messages)

    # ── Call GPT-4 ─────────────────────────────────────────
    async with cl.Step(name="Tutor is thinking..."):
        response = await client.chat.completions.create(
            model="gpt-4",
            messages=messages
        )
    reply = response.choices[0].message.content

    # ── Translate to Korean ────────────────────────────────
    async with cl.Step(name="Translating to Korean..."):
        korean_reply = await translate_to_korean(reply)

    # ── Generate audio ─────────────────────────────────────
    async with cl.Step(name="Generating audio..."):
        audio_en = await text_to_speech_english(reply)
        audio_ko = await text_to_speech_korean(korean_reply)

    # ── Build and send the response ────────────────────────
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
        author="👩‍🏫 ESL Tutor"
    ).send()

    # ── Store assistant reply in history ───────────────────
    messages = cl.user_session.get("messages")
    messages.append({"role": "assistant", "content": reply})
    cl.user_session.set("messages", messages)
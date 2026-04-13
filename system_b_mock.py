# system_b_mock.py
# Author: M Currie
# Version: 1.3
# ============================================================
# SYSTEM B — Mock Version for UI Testing
# No OpenAI API calls — no tokens used
# No FAISS loading — no embedding files needed
# Run with: chainlit run system_b_mock.py
# ============================================================

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import chainlit as cl
import base64


# ============================================================
# TUTOR IDENTITY
# ============================================================

TUTOR_NAME = "Tutor 2"


# ============================================================
# HEADER ELEMENTS — flags
# ============================================================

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
# MOCK CONTENT
# ============================================================

MOCK_GREETING_EN = """Welcome! I'm Tutor 2, your English language tutor.

I'm here to help you improve your English and give you clear, honest feedback on your writing and speaking.

To get started, could you please introduce yourself in English? Tell me your name, how long you have been studying English, and what you find most difficult about English. Don't worry about making mistakes — that's exactly what I'm here to help with!"""

MOCK_GREETING_KO = """안녕하세요! 저는 영어 튜터 Tutor 2입니다.

영어 실력 향상을 위해 명확하고 솔직한 피드백을 드리겠습니다.

시작하기 위해, 영어로 자기소개를 해주시겠어요? 이름, 영어를 공부한 기간, 그리고 영어에서 가장 어렵다고 느끼는 점을 알려주세요. 실수를 걱정하지 마세요 — 그것이 바로 제가 도와드리기 위해 여기 있는 이유입니다!"""

MOCK_REPLY_EN = """Good attempt! Let's look at that sentence together.

**What you wrote:** "I go to school yesterday"

**What needs correcting:**

1. The verb tense is incorrect here. "Yesterday" tells us this happened in the past, so we need the past tense form of "go" — which is **went**.

2. No article is needed before "school" in this context — "go to school" is a fixed expression in English.

**Corrected sentence:** "I went to school yesterday."

**Why this happens:**
In Korean, verb tenses work differently — the base verb form can often be used alongside a time word like 어제 (yesterday) without the verb itself changing. In English, the verb must change its form to show that something happened in the past.

Could you try writing another sentence using a past tense verb?"""

MOCK_REPLY_KO = """잘 하셨어요! 그 문장을 함께 살펴봅시다.

**작성하신 문장:** "I go to school yesterday"

**수정이 필요한 부분:**

1. 동사 시제가 올바르지 않습니다. "Yesterday"는 과거를 나타내므로 "go"의 과거형인 **went**를 사용해야 합니다.

2. 이 문장에서 "school" 앞에는 관사가 필요하지 않습니다. "go to school"은 영어의 고정 표현입니다.

**수정된 문장:** "I went to school yesterday."

**이런 실수가 생기는 이유:**
한국어에서는 동사 시제가 다르게 작동합니다. 어제와 같은 시간 표현과 함께 기본 동사 형태를 사용할 수 있지만, 영어에서는 과거에 일어난 일을 나타내기 위해 동사 형태가 변해야 합니다.

과거 시제 동사를 사용하여 다른 문장을 작성해 보시겠어요?"""


# ============================================================
# SILENT AUDIO
# ============================================================

def get_silent_audio():
    """
    Returns a minimal valid MP3 as raw bytes.
    Zero API calls — zero tokens.
    """
    silent_mp3 = bytes([
        0xFF, 0xE3, 0x18, 0xC4, 0x00, 0x00, 0x00, 0x03,
        0x48, 0x00, 0x00, 0x00, 0x00, 0x4C, 0x41, 0x4D,
        0x45, 0x33, 0x2E, 0x31, 0x30, 0x30, 0x55, 0x55,
        0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
        0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
        0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
        0x55, 0x55, 0x55, 0x55
    ])
    return silent_mp3


# ============================================================
# LAYOUT HELPER — side-by-side — light theme
# ============================================================

def build_side_by_side(english_text, korean_text,
                       audio_ko_bytes, audio_en_bytes):
    """
    Side-by-side HTML table — light theme.
    Korean column: warm cream #fdf3e0
    English column: off-white #f5f2ee
    Amber borders and header text.
    """

    ko_b64 = base64.b64encode(audio_ko_bytes).decode("utf-8")
    en_b64 = base64.b64encode(audio_en_bytes).decode("utf-8")

    # Convert newlines to <br> tags so paragraph breaks show in HTML
    korean_html  = korean_text.replace("\n\n", "<br><br>").replace("\n", "<br>")
    english_html = english_text.replace("\n\n", "<br><br>").replace("\n", "<br>")

    html = f"""
<div style="width:100%; overflow:visible;">
<table style="
    width:100%;
    border-collapse:collapse;
    table-layout:fixed;
    border:2px solid #e8a020;
    border-radius:6px;
    font-size:1.15rem;
    overflow:visible;
">
  <thead>
    <tr>
      <th style="
          width:50%;
          padding:16px;
          text-align:left;
          font-weight:600;
          color:#e8a020;
          border-bottom:2px solid #e8a020;
          border-right:2px solid #e8a020;
          background-color:#fdf3e0;
          vertical-align:middle;
      ">
        {KO_FLAG}<span style="vertical-align:middle; font-size:1rem; color:#e8a020;"> 한글</span>
      </th>
      <th style="
          width:50%;
          padding:16px;
          text-align:left;
          font-weight:600;
          color:#e8a020;
          border-bottom:2px solid #e8a020;
          background-color:#f5f2ee;
          vertical-align:middle;
      ">
        {UK_FLAG}<span style="vertical-align:middle; font-size:1rem; color:#e8a020;"> English</span>
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="
          width:50%;
          padding:16px;
          vertical-align:top;
          border-right:2px solid #e8a020;
          line-height:1.9;
          font-size:1.15rem;
          color:#1a1a1a;
          background-color:#fdf3e0;
          overflow:visible;
          height:auto;
      ">
        {korean_html}
        <br><br>
        <audio controls style="width:100%; margin-top:10px;">
          <source src="data:audio/mp3;base64,{ko_b64}" type="audio/mp3">
        </audio>
      </td>
      <td style="
          width:50%;
          padding:16px;
          vertical-align:top;
          line-height:1.9;
          font-size:1.15rem;
          color:#1a1a1a;
          background-color:#f5f2ee;
          overflow:visible;
          height:auto;
      ">
        {english_html}
        <br><br>
        <audio controls style="width:100%; margin-top:10px;">
          <source src="data:audio/mp3;base64,{en_b64}" type="audio/mp3">
        </audio>
      </td>
    </tr>
  </tbody>
</table>
</div>
"""
    return html


# ============================================================
# ON CHAT START
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    """
    Runs once when a new chat session begins.
    Zero API calls — mock content only.
    No FAISS loading.
    """

    print("  MOCK session started — System B — zero API calls")

    audio_en_bytes = get_silent_audio()
    audio_ko_bytes = get_silent_audio()

    full_content = build_side_by_side(
        MOCK_GREETING_EN,
        MOCK_GREETING_KO,
        audio_ko_bytes,
        audio_en_bytes
    )

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()


# ============================================================
# ON MESSAGE
# ============================================================

@cl.on_message
async def on_message(message: cl.Message):
    """
    Returns mock content for every message.
    Zero API calls.
    """

    if not message.content:
        return

    audio_en_bytes = get_silent_audio()
    audio_ko_bytes = get_silent_audio()

    full_content = build_side_by_side(
        MOCK_REPLY_EN,
        MOCK_REPLY_KO,
        audio_ko_bytes,
        audio_en_bytes
    )

    await cl.Message(
        content=full_content,
        author=TUTOR_NAME
    ).send()
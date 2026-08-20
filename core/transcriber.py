
import os

import whisper
from dotenv import load_dotenv
from sarvamai import SarvamAI

# Load environment variables
load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")


# ============================================================
# SARVAM AI CLIENT
# ============================================================

sarvam_client = None

if SARVAM_API_KEY:
    sarvam_client = SarvamAI(
        api_subscription_key=SARVAM_API_KEY
    )
else:
    print("WARNING: SARVAM_API_KEY is not set.")


# ============================================================
# LOCAL WHISPER MODEL
# ============================================================

print(f"Loading Whisper model: {WHISPER_MODEL}...")

whisper_model = whisper.load_model(WHISPER_MODEL)

print("Whisper model loaded successfully.")


# ============================================================
# WHISPER - ENGLISH
# ============================================================

def transcribe_chunk_whisper(chunk_path: str) -> str:
    """
    Transcribe an English audio chunk using local Whisper.
    """

    result = whisper_model.transcribe(
        chunk_path,
        language="en",
        fp16=False
    )

    return result["text"].strip()


# ============================================================
# SARVAM - HINGLISH / INDIAN LANGUAGES
# ============================================================

def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Transcribe Hinglish / Indian-language audio using Sarvam AI
    and return English text.
    """

    if sarvam_client is None:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. "
            "Add SARVAM_API_KEY to your .env file."
        )

    with open(chunk_path, "rb") as audio_file:

        response = sarvam_client.speech_to_text.transcribe(
            file=audio_file,
            model="saaras:v3",
            mode="translate"
        )

    return response.transcript.strip()


# ============================================================
# TRANSCRIBE ALL CHUNKS
# ============================================================

def transcribe_all(chunks, language="english"):
    """
    Transcribe all audio chunks.

    english  -> Local Whisper
    hinglish -> Sarvam AI

    Returns:
        Complete transcript as a string.
    """

    transcript_parts = []

    language = language.lower().strip()

    if language == "english":
        print("Using local Whisper for English transcription.")

    elif language == "hinglish":
        print("Using Sarvam AI for Hinglish transcription.")

    else:
        raise ValueError(
            "Invalid language. Use either 'english' or 'hinglish'."
        )

    for i, chunk in enumerate(chunks):

        print(
            f"Transcribing chunk {i + 1}/{len(chunks)} "
            f"of {len(chunks)}..."
        )

        try:

            if language == "english":
                text = transcribe_chunk_whisper(chunk)

            else:
                text = transcribe_chunk_sarvam(chunk)

            if text:
                transcript_parts.append(text)

        except Exception as e:

            print(
                f"ERROR while transcribing chunk "
                f"{i + 1}: {e}"
            )

            raise

    return "\n".join(transcript_parts)


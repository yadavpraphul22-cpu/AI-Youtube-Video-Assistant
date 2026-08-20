import os
import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "noplaylist": True,
        "quiet": False,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            filename = ydl.prepare_filename(info)
            wav_file = os.path.splitext(filename)[0] + ".wav"

            return wav_file

    except Exception as e:
        raise RuntimeError(f"Failed to download YouTube audio:\n{e}")


def convert_to_wav(input_path: str) -> str:
    if input_path.lower().endswith(".wav"):
        return input_path

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_seconds: int = 25):
    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_seconds * 1000
    chunks = []

    base_name = os.path.splitext(wav_path)[0]

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]

        chunk_path = f"{base_name}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)

    return chunks


def process_input(source: str):
    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local audio file...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready - {len(chunks)} chunk(s) created.")

    return chunks


if __name__ == "__main__":
    source = "https://www.youtube.com/watch?v=4KiiKQ9RVvA"

    chunks = process_input(source)

    print(chunks)
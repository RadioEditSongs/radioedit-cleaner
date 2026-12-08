import io
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import httpx
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)


app = FastAPI(title="RadioEditSongs Audio Cleaner")

security = HTTPBearer()


# These values must be configured in Render Environment Variables.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
WORKER_TOKEN = os.getenv("WORKER_TOKEN", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))


# Standard English list.
STANDARD_BAD_WORDS = [
    "fuck",
    "fucking",
    "fucked",
    "motherfucker",
    "shit",
    "bullshit",
    "bitch",
    "asshole",
    "bastard",
    "dick",
    "penis",
    "pussy",
    "vagina",
    "cunt",
    "slut",
    "whore",
    "damn",
    "hell",
    "idiot",
    "stupid",
    "fool",
]


# RadioEditSongs custom additions.
CUSTOM_BAD_WORDS = [
    "ashawo",
    "olosho",
    "yansh",
    "nyash",
    "toto",
    "kpekus",
    "penis",
    "vagina",
    "pussy",
    "dick",
    "fuck",
    "shit",
    "bitch",
    "asshole",
    "bastard",
    "mumu",
    "ode",
    "oloriburuku",
    "oponu",
    "werey",
    "idiot",
    "stupid",
    "fool",
    "bloody",
    "damn",
    "hell",
    "faigbo igbo",
    "shayo",
    "idi",
    "chop you",
]


BAD_WORDS = sorted(
    {
        word.strip().lower()
        for word in STANDARD_BAD_WORDS + CUSTOM_BAD_WORDS
        if word.strip()
    },
    key=lambda word: len(word.split()),
    reverse=True,
)


@app.get("/health")
def health():
    """
    Render health check.

    This endpoint does not call OpenAI and does not process audio.
    """
    return {
        "status": "ok",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "openai_key_configured": bool(OPENAI_API_KEY),
        "worker_token_configured": bool(WORKER_TOKEN),
    }


def check_worker_token(
    credentials: HTTPAuthorizationCredentials = Depends(
        security
    ),
):
    """
    Validate the bearer token supplied by WordPress or Swagger UI.
    """
    if not WORKER_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="WORKER_TOKEN is not configured on Render.",
        )

    if (
        not credentials
        or credentials.credentials != WORKER_TOKEN
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized.",
        )

    return True


def normalize_word(value: str) -> str:
    """
    Normalize Whisper word output before matching.
    """
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9'\s-]", "", value)
    return value


def find_bad_word_ranges(
    whisper_words: list[dict],
) -> list[tuple[float, float]]:
    """
    Find the start and end time of each bad word.

    This supports both single words and phrases such as:
    - chop you
    - faigbo igbo
    """
    words = []

    for item in whisper_words:
        spoken_word = normalize_word(
            str(item.get("word", ""))
        )

        if not spoken_word:
            continue

        words.append(
            {
                "word": spoken_word,
                "start": float(item.get("start", 0)),
                "end": float(item.get("end", 0)),
            }
        )

    matches: list[tuple[float, float]] = []

    for bad_word in BAD_WORDS:
        parts = bad_word.split()
        part_count = len(parts)

        if not parts:
            continue

        for index in range(len(words) - part_count + 1):
            candidate = words[
                index:index + part_count
            ]

            candidate_words = [
                item["word"]
                for item in candidate
            ]

            if candidate_words != parts:
                continue

            start = max(
                0.0,
                candidate[0]["start"] - 0.08,
            )

            end = candidate[-1]["end"] + 0.08

            matches.append((start, end))

    return merge_ranges(matches)


def merge_ranges(
    ranges: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """
    Merge overlapping or nearly adjacent mute ranges.
    """
    if not ranges:
        return []

    ordered = sorted(ranges)
    merged: list[list[float]] = []

    for start, end in ordered:
        if not merged:
            merged.append([start, end])
            continue

        previous = merged[-1]

        if start <= previous[1] + 0.05:
            previous[1] = max(
                previous[1],
                end,
            )
        else:
            merged.append([start, end])

    return [
        (start, end)
        for start, end in merged
    ]


async def transcribe_with_word_timestamps(
    audio_path: str,
) -> list[dict]:
    """
    Use Whisper only to locate words and timestamps.

    FFmpeg performs the actual audio muting.
    """
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured on Render.",
        )

    with open(audio_path, "rb") as audio_file:
        files = {
            "file": (
                Path(audio_path).name,
                audio_file,
                "audio/mpeg",
            )
        }

        data = {
            "model": "whisper-1",
            "response_format": "verbose_json",
            "timestamp_granularities[]": "word",
        }

        headers = {
            "Authorization": (
                f"Bearer {OPENAI_API_KEY}"
            ),
        }

        try:
            async with httpx.AsyncClient(
                timeout=600
            ) as client:
                response = await client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files=files,
                )

        except httpx.TimeoutException:
            raise HTTPException(
                status_code=504,
                detail="Whisper transcription timed out.",
            )

        except httpx.HTTPError:
            raise HTTPException(
                status_code=502,
                detail="Could not reach Whisper.",
            )

    if response.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail="Whisper transcription failed.",
        )

    try:
        payload = response.json()

    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Whisper returned invalid JSON.",
        )

    return payload.get("words", [])


def run_ffmpeg(
    source_path: str,
    clean_path: str,
    ranges: list[tuple[float, float]],
):
    """
    Use FFmpeg to mute detected ranges.

    OpenAI is not used for the actual audio editing.
    """
    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg is not available in the Render container.",
        )

    if ranges:
        enable_parts = []

        for start, end in ranges:
            enable_parts.append(
                "between(t\\,"
                f"{start:.3f}\\,"
                f"{end:.3f})"
            )

        enable_expression = "+".join(
            enable_parts
        )

        audio_filter = (
            "volume="
            f"enable='{enable_expression}'"
            ":volume=0"
        )

    else:
        audio_filter = "anull"

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        source_path,
        "-af",
        audio_filter,
        "-map_metadata",
        "0",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "2",
        clean_path,
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=900,
        )

    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail="FFmpeg processing timed out.",
        )

    if result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg could not create the cleaned MP3.",
        )

    if not os.path.isfile(clean_path):
        raise HTTPException(
            status_code=500,
            detail="The cleaned MP3 was not created.",
        )


def build_result_zip(
    source_path: str,
    clean_path: str,
    original_filename: str,
) -> io.BytesIO:
    """
    Return both original and cleaned files in one ZIP.
    """
    original_name = Path(
        original_filename
    ).name

    clean_name = (
        Path(original_name).stem
        + " [Radio Edit].mp3"
    )

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        archive.write(
            source_path,
            arcname=original_name,
        )

        archive.write(
            clean_path,
            arcname=clean_name,
        )

    zip_buffer.seek(0)

    return zip_buffer


@app.post("/clean")
async def clean_song(
    file: UploadFile = File(...),
    _auth=Depends(check_worker_token),
):
    """
    Receive one MP3 and return a ZIP containing:

    1. The explicit original MP3.
    2. The cleaned Radio Edit MP3.
    """
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename was provided.",
        )

    extension = Path(
        file.filename
    ).suffix.lower()

    if extension != ".mp3":
        raise HTTPException(
            status_code=400,
            detail="Only MP3 files are accepted.",
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        source_path = os.path.join(
            temp_dir,
            "explicit-original.mp3",
        )

        clean_path = os.path.join(
            temp_dir,
            "clean-radio-edit.mp3",
        )

        total_bytes = 0

        with open(
            source_path,
            "wb",
        ) as destination:
            while True:
                chunk = await file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                total_bytes += len(chunk)

                if (
                    total_bytes
                    > MAX_UPLOAD_MB * 1024 * 1024
                ):
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "The MP3 is larger than "
                            "the upload limit."
                        ),
                    )

                destination.write(chunk)

        whisper_words = (
            await transcribe_with_word_timestamps(
                source_path
            )
        )

        bad_word_ranges = (
            find_bad_word_ranges(
                whisper_words
            )
        )

        run_ffmpeg(
            source_path,
            clean_path,
            bad_word_ranges,
        )

        result_zip = build_result_zip(
            source_path,
            clean_path,
            file.filename,
        )

        return StreamingResponse(
            result_zip,
            media_type="application/zip",
            headers={
                "Content-Disposition": (
                    'attachment; '
                    'filename="radioedit-result.zip"'
                ),
                "X-RadioEdit-Muted-Segments": str(
                    len(bad_word_ranges)
                ),
            },
        )

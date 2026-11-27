"""Tamil VHF roleplay radio for Open Rails."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import edge_tts
import keyboard
import numpy as np
import pygame
import requests
import sounddevice as sd
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

LOG = logging.getLogger("tamil_railway_radio")
SAMPLE_RATE = 16_000
PTT_KEY = "v"
MEMORY_EXCHANGES = 6
HUD_TIMEOUT = 2.0
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
SM_PREFIX = "[STATION MASTER]"
GUARD_PREFIX = "[TRAIN MANAGER]"

SYSTEM_PROMPT = """You are one of two railway radio roleplay officials in an Open Rails
train simulator: Station Master (SM) or Train Manager (Guard). Understand Tamil
and Tanglish, including English railway terms. Reply in natural spoken Tamil
script mixed with standard Indian Railways English terms. Use the supplied
simulator telemetry only; never invent telemetry, line clear, signal clearance,
authority to move, or other operational permission. This is simulator roleplay,
not real railway operating advice. If information is missing or uncertain, say
so and direct the loco pilot to follow the simulator's displayed signals and
official procedures. Keep the reply crisp and under 25 whitespace-separated
words. End with "Over". Start with exactly [STATION MASTER] or [TRAIN MANAGER],
matching the official called by the loco pilot. Do not output both prefixes."""


@dataclass
class Telemetry:
    source: str = "unavailable"
    speed: str = "unknown"
    next_station: str = "unknown"
    distance_to_station: str = "unknown"
    signal_aspect: str = "unknown"
    speed_limit: str = "unknown"
    details: str = "Open Rails telemetry is unavailable."


def _walk_strings(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                yield from _walk_strings(child)
            else:
                yield f"{key}: {child}"
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)
    elif value is not None:
        yield str(value)


def _first_match(pattern: str, text: str, default: str = "unknown") -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else default


def _hud_text(payload: Any) -> str:
    lines: list[str] = []
    if not isinstance(payload, dict):
        return " ".join(_walk_strings(payload))
    for table_name in ("commonTable", "extraTable"):
        table = payload.get(table_name)
        if not isinstance(table, dict):
            continue
        values = table.get("values", [])
        cols = table.get("nCols", 0)
        if isinstance(values, list) and isinstance(cols, int) and cols > 0:
            for index in range(0, len(values), cols):
                row = values[index : index + cols]
                lines.append(" ".join(str(cell) for cell in row if cell is not None))
        else:
            lines.extend(_walk_strings(table))
    return "\n".join(lines)


def _track_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("data", "items", "labels", "trackMonitor"):
            if isinstance(payload.get(key), list):
                return [row for row in payload[key] if isinstance(row, dict)]
    return []


class OpenRailsTelemetry:
    def __init__(self, port: int):
        self.base_url = f"http://127.0.0.1:{port}/API"
        self.session = requests.Session()

    def read(self) -> Telemetry:
        telemetry = Telemetry()
        collected: list[str] = []
        hud_payload = None
        try:
            response = self.session.get(
                f"{self.base_url}/HUD/0", timeout=HUD_TIMEOUT
            )
            response.raise_for_status()
            hud_payload = response.json()
            telemetry.source = "Open Rails HUD + Track Monitor"
            collected.append(_hud_text(hud_payload))
        except (requests.RequestException, ValueError) as exc:
            LOG.info("Open Rails HUD unavailable: %s", exc)

        track_payload = None
        for endpoint in ("TRACKMONITOR", "TRACKMONITORDISPLAY"):
            try:
                response = self.session.get(
                    f"{self.base_url}/{endpoint}", timeout=HUD_TIMEOUT
                )
                response.raise_for_status()
                track_payload = response.json()
                telemetry.source = (
                    "Open Rails HUD + Track Monitor"
                    if hud_payload is not None
                    else "Open Rails Track Monitor"
                )
                break
            except (requests.RequestException, ValueError) as exc:
                LOG.debug("Open Rails %s unavailable: %s", endpoint, exc)

        rows = _track_rows(track_payload)
        track_lines: list[str] = []
        station_names: list[str] = []
        station_distances: list[str] = []
        aspects: list[str] = []
        speed_limits: list[str] = []
        for row in rows:
            fields = {
                str(key).lower(): str(value)
                for key, value in row.items()
                if value is not None
            }
            row_text = " ".join(fields.values())
            track_lines.append(row_text)
            first = fields.get("firstcol", "")
            if "speed" in first.lower():
                telemetry.speed = (
                    fields.get("trackcol", "").strip()
                    or fields.get("trackcolleft", "").strip()
                    or telemetry.speed
                )
            if "limit" in first.lower():
                limit = fields.get("trackcol", "") or fields.get("limitcol", "")
                if limit.strip():
                    telemetry.speed_limit = limit.strip()
            if "station" in row_text.lower() and any(
                word in row_text.lower() for word in ("next", "station", "platform")
            ):
                station_names.append(row_text)
                distance = fields.get("distcol", "").strip()
                if distance:
                    station_distances.append(distance)
            signal = fields.get("signalcol", "").strip()
            distance = fields.get("distcol", "").strip()
            limit = fields.get("limitcol", "").strip()
            if signal and signal.strip() not in ("", " "):
                aspects.append(
                    "Track Monitor signal marker visible; textual aspect unavailable"
                )
            if limit:
                speed_limits.append(limit)

        all_text = "\n".join(
            part for part in (collected[0] if collected else "", "\n".join(track_lines))
            if part
        )
        if telemetry.speed == "unknown":
            telemetry.speed = _first_match(
                r"(?:speed|வேகம்)[^\d]{0,20}([\d.]+\s*(?:km/h|mph|m/s)?)",
                all_text,
            )
        telemetry.next_station = _first_match(
            r"(?:next\s+station|station\s+name|அடுத்த\s+நிலையம்)\s*[:=-]?\s*([^\r\n,;]{2,60})",
            all_text,
        )
        telemetry.distance_to_station = _first_match(
            r"(?:distance\s+to\s+(?:next\s+)?station|station\s+distance|நிலையம்\s+தூரம்)\s*[:=-]?\s*([\d.]+\s*(?:m|km|mi|mile)?\b)",
            all_text,
        )
        if telemetry.next_station == "unknown" and station_names:
            telemetry.next_station = station_names[0][:100]
        if telemetry.distance_to_station == "unknown" and station_distances:
            telemetry.distance_to_station = station_distances[0]
        telemetry.signal_aspect = _first_match(
            r"\b(?:signal(?:\s+aspect)?|aspect)\b\s*[:=-]?\s*([^\r\n,;]{1,40})",
            all_text,
        )
        if telemetry.signal_aspect == "unknown" and aspects:
            telemetry.signal_aspect = aspects[0]
        if telemetry.speed_limit == "unknown" and speed_limits:
            telemetry.speed_limit = speed_limits[0]
        if telemetry.source != "unavailable":
            telemetry.details = json.dumps(asdict(telemetry), ensure_ascii=False)
        return telemetry


class TamilRailwayRadio:
    def __init__(self):
        self.port = int(os.getenv("OPEN_RAILS_PORT", "2150"))
        self.telemetry = OpenRailsTelemetry(self.port)
        self.nvidia_key = os.getenv("NVIDIA_API_KEY", "").strip()
        self.client = (
            OpenAI(api_key=self.nvidia_key, base_url=NVIDIA_BASE_URL)
            if self.nvidia_key and self.nvidia_key != "your_key_here"
            else None
        )
        self.whisper: WhisperModel | None = None
        self.history: list[dict[str, str]] = []
        self.audio_lock = threading.Lock()
        self.recording = threading.Event()
        self.audio_chunks: list[np.ndarray] = []
        self.input_stream: sd.InputStream | None = None
        self._pressed = False
        self._pressed_lock = threading.Lock()
        self._initialize_audio()

    @staticmethod
    def _initialize_audio():
        try:
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2)
        except pygame.error as exc:
            LOG.warning("Audio output initialization failed: %s", exc)

    def _tone(self, frequency: float, duration: float, volume: float = 0.045):
        if not pygame.mixer.get_init():
            try:
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2)
            except pygame.error as exc:
                LOG.warning("Cannot initialize audio for radio tone: %s", exc)
                return
        count = int(SAMPLE_RATE * duration)
        times = np.arange(count, dtype=np.float32) / SAMPLE_RATE
        envelope = np.minimum(times * 70, 1) * np.minimum(
            (duration - times) * 70, 1
        )
        wave = np.sin(2 * np.pi * frequency * times) * envelope * volume
        stereo = np.column_stack((wave, wave))
        try:
            sound = pygame.sndarray.make_sound(
                (stereo * 32767).astype(np.int16)
            )
            sound.play()
            time.sleep(duration)
        except (pygame.error, ValueError) as exc:
            LOG.warning("Radio tone playback failed: %s", exc)

    def _audio_callback(self, indata, _frames, _time_info, status):
        if status:
            LOG.debug("Microphone stream status: %s", status)
        if self.recording.is_set():
            with self.audio_lock:
                self.audio_chunks.append(indata.copy())

    def _on_press(self, _event):
        with self._pressed_lock:
            if self._pressed:
                return
            self._pressed = True
        self._tone(880, 0.075)
        self.audio_chunks = []
        try:
            self.input_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self.input_stream.start()
            self.recording.set()
            threading.Thread(
                target=self._log_ptt_telemetry, daemon=True
            ).start()
        except (sd.PortAudioError, OSError) as exc:
            LOG.error("Unable to start microphone recording: %s", exc)
            self._close_stream()
            self._reset_pressed()

    def _log_ptt_telemetry(self):
        telemetry = self.telemetry.read()
        LOG.info("Telemetry at PTT: %s", telemetry.details)

    def _on_release(self, _event):
        with self._pressed_lock:
            if not self._pressed:
                return
            self._pressed = False
        self.recording.clear()
        self._close_stream()
        self._tone(660, 0.055)
        with self.audio_lock:
            audio = np.concatenate(self.audio_chunks) if self.audio_chunks else None
            self.audio_chunks = []
        if audio is None or len(audio) < SAMPLE_RATE // 5:
            LOG.info("PTT released without enough audio.")
            return
        threading.Thread(
            target=self._process_transmission, args=(audio,), daemon=True
        ).start()

    def _close_stream(self):
        stream, self.input_stream = self.input_stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except (sd.PortAudioError, OSError) as exc:
                LOG.warning("Microphone stream close failed: %s", exc)

    def _reset_pressed(self):
        with self._pressed_lock:
            self._pressed = False

    def _transcribe(self, audio: np.ndarray) -> str:
        if self.whisper is None:
            LOG.info("Loading faster-whisper small model (first use may take a while).")
            self.whisper = WhisperModel(
                "small", device="cpu", compute_type="int8"
            )
        segments, _info = self.whisper.transcribe(
            audio.reshape(-1),
            language="ta",
            vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    @staticmethod
    def _official(transcript: str) -> tuple[str, str]:
        if re.search(
            r"\b(guard|train\s*manager)\b|கார்டு|ரயில்\s*மேலாளர்",
            transcript,
            re.IGNORECASE,
        ):
            return "TRAIN MANAGER", GUARD_PREFIX
        return "STATION MASTER", SM_PREFIX

    def _ai_reply(self, transcript: str, telemetry: Telemetry) -> str:
        official, prefix = self._official(transcript)
        if self.client is not None:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *self.history[-MEMORY_EXCHANGES * 2 :],
                {
                    "role": "user",
                    "content": (
                        f"Called official: {official}\n"
                        f"Simulator telemetry: {telemetry.details}\n"
                        f"Loco Pilot said: {transcript}"
                    ),
                },
            ]
            try:
                completion = self.client.chat.completions.create(
                    model=NVIDIA_MODEL,
                    messages=messages,
                    max_tokens=120,
                    temperature=0.35,
                )
                content = completion.choices[0].message.content or ""
                content = re.sub(
                    r"^\s*\[(?:STATION MASTER|TRAIN MANAGER)\]\s*",
                    "",
                    content,
                    flags=re.IGNORECASE,
                ).strip()
                response = self._format_reply(content, prefix)
                self.history.extend(
                    [
                        {"role": "user", "content": transcript},
                        {"role": "assistant", "content": response},
                    ]
                )
                self.history = self.history[-MEMORY_EXCHANGES * 2 :]
                return response
            except Exception as exc:
                LOG.error("NVIDIA NIM request failed; using safe local fallback: %s", exc)
        else:
            LOG.warning("NVIDIA_API_KEY is unset; using safe local fallback.")
        return self._fallback_reply(telemetry, prefix)

    @staticmethod
    def _format_reply(content: str, prefix: str) -> str:
        content = re.sub(r"\s+", " ", content).strip()
        content = re.sub(
            r"\[(?:STATION MASTER|TRAIN MANAGER)\]",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"(?:\s*(?:Over|ஓவர்)[.!。]*)+$", "", content, flags=re.I)
        words = content.split()
        max_content_words = 22
        content = " ".join(words[:max_content_words]).rstrip(" ,;:")
        if not content:
            content = "உங்கள் செய்தி கேட்டது"
        return f"{prefix} {content} Over"

    @classmethod
    def _fallback_reply(cls, telemetry: Telemetry, prefix: str) -> str:
        if telemetry.speed != "unknown":
            content = f"உங்கள் செய்தி கேட்டது. வேகம் {telemetry.speed}. தகவலைச் சரிபார்த்து அறிவுறுத்தலைப் பின்பற்றவும்."
        else:
            content = "உங்கள் செய்தி கேட்டது. தகவல் உறுதி இல்லை; சிக்னல் மற்றும் அதிகாரப்பூர்வ நடைமுறையைப் பின்பற்றவும்."
        return cls._format_reply(content, prefix)

    def _process_transmission(self, audio: np.ndarray):
        try:
            transcript = self._transcribe(audio)
            if not transcript:
                LOG.info("No speech recognized.")
                return
            telemetry = self.telemetry.read()
            LOG.info("Loco Pilot: %s", transcript)
            reply = self._ai_reply(transcript, telemetry)
            print(f"\n{reply}\n")
            official, _prefix = self._official(transcript)
            voice = (
                "ta-IN-PallaviNeural"
                if official == "TRAIN MANAGER"
                else "ta-IN-ValluvarNeural"
            )
            spoken_text = re.sub(r"^\[[^\]]+\]\s*", "", reply).strip()
            asyncio.run(self._speak(spoken_text, voice))
        except Exception as exc:
            LOG.exception("Could not process radio transmission: %s", exc)

    @staticmethod
    async def _speak(text: str, voice: str):
        path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as output:
                path = Path(output.name)
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(str(path))
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2)
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.1)
        except Exception as exc:
            LOG.error("Tamil speech playback failed: %s", exc)
        finally:
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    LOG.warning("Could not remove temporary speech audio: %s", exc)

    def run(self):
        print("Tamil Open Rails VHF roleplay ready. Hold V to transmit; Ctrl+C to quit.")
        print(f"Open Rails telemetry: http://127.0.0.1:{self.port}/API/HUD/0")
        try:
            keyboard.on_press_key(PTT_KEY, self._on_press)
            keyboard.on_release_key(PTT_KEY, self._on_release)
            keyboard.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.recording.clear()
            self._close_stream()
            keyboard.unhook_all()
            pygame.mixer.quit()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        app = TamilRailwayRadio()
        app.run()
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc


if __name__ == "__main__":
    main()

# Tamil Open Rails VHF Roleplay

A push-to-talk Tamil voice roleplay companion for Open Rails. Hold **V** to
record a message and release it to transcribe, receive an AI roleplay reply,
and hear it spoken aloud. It reads Open Rails telemetry when the simulator web
server is available; otherwise it continues with a cautious fallback reply.

This is a simulator roleplay companion, not railway operating equipment.
Never use its responses as real-world operating authority or instructions.
Always follow the simulator's signals and official procedures.

## Requirements

- Windows 10/11, Python 3.10 or later, and a working microphone and speakers.
- Open Rails running an activity for live telemetry.
- An NVIDIA NIM API key for cloud-generated replies. Without a configured key,
  the program still runs with a local fallback response.

## Install

From this directory, run:

```powershell
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` if needed and replace `your_key_here` with your
NVIDIA API key. Keep `.env` private; do not commit a real key.

## Enable the Open Rails Web Server

1. Open Open Rails and go to **Options > System**.
2. Set **Web server port** to `2150`.
3. Start or resume an activity. The web server is available while the simulator
   is running.
4. Confirm the HUD endpoint responds by opening
   `http://localhost:2150/API/HUD/0` in a browser.

The app polls `/API/HUD/0` and first tries the requested
`/API/TRACKMONITOR` endpoint. Open Rails versions exposing the web Track Monitor
as `/API/TRACKMONITORDISPLAY` are supported as a fallback. Telemetry may be
partial depending on the Open Rails version and current activity.

## Run

```powershell
python .\tamil_railway_radio.py
```

Hold **V** while speaking Tamil or Tanglish; release **V** to send. Call
“Station Master” or “Guard / Train Manager” to select the corresponding role.
The first transmission loads the faster-whisper `small` model and may take
longer while the model is downloaded. Windows may require elevated permission
for the global keyboard hook.

## Audio and AI

- Recognition: faster-whisper `small`, CPU `int8`, Tamil (`ta`), 16 kHz audio.
- Speech output: Edge neural Tamil voices `ta-IN-ValluvarNeural` (Station
  Master) and `ta-IN-PallaviNeural` (Train Manager).
- AI: NVIDIA NIM OpenAI-compatible API, model
  `nvidia/nemotron-3.5-lightning-30b-a3b`. The last six exchanges are retained
  in memory for the running session.

## Documentation website and GitHub Pages

The public documentation site lives in [`docs/index.html`](docs/index.html). It
describes the functionality currently present in this repository, including
Windows installation, Tamil voice configuration, Open Rails telemetry, privacy,
and the simulator-only safety boundary.

To enable the included GitHub Pages deployment:

1. Push the `main` branch containing `.github/workflows/deploy-pages.yml`.
2. In the repository on GitHub, open **Settings > Pages**.
3. Under **Build and deployment**, select **GitHub Actions** as the source.
4. Push a change under `docs/` (or run **Deploy documentation to GitHub Pages**
   from the Actions tab). GitHub will publish the site at the Pages URL shown by
   that workflow.

The workflow deploys only the static `docs/` directory. It does not deploy or
modify the Python application, and it does not expose `.env` files or API keys.

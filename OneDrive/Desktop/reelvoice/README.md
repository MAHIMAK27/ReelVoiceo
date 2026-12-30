# ReelVoice AI

One script. Every language. Natural voiceovers.

ReelVoice AI is a Streamlit app that translates an English video script into multiple Indian languages using **Sarvam AI** (`POST /translate`) and generates natural WAV voiceovers using **Bulbul v4 Flash** (`POST /text-to-speech`, model `bulbul:v4-flash`).

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set your Sarvam AI key:
   ```bash
   cp .env.example .env
   ```
   ```env
   SARVAM_API_KEY=your_api_key_here
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Supported Languages

English (`en-IN`), Hindi (`hi-IN`), Kannada (`kn-IN`), Tamil (`ta-IN`), Telugu (`te-IN`), Malayalam (`ml-IN`), Bengali (`bn-IN`), Marathi (`mr-IN`), Gujarati (`gu-IN`), Punjabi (`pa-IN`), and Odia (`od-IN`).

## Notes

- Generated WAV files are stored only in a temporary session directory and can be cleared from the UI.
- Long scripts are automatically split on sentence boundaries and merged back into a single ordered WAV file.
- You can download individual WAV files or a ZIP archive containing all generated audio and translated scripts.

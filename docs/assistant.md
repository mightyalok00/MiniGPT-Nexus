# Personal assistant

Open http://127.0.0.1:8537. The VS Code task Run MiniGPT (Ctrl+Shift+B) runs start.py using the project virtual environment. Stop with Ctrl+C in that task. Both ports are loopback only. Keep them private because there is no account separation or authentication.

For screenshot text, attach an image in the browser and enter `/ocr`. For questions about an uploaded image, install the optional SmolVLM vision model. Both features return text. Neither generates images.

## Assistant upgrades · December 2026

The default model is Qwen3-4B-Instruct-2507, a pretrained model quantized to NF4 by Unsloth. Weights are from https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-bnb-4bit revision f12db89cd5156e090618dded9b4367f23f8f3b33. The model card is under models/qwen3. Verify downloads against the source metadata. No remote model code runs. Only one Qwen is held on the GPU at a time. Allow extra time after switching models. Qwen 2.5 is a faster alternative. MiniGPT remains the separate custom model.

Choose Auto, English, Hindi or Hinglish under Reply language. Auto uses script and keywords. Language choices guide generated text. Calculator results, live data cards and status messages use fixed formats. Start a new chat when changing unrelated topics.

### Personal memory

In General mode, say “Remember that my project is named Raven” or add a topic and note under Personal memory. Use Manage saved items to update or delete a note. Correct under an answer saves a preferred answer for matching general questions. A repeated question displays that saved correction with a label. Live tools and calculations take priority. Notes are local context and do not modify the model weights. Keep sensitive details out of shared local storage. Deleting a memory leaves the original chat transcript in place.

Automatic recall is opt-in. It selects a related prior exchange by keyword overlap from the last 300 turns in other chats. Disable it to prevent cross-chat recall. Full chat search is available through Earlier chats. A retrieved exchange may be wrong, so check important details.

### Online tools

Enable Online tools only for public requests. Recognized live questions may send the text of the current query, ticker, city or URL to providers. Stored chats, documents, notes and the model are not attached to queries. The local model summarizes up to four search result snippets from distinct domains and lists clickable sources. Check those links for accuracy, dates and context. Search results do not guarantee that every claim is verified.

- /search solar cells or /news science for a summary with links
- /scores NBA for ESPN scores. Other options include IPL, EPL, MLB, NHL and NFL. Empty schedules can occur.
- /stock RELIANCE.NS or /stock MSFT for a timestamped Yahoo Finance quote
- /crypto bitcoin for CoinGecko USD and INR prices

Quotes may be delayed. Availability depends on free public services and search providers. For API requests to /assistant use engine qwen3 or qwen, language Auto, English, Hindi or Hinglish, and auto_recall true only when desired. Run python -m nexus.assistant.brain --qwen3 to write a local benchmark. Set EXTENDED_TEST=1 before -m tests.verify for extra model, recall and live search tests.

## Getting started

Choose Qwen 3 for general chat or Qwen 2.5 for faster generation. Ask a question or type /calc (18 + 6) * 4. Generation streams locally. The default model loads during API startup. Switching models loads the new weights on demand. Start a new chat for an unrelated question or when changing models. MiniGPT uses the original training checkpoint and the original /chat endpoint. Its 512-token window and quality limitations still apply.

In General mode, enable Online tools to make live requests. Enter a city and ask "todays weather", or use /weather Mumbai. The first matching city is used. Verify the place and local time. The assistant shows current conditions and two daily forecasts. No location is inferred from your computer.

| Example | Service |
|---|---|
| /weather London | Open-Meteo city lookup and forecast |
| /search solar cells | Web search via DDGS with Brave, Google and Yahoo backends |
| /news astronomy | DuckDuckGo news via DDGS |
| /wiki Mars | English Wikipedia article excerpt |
| /read https://example.com | Public HTTPS page excerpt summarized locally |
| /calc 10^3 + 24 | Local arithmetic parser |

Online tools remember the sidebar selection locally. A fresh installation starts with web lookups disabled. Weather, news and search phrases may trigger automatic routing when enabled. Only the query, article title, requested URL, or place and associated coordinates are used for lookups. Providers also see network metadata such as your IP. Never include secrets. Search providers can throttle or change results. External content can be inaccurate or malicious. Web reading uses public HTTPS and limited HTML or text, with no login or JavaScript. Check sources. Unrecognized questions are handled by the local model and can have outdated or incorrect answers.

## Memory, documents and speech

- Open Personal memory, save preferences, or save an empty field to clear them. Preferences are used in local assistant prompts when enabled.
- Choose Earlier chats to find matching text in up to three other local chat turns. The current thread supplies up to six recent turns subject to context space. Use specific keywords.
- In Knowledge library, upload text-based PDF, DOCX, TXT, Markdown or CSV, click Index locally and select the file under Answer source. The SQLite full-text index uses keyword matching. Up to three excerpts are retrieved, with the first three as fallback. Only a limited excerpt fits into the model. Whole-book summaries can omit sections. No OCR. Maximum 10 MB, 200 PDF pages, two million characters. Same-name files replace the previous index. Remove from index clears that entry. Previously generated chat text remains in history.
- Local files and Earlier chats modes disable web tools. Preferences and indexed text live in library.sqlite3. Conversations remain in conversations.sqlite3. Both are unencrypted and shared with anyone using this local app.
- Allow microphone access in the browser to record a short question. Tiny Whisper transcribes on CPU. Online mode requests transcript review. Read aloud prepares up to 2,000 characters using Windows speech. Press play in the audio control.

## Implementation and checks

Qwen/Qwen2.5-1.5B-Instruct revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. Its Apache 2.0 license and model card are under models/qwen. The safetensors SHA-256 matches the source metadata. FP16 on CUDA, 3,072 prompt budget with question capped at 1,400 tokens, and at most 512 new tokens. Systran/faster-whisper-tiny runs locally from models/whisper. Pretrained models are separate from original checkpoints.

GET /model reports MiniGPT's checkpoint, assistant identity and whether Qwen has loaded. POST /assistant accepts thread UUID, prompt, optional limit, temperature, online, city, use_memory, search_history and document. It streams plain text. POST /chat remains available for MiniGPT. Online access is optional per request.

Run python -m tests.verify on ports 8141 and 8541 with separate test databases. Stop the normal app first if Qwen is already loaded to avoid duplicating GPU memory use. Run python -m nexus.assistant.brain for a raw GPU benchmark. Results in assistant-benchmark.json are raw generations without tool routing. Qwen gave a wrong ordering of 12 and 2. The app routes simple explicit comparisons and arithmetic to deterministic local code. Verify important responses independently.


## Conversation follow-ups

Qwen General mode recognizes a city after a weather clarification. With Online tools enabled, ask "todays weather", reply with a city, then ask "tomorrow?" or "what about Mumbai?". Cities are checked against a local GeoNames list (GeoNames contributors, CC BY 4.0, https://www.geonames.org/). For a small town missing from the list use /weather followed by its name. A successful lookup saves the city in the thread's weather_memory record. The sidebar city supplies a default across chats while filled. Weather data goes to Open-Meteo only when online tools are enabled.

Offline examples include "What is 18 percent of 250?", "multiply that by 3", and "now subtract 5". Follow-ups use the immediately preceding numeric result. "What time is it?" and "What day is it?" use the computer clock. These are assistant features, separate from the model weights. The integration test uses Jaipur as a public weather example.


## Photos, screenshots and speech

In a Qwen chat, attach one PNG, JPEG or WebP (up to 10 MB and 16 megapixels). Ask a question, type /ocr to extract text, or ask "Explain the error in this screenshot". Attach the image again for a new visual inspection. The local CPU runs RapidOCR and SmolVLM-500M-Instruct (Apache 2.0, HuggingFaceTB, revision 753c1752602b5e739af7a7fa6947a635051897a3). Detailed explanations use the selected chat model. Images bypass online tools. The local chat database can include OCR text. Verify important details and crop to improve small print. OCR is best for Latin text.

Use the chat microphone for individual recordings. Under Voice assistant, enable spoken replies or turn off Online tools and opt in to Listen for Hey MiniGPT. Say "Hey MiniGPT, what is the capital of France?" in one short utterance. The app samples the default PC microphone in clips up to ten seconds while active. It may miss words between clips or activate incorrectly. Toggle off to stop after the current clip. Browser audio autoplay may require interaction. Use Read aloud for manual playback. English and Latin-script Hinglish use Windows speech. Devanagari uses Piper hi_IN-pratham-medium. See models/hindi/MODEL_CARD for credit and the training dataset's CC BY-NC-SA 4.0 terms. Mixed-language accuracy and pronunciation vary.

## Appearance and monitoring

Open Appearance & performance. Choose Aurora, Sunset, Lagoon or Orchid, or pause the animation. The palette is saved locally. Live system monitor polls system RAM and NVIDIA GPU utilization, VRAM and temperature every four seconds while enabled. Session timings group the last 100 requests by selected model. They include loading, local tools and generation and exclude playback. Personal memory manages notes and corrections.

Run python -m tests.verify in the project environment for isolated app, image API, dashboard and chat tests. The app and API normally use loopback ports 8537 and 8137.

## Phase 6

Use /reason followed by a question for a concise justification, /code for example code and tests, and /verify for a public claim with Online tools enabled. The latter sends the claim to search providers and compares snippets from different domains. Snippets may repeat one another or omit context. Check source links before relying on an answer. Answer source > All documents searches the local index and includes up to three files. While an older API is active, the compatibility path can include excerpts and instructions in local history.

Thumbs ratings record a hash and vote locally. To supply a training example, use Correct to save an answer, then open Personal memory, select the saved correction and click Approve saved correction for training. Review both question and answer, avoiding private or sensitive data. Only matching approved pairs are included. Editing a pair invalidates its approval. Removal cannot undo a previously trained adapter.

In the project environment, python -m nexus.training.personalize runs a synthetic one-step smoke test. python -m nexus.training.personalize --reviewed creates an offline candidate from approved corrections, holding out one pair and training one epoch on the rest. Two pairs are the technical minimum, far too few to establish general improvement. Use short examples (384 tokens combined). Keep other GPU inference idle during training. Candidates under models/candidates remain inactive until evaluated. No model replacement or upload happens automatically.

Run python -m tests.test_phase6 for isolated local checks. Run python -m nexus.evaluation.benchmark6 trial for a new six-question report under previous/phase6. Times include generation and variable answer lengths, excluding model loading. Compare results with the same hardware and scoring rules.

## Corrected assistant adapter

The API reads models/candidates/active.txt at startup. The selected 4B adapter loads before the server accepts requests. The 1.5B and scratch models remain separate. For rollback, rename active.txt to active.disabled and restart the app. To restore it, rename back and restart. Stop GPU inference before further training. The current --pilot set includes 16 public and 56 local examples plus any approved personal additions, with eight additional examples reserved for validation. Use python -m tests.test_targets to check token alignment. Generated reports stay local.

## Chat workspace

Chats contains searchable conversation titles. Settings contains online tools, language, documents, voice and preferences. Save chat downloads the current transcript as plain text. Keep exports private.

The local solver handles arithmetic follow-ups, squares, cubes, perfect square roots and relative weekday questions. For example, try "What is 6 cubed minus 4?" or "What day is 10 days after Friday?" Document questions require matching keywords. Explicit overview requests use the first three excerpts. Fenced Python examples receive a syntax check only. No generated code runs automatically.

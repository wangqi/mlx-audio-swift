# mlx-audio-swift: What's New (tag-20261113 → tag-20261127)

Merged upstream `Blaizzy/mlx-audio-swift` `main` into our fork on 2026-11-27 (merge `1d23e02`, of `c7755e2`).
**17 upstream commits**, no conflicts. All 10 fork markers survived; one new marker was added (§3).

| | tag-20261113 | tag-20261127 |
|---|---|---|
| Head | `a24bad4` | `1d23e02` (merge of `c7755e2`) |
| Diffstat, `Sources/` | | 36 files, about +2700 / −245 (two new model families are most of it) |
| Diffstat, `Tests/` | | 7 files, +919 |
| Package manifest | tools 6.2, macOS 14 / iOS 17 | **tools 6.3**, + tvOS 17 / visionOS 1; floors swift-transformers **1.4.0**, swift-huggingface **1.0.1** |

Integration doc: `helper/docs/mlx-audio-swift.md`. Consumers: `libs/audio/mlxaudio/`, `libs/audio/voiceclone/mlx/`.
Shipped model list: `config/{ios,macos}/mlxaudio_model_test.json` (29 rows each, same list).

This range is mostly text-normalizer and long-text fixes to existing models, plus two new families: **Stable Audio 3**
(text-to-sound-effects / music, #403 / #404) and **SOV-Transcribe-1** (a 26.6B MoE STT, #407). Neither is catalogued (§6).
**One silent ship-blocker:** #414 rewrote the TTS 404 fallback in `TTSModel.swift` against swift-huggingface 1.0's
`HTTPClientError.code` / `.statusCode`. Our `thirdparty/swift-huggingface` fork has neither, so the app's MLXAudioTTS
target failed to compile (P5 Mac build, `TTSModel.swift:74`). The package's own `swift build` (P3) passed because it
resolved the remote 1.0.1. Fixed in the fork by restoring the enum-case match (§2, §3). **Nine commits change the output
of a model we ship** (marked below): Soprano (5 normalizer commits), PocketTTS / Phonon sentence splitting (2),
Qwen3-TTS reference encoding (1) and Qwen3-ASR multi-chunk streaming (1).

---

## 1. Changes

Commits that change the output of a model we ship are marked **[SHIPPED OUTPUT]**. The P10 regression has to
watch those.

| Commit / PR | What changed | Path affected | Reaches the app? |
|---|---|---|---|
| `5435a6e` (#394), `9657518` (#408), `096fd9f` (#409), `2a67ab6` (#410), `c7755e2` (#415) | Soprano normalizer: times are expanded ("3:30"), phone numbers read digit by digit, dashes and curly quotes kept in the ASCII pass, `<=` / `>=` read as whole operators, accented letters keep their base letter instead of being dropped. **[SHIPPED OUTPUT]** for text with those characters | `Soprano/TextUtils.swift` | Yes: `mlx-audio-soprano-1.1-80m-5bit` |
| `9a87d5b` (#400), `f21f580` (#406) | PocketTTS no longer ends a sentence at a period inside a number or word ("3.5", "e.g."), and curly apostrophes become `'` before tokenizing. **[SHIPPED OUTPUT]** (chunk boundaries, apostrophe words) | `PocketTTS/PocketTTSTextUtils.swift` | Yes: `mlx-audio-pocket-tts`, `mlx-audio-phonon-31m-en` (both load through PocketTTS) |
| `5ba7b62` (#398) | Qwen3-TTS speech-tokenizer **encoder** uses rotate-half RoPE (`ropeTraditional: false`). New `TransformerConfig.ropeTraditional` in Mimi, default `true`, so every other Mimi user is unchanged. **[SHIPPED OUTPUT]** for reference-audio encoding | `Mimi/Transformer.swift`, `Qwen3TTS/Qwen3TTSSpeechTokenizer.swift` | Yes: Qwen3 voice clone / ICL (`VoiceCloneQwen3Builder`, `mlx-audio-qwen3-tts-1.7b-base-4bit`; any Qwen3 row given reference audio). Default voices and Marvis / Pocket / Phonon Mimi are unchanged. |
| `d68c6fc` (#401) | Qwen3-ASR `generateStream` parses each chunk on its own: per-chunk language detection, chunk texts joined with `" "` (a `.token(" ")` is yielded between chunks), and the final `language` is the de-duplicated, comma-joined list (`"English,Chinese"`). **[SHIPPED OUTPUT]** for audio longer than one chunk | `Qwen3ASR/Qwen3ASR.swift` | Yes: `mlx-audio-qwen3-asr-0.6b-4bit` via `MLXAudioASR.transcribe` (`generateStream`). Spacing between chunks and the language label can change. |
| `d409455` (#403) | **Stable Audio 3 small** (sfx / music, T5Gemma encoder + DiT + SAME-S decoder, 44.1 kHz stereo, up to 120 s). `TTS.loadModel` routes `stable_audio_3` / repo name `stable-audio-3`. Also: `generateSamplesStream` now **downmixes 2-channel output to mono**. | new `StableAudio3/*`, `TTSModel.swift`, `Generation.swift` | Downmix: `MLXAudioSpeaker` calls `generateSamplesStream`, but every shipped model emits mono (MOSS-TTS-Nano is already mixed by our patch), so no change expected. Model: no (§6). |
| `aeff938` (#404) | **Stable Audio 3 medium** (up to 380 s) | `StableAudio3/*` | No (§6) |
| `209e1cb` (#407) | **SOV-Transcribe-1** STT (Whisper large-v3 encoder + Gemma 4 26B-A4B MoE decoder, 7 European languages, up to 30 min). `STT.loadModel` routes `sovereignai_transcribe` / `sov_transcribe` / repo name `sov-transcribe`. | new `SOVTranscribe/*`, `MLXAudioSTT.swift` | No (§6) |
| `ff174ab` (#414) | Dependency floors raised (swift-transformers 1.4.0, swift-huggingface 1.0.1), tools 6.3, tvOS / visionOS platforms. Warning fixes (`var` → `let`) in Nemotron, Voxtral, Voxtral Realtime, MiMo-ASR, Qwen2Audio, HiggsAudio3, MegaASR, Zonos3. **TTS 404 fallback rewritten with `HTTPClientError.code` / `.statusCode`.** | `Package.swift`, `TTSModel.swift`, model folders | **Yes, compile break** against our swift-huggingface fork: fixed in the fork (§2). The rest has no numeric effect. |
| `58bb641` (#402) | Orpheus / LlamaTTS: long text is generated in segments (≤ 300 chars / 8 sentences, budget `max(1200, 80 × text tokens)`), SNAC decodes in 32-frame windows | `Llama/LlamaTTS.swift` | No: no Orpheus row (Vyvo is Qwen3-type) |
| `644c04b` (#395) | BreezeTTS text encoder applies per-layer RoPE parameters | `BreezeTTS/*` | No |
| `4d27e77` (#411), `cd0a5a5` (#413) | MeloTTS normalizer reads millions / billions and ordinals | `MeloTTS/MeloTTSText.swift` | No (MeloTTS not catalogued) |

---

## 2. Public API

| Symbol | Change | Our usage / fix |
|---|---|---|
| `TTS.loadModel(modelRepo:hfToken:cache:)` 404 fallback (internal) | Uses `HTTPClientError.code` / `.statusCode` (swift-huggingface ≥ 1.0) | **Broke the app build** (`TTSModel.swift:74:62` "value of type 'HTTPClientError' has no member 'code'", `:74:94` "... 'statusCode'"). **Fix (fork, marker 2026-11-27):** back to `catch` + `guard case let HTTPClientError.responseError(response, _) = error, response.statusCode == 404 else { throw error }`. Same semantics: only a 404 falls back to `model/config.json`, anything else is rethrown. Drop the marker once `thirdparty/swift-huggingface` is upgraded to 1.0.x. |
| `TransformerConfig.init(..., ropeTraditional: Bool = true)` + `ropeTraditional` | New defaulted field | No app reference (app does not build Mimi configs). Source-compatible. |
| `Qwen3ASRModel.generateStream` | Extra `.token(" ")` between chunks; `.result.language` may be a comma-joined list | `MLXAudioASR.transcribe` appends tokens only for progress and returns `.result`; `ASRResult.language` is passed through as metadata (`VideoAudioTranscriptHelper`, `MediaURLProcessor`), never parsed as a single code. No fix needed. |
| `SpeechGenerationModel.generateSamplesStream` | Stereo `(frames, 2)` output averaged to mono | `MLXAudioSpeaker`: shipped models are mono. No fix needed. |
| `StableAudio3Model`, `StableAudio3GenerationOptions`, `SOVTranscribeModel`, `SOVTranscribeConfig` / `AudioConfig` / `TextConfig`, `SOVTranscribeLanguageModel` | New | Unused. No name collides with an app type (grep of `libs/`, `apps/`, `views/`, `ai/`, `testcases/`: none). |

No public symbol was removed or re-typed. No STT, VAD, STS or voice-clone signature the app calls changed. No app file
imports both an `MLXAudio*` module and `MLXLMCommon` / `MLXLLM` / `MLXVLM` (16 files import `MLXAudio*`; none of them).
swift-transformers floor 1.4.0: our `thirdparty/swift-transformers` is already 1.4.0. Local package references ignore
the floors, so only API use matters; the P5 log shows MLXAudioSTT (with SOV's `AutoTokenizer.from(modelFolder:)`)
compiled clean, and the only errors were the two above.

---

## 3. Conflicts and fork patches

No conflicts (P3).

Patch inventory: `a24bad4` 7 files / 10 markers → working tree **7 files / 11 markers**.
- Kept, file untouched upstream: `ModelUtils` `?? true` (no manifest = complete; the offline cache trap stays closed),
  Phonon2Checkpoint ×2, Phonon2Model ×1 (fermion-only config is not a container), Marvis ×3 (FR/DE voices,
  folder-first Mimi, cosF32 filter), MossTTSNano ×2 (stereo→mono + `.materialized()`, `LocalizedError`).
- Kept, file changed upstream: `TTSModel.swift` `gradium_phonon_tts` case (upstream still has only `"pocket_tts", "phonon"`).
- **New:** `TTSModel.swift` 404 fallback, enum-case match (§2). It goes away with a swift-huggingface 1.0.x upgrade.
- Bypass check: no patched path is re-routed. The Mimi `ropeTraditional` default `true` keeps Marvis's folder-first
  Mimi and the PocketTTS / Phonon Mimi on the Kyutai layout.

**Offline invariant:** the only new hub fetches are `StableAudio3Model.fromPretrained` and
`SOVTranscribeModel.fromPretrained`: one repository each, cache-first, plus `fromModelDirectory`. No fetch was added
to a shipped model.

`helper/docs/mlx-audio-swift.md` §6: inventory 7 files / 11 markers. Add the `TTSModel.swift` 404-fallback row with
its removal condition.

---

## 4. Dependencies

- No dependency move (P4). Upstream raised the floors to swift-transformers 1.4.0 (our fork is at 1.4.0) and
  swift-huggingface 1.0.1 (our fork is older; the one API it needed is patched around, §2). mlx-swift floor unchanged (0.33.0).
- `swift-tools-version:6.3`: the P3 `swift build` and Xcode both accept it on this host.
- New resources: `StableAudio3/README.md`, `SOVTranscribe/README.md` (excluded from the targets, no bundle change).

---

## 5. Risk assessment: 5 risks (0 high, 2 medium, 3 low)

### R1: Fork build against our swift-huggingface (MEDIUM)
**Problem:** #414 assumed swift-huggingface 1.0. The app build failed in MLXAudioTTS; the fix restores the old match.
Another target could still use 1.0-only API once MLXAudioTTS compiles and the app consumers are reached.
**Verify:** P5 rerun of the Mac app build (`/Volumes/ssd2t/modeltests/thirdparty-upgrade/run-20261127/mlx-audio/p5-build.sh`),
`grep -E "error:|BUILD (SUCCEEDED|FAILED)"` on `p5-mac-build.log`, then the iOS build. **Status:** P5 rerun.

### R2: Qwen3-TTS reference encoding (MEDIUM)
**Problem:** #398 changes the speech-tokenizer encoder, so the codes computed from a reference clip move. That affects
ICL cloning and new Voice Clone / Voice Design builds. Saved `conditioning.safetensors` keep their codes and still
load (format unchanged). It is a fix toward the Python reference. **Verify:** P10 cloned pass for
`mlx-audio-qwen3-tts-1.7b-base-4bit` (and `-0.6b-4bit`) with similarity ≥ P1; `VoiceCloneMLXArtifactTests`.
**Status:** P10.

### R3: Soprano and PocketTTS / Phonon text handling (LOW)
**Problem:** #394 / #408 / #409 / #410 / #415 change what Soprano says for times, phone numbers, dashes, quotes,
`<=` / `>=` and accented letters. #400 / #406 move PocketTTS chunk boundaries and fix curly apostrophes. All are
improvements, but user-visible. **Verify:** P10 `mlx-audio-soprano-1.1-80m-5bit`, `mlx-audio-pocket-tts` (default +
cloned), `mlx-audio-phonon-31m-en` pass with similarity ≥ P1. **Status:** P10.

### R4: Qwen3-ASR long-audio text and language (LOW)
**Problem:** #401 joins chunk texts with a space and reports a comma-joined language list for mixed audio. Short
clips (one chunk) are unchanged. The language label is metadata only in the app. **Verify:** P10
`mlx-audio-qwen3-asr-0.6b-4bit` similarity ≥ P1 (0.909); `MLXAudioASRStreamingContractTests`. **Status:** P10.

### R5: Mono downmix in `generateSamplesStream` (LOW)
**Problem:** a 2-channel model output would now be averaged. Shipped models are mono, so nothing should change.
**Verify:** P10 TTS rows pass with unchanged durations; `mlx-audio-moss-tts-nano-100m` (stereo source, mixed by our
patch before this point) passes. **Status:** P10.

Shipped classes with **no** output change in this range: Marvis, Qwen3-TTS default voices (decoder untouched),
Chatterbox Turbo, VoxCPM2 / 1.5, Vyvo, MOSS-TTS-Nano, Parakeet TDT v3 / Redux / Phonon-2, Nemotron 3.5 and
Nemotron Unified (`let` only), GLM-ASR, Cohere, Voxtral Realtime (`let` only), SenseVoice, Granite,
MOSS-Transcribe-Diarize, Sortformer, DeepFilterNet, Silero / Smart-Turn VAD.

---

## 6. New models evaluated for the catalogue (2026-11-27)

Sizes are HF tree sums (HF API, 2026-11-27). iOS limits: TTS ≤ 1000 MB, STT ≤ 700 MB, runtime ≤ 6 GB. Mac-only
rows (rule of 2026-11-27): estimated runtime target ≤ 10 GB, ceiling ≤ 16 GB.

| Model | Repo size | Outcome | Reason |
|---|---|---|---|
| Stable Audio 3 small sfx / music (`mlx-community/stable-audio-3-small-sfx`, `-small-music`) | **3492 MB** each (DiT + decoder `model.safetensors` 2270, `t5gemma-b-b-ul2/` 1183, tokenizer 38) | **Reject** | Not speech: it makes sound effects / music from a prompt, stereo 44.1 kHz. The app's only MLXAudio TTS consumer (`MLXAudioSpeaker`) speaks text with voices; through `TTS.loadModel` it would always render 30 s of sound for the text. Over the iOS limits. It would fit a Mac (about 4-5 GB runtime) but needs a new consumer: a local music / SFX provider in Media Studio (§7). Licence: Stability AI Community License (registered 2026-10-07; LICENSE + NOTICE + "Powered by Stability AI" obligations) and the Gemma Terms for T5Gemma. |
| Stable Audio 3 medium (`mlx-community/stable-audio-3-medium`) | **5833 MB** (`model.safetensors` 4611, T5Gemma 1183) | **Reject** | Same reason; Mac-only runtime about 7-8 GB, up to 380 s. Same licences. |
| SOV-Transcribe-1 4-bit (`nativ-community/SOV-Transcribe-1-4bit`) | **15583 MB** (3 shards) | **Reject (eligible only on large Macs; user decision)** | STT, English / French / German / Spanish / Italian / Portuguese / Dutch, instruction-driven, up to 30 min. It fits the existing dispatch with no app code (`MLXAudioASR.makeSTTModel` → `STT.loadModel`, repo-name match `sov-transcribe`, `fromPretrained` takes our `HubCache`), so a mirror folder name must keep `sov-transcribe`. Apache-2.0. Upstream measures a **16 GB peak**: over the 10 GB Mac target, at the 16 GB ceiling, so not a 16 GB Mac model. |
| SOV-Transcribe-1 8-bit / BF16 | 28.2 / 53.3 GB | **Reject** | Over the 16 GB Mac ceiling |

Not evaluated as rows: the `aufklarer/Stable-Audio-3-DiT-*-MLX-4bit` / `-8bit` repos are a third-party layout, not
the `mlx-community` one the Swift loader reads; GGUF / ONNX / MNN exports are for other engines.

### 6.1 Voices of Add candidates
None added.

### 6.2 Voice coverage (§4a): shipped TTS rows the range touched
No voice file, voice enum, speaker table or prompt folder changed. Model code changed for these rows:

| Row | Why |
|---|---|
| `mlx-audio-soprano-1.1-80m-5bit` | #394 / #408 / #409 / #410 / #415 normalizer (single voice) |
| `mlx-audio-pocket-tts`, `mlx-audio-phonon-31m-en` | #400 / #406 sentence split and apostrophes (text only, every voice the same way) |
| `mlx-audio-qwen3-tts-1.7b-base-4bit` (and any Qwen3 row with a reference) | #398 encoder RoPE (clone path only, no voice list change) |

A voice sweep is optional: the changes are text-frontend or reference-encode only, so the P10 default + cloned passes
cover them.

---

## 7. Opportunities (not built)

| Upstream feature | Consumer that would use it | Value |
|---|---|---|
| Stable Audio 3 small / medium (#403 / #404), `StableAudio3GenerationOptions` (duration, steps, seed, cfg, negative prompt) | A new Mac local music / SFX provider in Media Studio (`libs/medias/`), params declared in `media_setting_*` | Offline sound effects and music on the Mac. Needs a new wrapper, provider wiring and the Stability attribution UI. |
| SOV-Transcribe-1 instruction prompt and `hotwords` | `MLXAudioASR` (only if a large-Mac row is approved) | Domain vocabulary and punctuation control in long transcripts |
| Qwen3-ASR per-chunk language (#401) | `MLXAudioASR` / transcript metadata | Mixed-language recordings could report every language they contain; today the label is passed through as is |
| Orpheus segmented long-text generation (#402) | `MLXAudioSpeaker`, if an Orpheus row is ever added | Long paragraphs no longer stop at 1200 tokens |
| swift-huggingface 1.0.x upgrade | `thirdparty/swift-huggingface` | Removes the new `TTSModel.swift` marker |
| STT in-flight guard (open since 2026-10-30) | `MLXAudioASR.transcribe` | One generation per model; await the detached stream on cancel before `unloadModel` clears the cache |

---

## 8. Verification

- P1 baseline: see the run directory `/Volumes/ssd2t/modeltests/thirdparty-upgrade/run-20261127/mlx-audio/` (`p1-audio.log`).
- P3: patch audit 10 / 10 markers intact; `swift build` of the package: `Build complete! (37.56 secs.)` (resolved the remote swift-huggingface 1.0.1).
- P5 Mac app build, first run: **failed**, 2 errors in `MLXAudioTTS/TTSModel.swift:74` (§2). Fixed in the fork; rerun pending.
- P10 audio sweep, macOS host suites, iOS build: pending.

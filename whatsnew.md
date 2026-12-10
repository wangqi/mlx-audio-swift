# mlx-audio-swift: What's New (tag-20261127 → tag-20261209)

**Merged:** 2026-12-09 · **Upstream:** `Blaizzy/mlx-audio-swift` `main` (1 commit, `ea001a1` #425; merge `a319849`)
**Integration doc:** `helper/docs/mlx-audio-swift.md` · **Consumers:** `libs/audio/mlxaudio/`, `libs/audio/voiceclone/mlx/`
Shipped model list: `config/{ios,macos}/mlxaudio_model_test.json` (29 rows each, byte-identical across platforms).

| | tag-20261127 | tag-20261209 |
|---|---|---|
| Head | `b81c33c` | `a319849` (merge of `ea001a1`) |
| Diffstat, `Sources/` | | 11 files, +1567 / −44 (the new `CohereTranscribe2/` family is almost all of it) |
| Diffstat, `Tests/` | | `CohereTranscribe2Tests.swift` (+444), 2 safetensors fixtures, `StableAudio3Tests.swift` (test-only edit) |
| Package manifest | tools 6.3 | unchanged except one `exclude` (`CohereTranscribe2/README.md`) |

One upstream commit: **Cohere Transcribe 2** (`cohere_asr_v2`, #425), a new STT family (CohereLabs `cohere-transcribe-2.0`
and its Nano variant, 14 languages, 35 s chunking with quiet-point cuts, optional word timestamps, `verbatim` / `clean`
transcript mode). The rest is a pure refactor (Confucius4's Kaiser resampler moved to `MLXAudioCore`), a new opt-in
`Config/MLX.xcconfig`, CLI and CI changes. **No conflicts, no fork patch touched, no dependency move, no silent
ship-blocker. No commit changes the output of a model we ship.** The one thing that matters for the app: our own STT
dispatch (`MLXAudioASR.makeSTTModel`) sends every repo containing `cohere` to the v1 loader before the package's new
`cohere_asr_v2` case is reached, so a Cohere Transcribe 2 row cannot be added by catalogue alone (§6, §7).

---

## 1. Changes

| Commit / PR | What changed | Path affected | Reaches the app? |
|---|---|---|---|
| `ea001a1` (#425) | **Cohere Transcribe 2** STT: `CohereTranscribe2Model` (`fromPretrained(_:hfToken:cache:)`, async `fromModelDirectory(_:)`), `CohereTranscribe2Options` (`transcriptMode`, `wordTimestamps`, `inputSampleRate`), CTC word aligner, own fbank frontend | new `Models/CohereTranscribe2/*` (Alignment, Audio, AudioMath, Config, Layers, Model, README) | Compiled into MLXAudioSTT; no catalogue row, so not reachable (§6) |
| `ea001a1` (#425) | `STT.loadModel`: new `case "cohere_asr_v2"`; `inferModelType`: a `cohere` repo whose name contains `transcribe-2` / `asr-v2` / `asr_v2` → `cohere_asr_v2`, checked before the generic `cohere_asr` | `MLXAudioSTT.swift` | Dispatch only. Our app bypasses `STT.loadModel` for every `cohere` repo (§2). Shipped v1 `loader_repo` `beshkenadze/cohere-transcribe-03-2026-mlx-4bit` still infers `cohere_asr` |
| `ea001a1` (#425) | Confucius4 Kaiser-best polyphase resampler moved verbatim into `MLXAudioCore/KaiserResampling.swift` as `package func kaiserResampleAudio`; `Confucius4Features.resample` now forwards to it (body diffed: identical) | `MLXAudioCore/KaiserResampling.swift`, `TTS/Confucius4/Confucius4Features.swift` | No: Confucius4 is not catalogued; `package` access is invisible to the app target |
| `ea001a1` (#425) | `Config/MLX.xcconfig` (`MTL_FAST_MATH = NO`, `MTL_MATH_MODE = SAFE`, precise FP32) for builds that opt into it | `Config/MLX.xcconfig` | No: the app project does not reference it |
| `ea001a1` (#425) | `mlx-audio-swift-stt` CLI: `--word-timestamps`, `--transcript-mode`, raw input + `inputSampleRate` for Cohere 2 | `Tools/mlx-audio-swift-stt/App.swift` | No (CLI tool only) |
| `ea001a1` (#425) | CI workflow, CONTRIBUTING, README, `StableAudio3Tests` | `.github/`, docs, `Tests/` | No |

No commit is **[SHIPPED OUTPUT]**: no shipped frontend, mel / fbank, tokenizer, sampling or generation path changed.

## 2. Public API

| Symbol | Change | Our usage / fix |
|---|---|---|
| `CohereTranscribe2Model`, `CohereTranscribe2Options`, `CohereTranscribe2Model.languages` | New, public | Unused. Needed only for a Cohere 2 row (§6, §7) |
| `STT.loadModel` / `inferModelType` | New `cohere_asr_v2` routing | `MLXAudioASR.makeSTTModel(repo:cache:folderName:)` matches `cacheIgnoringFamilies` (`"cohere"`) first and calls `CohereTranscribeModel.fromDirectory` (v1). Shipped v1 rows unaffected; a v2 repo would load the wrong architecture |
| `kaiserResampleAudio` | New, `package` access | No collision: app code has no `kaiser*` symbol, and `package` symbols are not exported to the app |
| `StreamingInferenceSession` | Unchanged: accepts Qwen3ASR / Cohere v1 / MOSS only | A Cohere 2 model would hit `MLXAudioASR.beginStreaming`'s `default` (`.bufferUntilStop`): transcribed on stop, no live partials |

No existing public symbol changed or was removed. No `sending` / `Sendable` change to existing API (the new `CohereTranscribe2Options` is `Sendable`).

## 3. Conflicts and fork patches

| File | Resolution |
|---|---|
| (none) | Clean merge (P3) |

Patch inventory: `b81c33c` 7 files / 11 markers → working tree **7 files / 11 markers**, unchanged. Upstream touched none
of the 7 patched files (ModelUtils 1, Phonon2Checkpoint 2, Phonon2Model 1, Marvis 3, MossTTSNano Error 1 + Model 1,
TTSModel 2). `ModelUtils` `?? true` cache-completeness patch intact (`git diff b81c33c -- Sources/MLXAudioCore/ModelUtils.swift` empty).
Nothing absorbed, nothing ported, nothing added. `helper/docs/mlx-audio-swift.md` §6 needs no change.

**Offline invariant:** the only new hub fetch is `CohereTranscribe2Model.fromPretrained` → `ModelUtils.resolveOrDownloadModel`
(cache-first, one repo). `fromModelDirectory` is network-free; `loadSTTTokenizer` reads the local folder. No fetch was added
to a shipped model. Files the folder loader opens: required `config.json`, `model*.safetensors`, `tokenizer.json`,
`tokenizer_config.json`; optional `processor_config.json`, `chat_template.jinja`; never `alignment_tokenizer/*`,
`generation_config.json`, `special_tokens_map.json`.

## 4. Dependencies

No dependency move. mlx-swift, swift-transformers and swift-huggingface floors unchanged; `Package.swift` gains one README
`exclude`. New resource `CohereTranscribe2/README.md` is excluded from the target (no bundle change).

## 5. Risk assessment: 3 risks (0 high, 0 medium, 3 low)

### R1: Fork build (LOW)
**Problem:** ~1500 new lines in MLXAudioSTT compile against our local mlx-swift / swift-transformers forks, not upstream's pins.
**Verify:** P5 macOS app build (`p5-macbuild.log`), then the iOS build in P10. **Status:** verified (macOS and iOS app builds succeeded).

### R2: Cohere v1 dispatch by name (LOW)
**Problem:** `inferModelType` now sends any `cohere` repo whose name contains `transcribe-2` to v2. Our shipped v1 rows
(`cohere-transcribe-03-2026-mlx-4bit`, `cohere-transcribe-4bit`) do not match, and the app bypasses `inferModelType` for
`cohere` anyway. A future v1 repo named e.g. `cohere-transcribe-2026...` would match `transcribe-2` if the app ever routed
it through `STT.loadModel`.
**Verify:** P10 `./run_audio_tests.py --compare` on `mlx-audio-cohere-transcribe-4bit` (engine_class stays `CohereTranscribeModel`). **Status:** verified in P10 (29 passed / 0 failed / 0 skipped, identical to the baseline).

### R3: No shipped-output change (LOW)
**Problem:** the claim "no shipped model's output changed" rests on the diff (only new files, a verbatim move in an
uncatalogued TTS family, CLI and CI). **Verify:** P10 compare against the P1 baseline: 29 / 29 expected unchanged. **Status:** verified in P10 (29 passed / 0 failed / 0 skipped, identical to the baseline).

## 6. New models evaluated for the catalogue (2026-12-09)

| Model | Size (HF tree) | Decision | Reason |
|---|---|---|---|
| `mlx-community/cohere-transcribe-2.0-nano-6bit` | 469 MB, Apache-2.0, 14 languages | **Decision for the user** | Under the 700 MB ASR target, but needs app code first (§7): v2 dispatch in `MLXAudioASR`, ISO language codes, no live session |
| `mlx-community/cohere-transcribe-2.0-nano-8bit` | 568 MB | Not preferred | Under target, but 6-bit preferred over 8-bit at the same architecture |
| `mlx-community/cohere-transcribe-2.0-6bit` / `-8bit` | 2099 MB / 2571 MB | Eligible only above target | Over the 700 MB ASR target, under the 12 GB ceiling |

What a Nano row would take (not built): (1) in `MLXAudioASR.makeSTTModel`, check v2 before `cacheIgnoringFamilies`
(repo rule `transcribe-2` / `asr-v2`, or config.json `model_type == "cohere_asr_v2"`) and load with
`try await CohereTranscribe2Model.fromModelDirectory(modelDir)` (async, so `loadCacheIgnoringModel` becomes `async`);
(2) `modelLanguage(_:for:)` must map the app's English names ("English", "Auto") to ISO codes / `"auto"` for
`CohereTranscribe2Model`: `promptTokens` throws `invalidInput` on any value outside `languages` + `auto`; (3) accept that
dictation buffers until stop (no `StreamingInferenceSession` support); (4) mirror the five files of §3 to
`flyingfishinwater/mlxaudiomodels/<folder>`, add the row to all four tiers per platform, and its cache folder to
`MLXAudioCatalogueSchemaTests.testCacheFoldersAreTheHistoricalOnes`.

## 7. Opportunities (not built)

| Upstream feature | Consumer that would use it | Value |
|---|---|---|
| Cohere Transcribe 2 Nano (#425) | `MLXAudioASR` (v2 dispatch + ISO language mapping, §6) | A newer 14-language STT with automatic language detection (v1 needs the language chosen) |
| `CohereTranscribe2Options.wordTimestamps` | Meetings / transcripts with per-word times | Word-level timing without a separate aligner |
| `CohereTranscribe2Options.transcriptMode = .clean` | Dictation | Disfluency-free text from the model itself |
| `Config/MLX.xcconfig` precise Metal math | Regression parity work | Closer match to Python MLX; cost on device speed unmeasured |
| STT in-flight guard (open since 2026-10-30) | `MLXAudioASR.transcribe` | One generation per model; await the detached stream on cancel before `unloadModel` |

## 8. Verification

- P1 baseline: `audio-20261209-230321` (`/Volumes/ssd2t/modeltests/reports/audio-20261209-230321.md`): **29 passed, 0 failed, 0 skipped** (29 models; iOS and macOS catalogues identical).
- P3: patch audit 11 / 11 markers intact; package `swift build` not run in P3 (cold build over the time limit).
- **P5:** `AIAssistantMac` build succeeded (slot 9, local-package overrides).
- **P10:** `run_audio_tests.py --compare audio-20261209-230321.json` -> 29 passed / 0 failed / 0 skipped (29 models), "identical to the previous run" (report `audio-20261209-232438`). iOS and macOS catalogues are byte-identical, so one sweep covers both.
- `MLXAudioCatalogueSchemaTests`: all passed. iOS app build (`run_tests.sh --build`, slot 9): succeeded.

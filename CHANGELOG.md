## 0.5.25 — 2026-12-04

### Fixed
- **A long continuous take keeps its text.** A chunk cut at the 30 s cap was
  480256 samples — 938 whole frames, but 256 samples over the model's window —
  and the decoder split it into a full 30 s window and a 256-sample remainder.
  The feature extractor refuses a window shorter than its `n_fft` (320
  samples), and that error aborted the whole chunk, so only the post-stop tail
  reached the field. The cap is now 937 frames (479744 samples), and a
  remainder at or below `n_fft` is dropped on its own while the windows before
  it keep their text.

## 0.5.24 — 2026-12-03

### Fixed
- **Arbitration for `location.json` and sidecar publishing.** Before overwriting
  the canonical `%LOCALAPPDATA%\VibeForma\location.json`, `publish_location()`
  checks whether it belongs to another live `install_dir` (`pid` alive and/or
  `/health` responding within 0.5 s). If another instance is alive, the new
  instance writes a `location.<pid>.json` sidecar instead of hijacking the
  canonical pointer. On clean shutdown, `remove_location()` removes its own
  sidecar and removes the canonical `location.json` only if it points to itself.

## 0.5.23 — 2026-12-02

### Fixed
- **Taskbar icon shown only for Settings.** Added `winfx.hide_from_taskbar()`
  (`WS_EX_TOOLWINDOW`) on the floating HUD root and subtitle overlay and
  removed `brand_icon()` from the HUD root, while keeping `winfx.brand_icon()`
  and `winfx.show_in_taskbar()` (`WS_EX_APPWINDOW`) on the Settings window so
  the taskbar icon appears only while Settings is open and disappears when it
  closes.

## 0.5.22 — 2026-12-02

### Fixed
- **Branded taskbar and window icon on Windows.** Bound the process to the
  `FormaMindPro.VibeForma` `AppUserModelID` (`winfx.set_app_id()`) and applied
  the VibeForma brand icon (`app/assets/icon.ico` and `app/assets/icon.png` via
  `winfx.brand_icon()`) to the settings window, HUD root, onboarding wizard,
  diagnostics dialog, and dictionary learning dialog so Windows shows the
  VibeForma icon in the taskbar instead of the generic Python icon.

## 0.5.21 — 2026-12-02

### Changed
- **Code cleanliness and pre-release gate.** Removed internal task-tracker
  references and measurement dates from source comments and docstrings across
  `app/`, `tools/`, `tests/`, and installer scripts.
- **Automated cleanliness checks.** Added `tools/check_code_cleanliness.py`
  (`--check` / `--fix`), wired it into `tools/build_release.py` as a
  pre-release gate, and added `tests/test_code_cleanliness.py` to the test
  suite.

## 0.5.20 — 2026-12-02

### Added
- **Word-level timestamps on GigaAM.** `word_timestamps=True` runs in
  dictation and in the file mode; a word's time is its own plus its
  30-second window's start, so times are absolute across the take and the
  file. SRT and VTT cues are cut by sentences built from GigaAM words, not
  by window edges.
- **GigaAM streams from memory, without temporary WAVs.** Live previews go
  through `GigaAMStreaming` over deltas of a sliding 10-second snapshot; a
  gap, a language or model change, the final pass and `unload()` reset it;
  when streaming fails, one warning and the previous windowed decode
  remains. Audio lives as a tensor in a thread-local slot, so no `.wav` is
  written per window.
- **VAD and batching in GigaAM file jobs.** Speech intervals come from the
  vendored VAD when `vad.ckpt` is present and from Silero otherwise, with
  padding and a minimum length; windows go to the model in batches of up to
  eight, and `clip_timestamps` is honoured. A job no longer lists
  `word_timestamps` or `clip_timestamps` as unavailable; `prompt` stays
  unavailable.
- **Silence and repeats in dictation.** VAD trims silence before decode,
  and an empty slice never calls the model; a repeat filter collapses one
  n-gram (1-8 words) repeated at least three times into one occurrence,
  drops a window exactly equal to the previous one, and writes the fact to
  the debug log. System audio inherits both layers.

## 0.5.19 — 2026-12-02

### Changed
- **Release-pinned `install.ps1` bootstrap.** `tools/build_release.py` now copies `install.ps1` alongside `VibeForma-<version>.zip` and records its SHA-256 in `SHA256SUMS`; `.github/workflows/release.yml` attaches `dist/install.ps1` to every GitHub Release. Quick-start and install commands in `README.md`, `README.ru.md` and `install.ps1` now pull from `releases/latest/download/install.ps1` instead of the `main` branch.

## 0.5.18 — 2026-12-01

### Added
- **Whisper and GigaAM each carry one model, and the installer asks for
  both.** One catalog names the models per engine — Whisper: large-v3,
  large-v3-turbo, medium, small; GigaAM: v4_rnnt, v4_ctc,
  multilingual_v2_rnnt — and the setup window shows a dropdown list per
  engine instead of a single Whisper list, with "Do not download" in each
  and large-v3-turbo and v4_rnnt preselected on any machine. A third row
  picks the default microphone (the system default or any input device) and
  writes `input_device` into `config.json`. `--models` takes at most one id
  per engine and refuses a second one by name before writing anything;
  `--input-device` carries the microphone without a window; `--model`
  keeps its contract of one Whisper model. The GigaAM checkpoint downloads
  through the product's own store, with a progress window and a working
  Cancel, and the disk preflight sums the chosen models before the first
  write.
- **GigaAM Multilingual-v2: a third checkpoint in 21 languages.** Next to
  `v4_rnnt` and `v4_ctc` (Russian and English), the installer and the
  settings offer `multilingual_v2_rnnt` — 1.57 GB, ru, en, kk, ky, uz, be,
  fr, es, ba, ka, hy, ro, tk, az, tg, de, it, nl, pl, pt, tt. The language
  menu follows the chosen checkpoint: a pinned language outside its set
  falls back to Whisper with the reason, and a refusal from the engine
  names the checkpoint and its set.
- **File transcription on GigaAM.** Files, folders and the CLI now run on
  the active engine instead of Whisper only: a video container gives up its
  audio track, a GigaAM file is cut into 30-second cues, and TXT, JSON, SRT
  and VTT keep their timestamps; progress, pause before a dictation, cancel
  and the queue behave as before. Word-level timestamps, `prompt` and
  `clip_timestamps` stay Whisper's, and a GigaAM job lists them as
  unavailable in `warnings[]` rather than inventing them.
- **A GigaAM-only install.** Leaving Whisper out is a legal setup: the
  wizard refuses only an empty choice of both engines, `config.json` gets
  `engine: gigaam` with an empty `model`, and the service starts on GigaAM —
  dictation, file mode and the API run without a Whisper checkpoint or its
  weights. A GigaAM failure names what is really available, and history
  re-recognition uses the active engine or refuses by name
  (`whisper_not_installed`) instead of building an empty Whisper loader.

### Changed
- **Settings: two dropdowns, one model each.** The Model & language tab
  replaces the download rows with a Whisper list and a GigaAM list; the
  model on disk is marked and is the one dictation uses, the others show
  their size, and choosing another one downloads it through the same store.
  One slot rule lives in `app/model_store.py`: at most one model per engine
  on disk and two in total. A third download is refused with `slot_taken`
  (`engine_has_model` or `two_on_disk`) naming the occupant and what to
  delete, before a byte is fetched — from the window, the installer and the
  first service start alike. Deleting frees the slot; the model dictation
  uses is protected until the engine is switched; models downloaded before
  this release beyond the pair are listed separately as other models on
  disk and stay until deleted by hand.
- **One local HTTP API on the active model.** One listener on `127.0.0.1`
  and one set of routes — `/v1/audio/transcriptions`, `/transcribe`,
  `/jobs`, `/capabilities`; a request never picks an engine or a model.
  A `model` or `engine` field answers `400 model_not_selectable` or
  `400 engine_not_selectable` with the active names, the per-model paths
  are gone, and the old `/whisper/v1` and `/gigaam/v1` channels answer
  `410 api_retired` pointing at `/v1`. `/capabilities` and `location.json`
  publish one `base_url`, `active_engine`, `active_model` and `engines[]`
  as a reference of what can answer now; `models[]` states what is on
  disk, and the choice is the config default, never a request field.

### Fixed
- **A GigaAM failure no longer promises Whisper where there is none.** On
  a GigaAM-only install the tray and the settings notice name the state
  that is really there.
- **History re-recognition on a GigaAM-only install** no longer builds a
  temporary Whisper loader with an empty model or looks for Whisper
  weights; it uses the active engine, or refuses with
  `whisper_not_installed` when Whisper is asked for.
- **A GigaAM download that is cancelled or fails leaves nothing behind**,
  and a checkpoint counts as ready only when all its files are there: the
  tokenizer files are checked together with the weights, and a
  half-written download is removed whole instead of being offered as a
  model.

## 0.5.17 — 2026-11-29

### Fixed
- **Short dictations no longer sit at "Recognizing…" for a minute.**
  GigaAM runs on the CPU in the shipped install, and torch started half as
  many worker threads as the machine has logical cores — 24 on a 32-core
  machine. While other work shared the CPU those threads spent more time
  synchronizing than computing: a 12.5 s take that decoded in 1.5 s on an
  idle machine took 11-17 s with eight cores busy and burned 61-98
  CPU-seconds. Four threads answer the same take in about 2 s under that
  load for 6 CPU-s, and cost about a tenth of a second more when the
  machine is idle. The live preview no longer queues ahead of the final
  pass either: when the model is busy with a pass that matters, the preview
  yields instead of waiting, so it cannot add its own delay to the take.

## 0.5.16 — 2026-11-29

### Added
- **The active model sits in a pill in the middle of the settings header.**
  The engine and its model now have their own framed plate, centred in the
  header and set in a larger bold face, with a second line under the name
  that says which device the engine really uses and which language is
  pinned — `CPU · Russian` on GigaAM, `CUDA float16 · Russian` on Whisper.
  The device line asks the runtime that actually computes: torch for
  GigaAM, CTranslate2 for Whisper. A CPU-only torch build no longer hides
  a GPU Whisper, and a config that asks for CUDA on a machine without it
  reads `CPU`, never the wish. A float16/bfloat16 compute type is never
  claimed on the CPU, where CTranslate2 cannot run it.

### Fixed
- **The update check shows that it is working.** While a check runs the
  button reads "Checking for updates…", and while a release downloads and
  installs it reads "Downloading…". A spinning arc and the elapsed time
  stand in the status row — "Downloading and installing 0.5.16… 01:13" —
  so the header never looks frozen; the clock comes from the same stamp
  the panel reads.
- **The panel's update chip is readable at any transparency.** A disabled
  Tk label falls back to the system grey, which all but vanished on the
  accent once a low `hud_alpha` made it pale. While an install runs the
  chip now reads white on the panel ground; the offered **Update** button
  keeps the accent.

## 0.5.15 — 2026-11-29

### Added
- **The settings header names the active model.** The header shows the model
  the app is about to run in human words, right after the title and the
  version: `GigaAM 4 · RNNT` or `GigaAM 4 · CTC` on the GigaAM engine,
  `Whisper · Large 3 Turbo`, `Whisper · Large 3`, `Whisper · Medium` or
  `Whisper · Small` on Whisper, and a local model folder by its own name.
  The name is read from the live config, so it follows a switch made in the
  window or in the tray, and it never claims a model the loader has not
  switched to yet. The label sits in the title's family, a step smaller than
  the title, and leaves the CUDA · language fact on the right.
- **The installer names GigaAM.** The setup wizard now says under the
  Whisper model list that the GigaAM engine is installed with the app, that
  its weights are downloaded on the first enable and that it is switched on
  in Settings › Model & language; the console fallback prints the same line.
  The wizard still asks only for a Whisper model, because the weights are
  not part of the install.

### Fixed
- **The model update button shows its progress.** While a Whisper revision
  downloads, the settings block disables both **Update** and **Not now**,
  and the Update button reads "Updating…"; the status line says the model
  update is downloading instead of calling the service busy. A click during
  the download starts nothing. After a success the offer disappears; after
  a failure the button returns and the status names the reason, with the
  previous model kept.

## 0.5.14 — 2026-11-29

### Added
- **The engine and its model are one block in the settings window.** The
  Model tab builds a Whisper block and a GigaAM block once and grids only the
  block of the selected engine, so a switch regrids the tab instead of
  rebuilding the window and an open tab follows it. Each model row carries
  the state of its weights under the name — on disk for the ones the machine
  already has, will be downloaded for the others. The header prints the
  acceleration label built from the device and `compute_type` (`CPU float16`
  on a machine without CUDA, with torch imported under a suppressed error)
  instead of the bare device name. The service publishes the outcome of a
  model switch, so a failed one returns the row to the saved model and names
  the reason — a download failure with its own notice, a failed load with
  another — and the saved model stays the one that was working.
- **The microphone row moved to the Recording tab.** The device list, the
  system default and a device that is gone kept as it was saved now sit on
  the recording tab right after the audio source; the System tab no longer
  builds the row. Saving and Reset are unchanged.
- **The panel shows an update while it installs.** While the state is
  `updating`, the Update button is disabled with an arrow cursor and the text
  "Updating… mm:ss" counted from a monotonic mark taken when the install
  starts and cleared before the state returns to idle; the text is rewritten
  only when the second changes, and a second click does nothing until the
  install ends. The state line uses a clocked `states.updating_time` where a
  translation exists and the plain `states.updating` (as the tray) where it
  does not. The bootstrap receives the configured model through
  `VIBEFORMA_UPDATE_MODEL`, so an update over the archive asks no model
  question, and a model outside the catalog is passed nowhere, because
  `install.py` refuses a foreign name with exit 1.

### Fixed
- **A missing model downloads without a console.** A service started under
  `pythonw` has no `sys.stdout`/`sys.stderr`, and the Hugging Face and tqdm
  progress bars wrote to them and broke the download. The new
  `app/vibeforma/streams.py` sets `HF_HUB_DISABLE_PROGRESS_BARS` on import,
  disables the hub's bars when the package is there, and points a missing
  stream at devnull for the length of the download, restoring the stream and
  closing what it opened afterwards. The Whisper snapshot goes into a
  `.download-*` folder inside `models/` and lands as `models/<name>` through
  `os.replace` only after the folder check passes; a failure removes the temp
  folder, never creates the model folder, and `ModelDownloadError` names the
  model. A local folder that is unusable (no `model.bin`, partial weights) is
  logged and downloaded again instead of being loaded. The GigaAM weights
  take the same road: the first `download_root` is a temp folder beside
  `models\gigaam`, and a failed load drops the temp folder and the partial
  `<model>.ckpt`.
- **An install interrupted last time is named at the next start.** After the
  tray is attached, the marker `.vibeforma-install.json` is read: a marker
  with `complete: false` and the same version (a leading `v` accepted) writes
  one warning to `service.log` and one tray notification, and that is the
  only notice of it; a completed marker or another version gives none.
- **An install from the sources no longer carries the live service into the
  target.** The copy step took the whole `app/` folder, so a target installed
  from a running source checkout received the source's own `config.json`,
  `history.jsonl`, `stats.json`, `corrections.json`, `logs/`, `models/` and
  `history_audio/`. It now takes the product files only — the top-level
  modules, the product command and requirements files, and the product
  folders — and leaves the source's runtime where it is; `config.json`
  belongs to the target and is written by the config step, `test_ru.wav` by
  its own copy step.
- **A failed reinstall over a kept-data folder no longer loses models and
  logs.** A reinstall over the folder left by `uninstall --keep-data`
  failed at a step and took `models/`, `logs/` and `config.json` with it,
  although that command promises they stay. The rollback now takes a
  snapshot of the folder before the first write and removes only what this
  pass added, so models, logs, `config.json`, `history.jsonl`,
  `stats.json`, `corrections.json` and `history_audio/` stay where they
  were. A folder created from scratch is still removed whole, and a model
  or a log the failed pass itself wrote into a standing `models/` or
  `logs/` goes with the pass.

## 0.5.13 — 2026-11-29

### Added
- **GigaAM is a second dictation engine.** `engine` in `config.json` is
  `whisper` (the default) or `gigaam`; the tray gets an **Engine** submenu
  and the Model tab gets an engine row, both showing the current engine and
  naming the reason on an unavailable one. GigaAM carries two models,
  `v4_rnnt` (more accurate) and `v4_ctc` (faster), chosen in settings and
  stored as `gigaam_model`; the weights are 464 MB and are downloaded on the
  first load into `models\gigaam`, so a switched engine answers after that
  download and never before. GigaAM understands Russian and English only: the
  recognition language is limited to `ru` and `en` while it is the dictation
  engine, and a fixed language outside them rolls back to Whisper with the
  reason. Files, the local HTTP API, history re-recognition and the model
  manager keep using Whisper, which is why both models stay in memory
  (about 0.5 GB more). GigaAM segments carry no `avg_logprob`,
  `no_speech_prob` or `compression_ratio`, so their doubtful words are never
  flagged for review. Measured on the reference CPU against the 12.5 s test
  phrase: the final pass 0.92 s (RTF 0.074) with every word correct, a 10 s
  live tail 0.77 s, a warm load 5.45 s.
- **GigaAM ships with the install.** The package itself is vendored as
  `app/gigaam/` (upstream commit, MIT license, 13 modules) and imports
  without pip; its wheels — torch and torchaudio `2.15.0+cpu` /
  `2.11.1+cpu` plus hydra-core, omegaconf, sentencepiece, soundfile, tqdm —
  are installed by a separate installer step from
  `app/requirements-gigaam.txt` (pinned, hashed, from the CPU index, because
  the `+cpu` build is not on PyPI). The step runs after the base
  dependencies, repeats with a rollback and with an update, and asks for
  about 1.6 GB of disk, which the free-space preflight now counts. torch
  2.15 has no cp310 wheel, so on a `.venv` below Python 3.11 the step is
  skipped with its own line in `install.log` and the install goes on; a
  failed step never fails the install — it writes the reason and dictation
  stays on Whisper. The installer also reads the venv interpreter, not its
  own, so an update over an old install is judged by the Python that will
  import the wheels.
- **The engine is chosen in settings.** The Model tab shows **Dictation
  engine** (Whisper, GigaAM (RU/EN)) with the current one marked, the reason
  on the unavailable one and a switch that runs in the background under the
  cycle gate; **GigaAM model** switches `v4_rnnt` / `v4_ctc` and rolls back
  to the previous name on a failure; the recognition language menu keeps
  only `ru` and `en` available under GigaAM and names the reason on the
  others. The Whisper model rows and the model-update rows stay usable and
  say they cover files, the HTTP API and history re-recognition. An open tab
  follows a switch without being rebuilt.
- **A take timeline, and a stall line when a phrase takes too long.**
  Every dictation that reaches the final pass writes one INFO
  `Take timeline:` line into `service.log`: the seconds of the recording and
  of the tail, the chunk count and its queue wait, the model-lock wait, the
  time to the first segment, decode, language and post-processing time, the
  stop-to-ready total, its RTF and the process CPU time, one
  `name:segments:chars:seconds` group per final pass with the tail last, the
  voiced seconds of the tail by the service VAD, the model and the device.
  A take longer than `STALL_THRESHOLD_S` (15 s) also writes a `Take stall:`
  line with the chunk queue, the model lock, the power source and the GPU
  memory, and dumps the stacks of every thread into the same log; a failed
  dump never breaks the dictation. None of it carries the dictated text,
  hotwords or window titles.
- **The panel's caption keeps counting past the 96 % cap.** The progress
  number is an estimate, so a slow phrase used to sit frozen at 96 % with no
  sign of life; once the drawn value reaches the cap, the caption switches
  from "recognizing" to the same words with growing seconds, and a stuck
  number is no longer the only sign that the phrase is still being decoded.

### Fixed
- **Injected keys no longer start or close a hold-to-talk take.** The hold
  hotkey filtered injected keys the way the toggle mode already did, so a
  take ignored the app's own Shift+Insert, Ctrl+V, Ctrl+Insert and Ctrl+Z
  and any external key injector; a physical key works as before, and an
  injected release no longer closes the combination.
- **Re-recognition during an update is refused, and the cancel message
  tells the truth about a system take.** `retranscribe_last` now refuses in
  the updating state as `retranscribe_draft` does, before any temporary
  model is created or loaded; and `cancel_recording`, its docstring and the
  cancel notice say that a system-audio take's WAV stays on disk instead of
  claiming nothing was saved.
- **A non-numeric update interval cannot kill the check, and a failed
  restart is named as one.** `update_interval_h` is parsed like the model
  check's interval — `null`, a string or a list falls back to the default
  2 h and the background thread lives on — and a successful install whose
  restart failed gets its own state and text, "installed but not restarted,
  start it yourself", in the locales and the settings panel, instead of
  `UPDATE_INSTALL_FAILED` and "not installed".
- **The local API checks Host and Origin, and the flags it is given.**
  A request with a foreign `Host` (DNS rebinding) is refused with 403
  before authorization, while `127.0.0.1:<port>` and a missing or local
  `Origin` pass and the token stays the barrier; a `/v1/audio/transcriptions`
  request without `word_timestamps` follows `file_word_timestamps` instead
  of `bool(None)`; `verbose_json` in any case (`Verbose_JSON`,
  `VERBOSE_JSON`) returns the full schema; and the MCP tool reads
  `word_timestamps` the way the API does, so `"false"` and `"0"` are false.
- **Snippets and the export tell the truth.** A dictionary term without a
  replacement no longer colours a snippet as a conflict; the import status
  shows the number of pairs actually added and names the duplicates the file
  lost; and a failed export shows its own message (a new key in en and ru)
  and writes through a temporary file with `os.replace`, so the old file is
  never truncated.
- **Autostart no longer blocks the panel, and a path with an apostrophe
  works.** The autostart call runs in a background thread, so saving
  settings returns at once instead of waiting up to 30 s on PowerShell; the
  path is quoted for PowerShell (single quotes doubled), the result is
  checked by exit code and the presence of the `.lnk`, and the log and
  notice never report "created" or "saved" after a refusal.
- **The panel shows the speech indicator it promised.** The HUD reads the
  frame-by-frame `live["vad"]` and lights a dot beside the level bar at a
  probability of 0.5 or higher, going dark below it; the README row and the
  HUD docstring now match the implementation, and the dead descriptions of
  `Recorder.live()` are gone. The indicator carries no dictated text.
- **The docstrings name the real network contacts and no invented
  masking.** The package docstring lists the release check on
  `api.github.com` (first pass after 90 s, then every 2 h under
  `update_check`) and the installed-model revision check on Hugging Face
  (every 24 h under `model_update_check`) instead of claiming the network is
  used only for the first model download; `mask_token` no longer promises a
  masking the product does not do.
- **A history entry is deleted by its stamp, and a failed write or erase is
  named as one.** Deleting an entry used the row's position in the snapshot,
  so a shift while the full ring rotated could remove the wrong dictation;
  the delete now addresses the record by its timestamp, as `replace()`
  already did. `add()` reports success only after the record reached the
  disk — a failed write drops the cache and the just-taken WAV instead of
  leaving a phantom entry — `clear()` answers False and keeps the audio when
  the file stays on disk, and the window says "partially deleted", "delete
  failed" or "clear failed" instead of a false "deleted". A history file
  with one bad UTF-8 line no longer stops loading or adding: that line is
  skipped like a broken JSON line.
- **A cancelled file job stays cancelled, its temp copy leaves, and its
  metadata names the engine model.** A job cancelled during a pause could be
  moved back to running by the pause handling and still write its result;
  the transitions now run under the job lock with cancel, and a cancelled
  job stays cancelled. The temporary source is removed on a cancel before
  the start, on shutdown and on an early terminal exit, not only at the end;
  a temporary job writes no text file beside its copy in `logs\` (the text
  comes from `/jobs/<id>/result`); the job's single model line reports
  `engine_model` first in the JSON metadata and on `/jobs`; and a trusted
  source with an empty path, a UNC or device path, or a non-local disk is
  refused.
- **A WAV with an unusable sample rate is refused before anything is
  allocated.** A crafted file declaring 100 Hz reached the resampler and the
  buffer allocation before failing, and `/transcribe` answered a server
  error; the rate is now checked against 8000–384000 Hz before the frames
  are read and before any buffer is sized, the resampler refuses a source or
  destination outside that range (NaN and infinity included), the estimated
  output is capped at an hour of 16 kHz audio, and the HTTP route answers
  400 "unusable WAV" with the reason, removes its temp file and returns to
  idle.
- **The uninstaller removes only its own files, refuses a live service, and
  the batch survives a cancel.** The `-like` pattern compared the path with
  doubled backslashes, so the Settings > Apps entry was never found; the
  pattern now carries single backslashes and escapes the backtick.
  `uninstall.py` and `uninstall.cmd` remove themselves only after a clean
  pass (or after the batch has said its own goodbye), and a cancel answers
  code 2 so the batch stays for a retry. Nothing is removed while the
  service is alive — the pid comes from `service.lock` and `status.json` —
  and a protected folder (`C:\Windows`, Program Files) stops the run before
  any shortcut is touched. `--keep-data` really skips the question.
- **A reinstall over a kept-data folder works, and a packaged doctor writes
  its report to `%TEMP%`.** The folder left by `uninstall --keep-data` was
  "not empty and not a VibeForma install", so a reinstall could not reuse
  the saved model and history; the installer now accepts exactly that
  residue — the marker, `run.cmd` and every `.py` removed, the data in
  place — as a fresh install, while a foreign file still refuses the
  folder. A frozen build's `--doctor` wrote its report next to the
  executable and could fail on a read-only folder; it now goes to
  `%TEMP%\vibeforma-doctor.txt` unless a path is given.
- **The setup wizard accepts a one-letter hotkey, tests the microphone off
  the UI thread, and its level bar matches the panel.**
  `combo_to_pynput` wrapped a single letter in brackets, so a
  `Ctrl+Shift+V`-style combination could not be recorded; a single ASCII key
  is now emitted bare, while a non-ASCII letter keeps the old refusal.
  "Test microphone" ran the capture on the Tk thread and froze the wizard;
  it now starts in a background thread like the panel's microphone button,
  and a second click while it runs is ignored. The level bar uses the
  panel's gain (0.08 reads as 96 %), and the device list starts with the
  named "System default" entry instead of an empty line.
- **Reset restores every key it shows, a dictionary pair waits for Save,
  and a missing device is not erased.** "Reset" left `text_rules` and
  `http_api` at their previous values; it now writes their defaults. "Add"
  and "Use selected" merged a dictionary pair into the live `cfg`, so a pair
  could reach `config.json` without Save; they work on the draft and merge
  by copy, and the draft is never overwritten from `cfg`. A saved input
  device that is not in the current list is kept under its own name instead
  of being blanked on save. The settings docstring names nine sections.
- **After a save the AI block shows the minted key and the real port, the
  location file publishes the live pipe, and a failed model switch goes
  back to idle.** The AI note stayed "Key: -" until the tab was rebuilt; the
  notes are now rebuilt on every save, the copy buttons read the config at
  the click, and the instruction follows the bound port. `location.json`
  published by a settings change left out the config and the pipe state;
  all three `publish_location` paths now carry them. A model switch that
  fails returns to idle with the previous model loaded and the hotkey alive
  instead of staying in the loading state.
- **The READMEs describe the behaviour the code has: the panel draft, the
  Hugging Face revision check, the shim layout and every media format.** The
  window-change path was documented as a clipboard notice in English and as
  a paste dialog in Russian; both now say the text waits in the panel draft
  with Edit, Copy, Insert and Cancel. Privacy names the 24 h
  `huggingface.co` revision check and the configurable intervals; the
  repository layout says `main.py` is an entry shim and the service lives in
  `vibeforma/`; and the format lists in both READMEs and the `--transcribe`
  help are built from `SUPPORTED_MEDIA` instead of a shorter hand-written
  list.

## 0.5.12 — 2026-11-28

### Fixed
- **File uploads are streamed, and every error path answers.** The local
  API read a whole multipart body into memory before looking at it, and a
  failure while creating the job's copy could escape as a dead connection.
  The body now reaches a temp file in 64 KB reads with the declared limit
  checked first, the copy lives inside the same error boundary as the rest
  of the request (a full disk or an unusable suffix answers JSON), the
  temp file of a cancelled job is removed with the cancel, `DELETE /jobs/`
  without an id answers 404 before indexing, a JSON body that is not an
  object answers 400, a non-ASCII token answers 401 instead of raising, and
  the rate gate and the idle state are claimed in one step before the body
  is read — a second request gets 409, never a half-entered state.
- **One take, one stop, and the mic test always ends.** A second trigger
  could overwrite the recorder reference while the first was still opening
  its device; a second stop could set idle while the first was processing;
  and a mic test cancelled or failed outside the recognition worker kept
  its flag set, so the next phrase was eaten. The recorder slot is claimed
  atomically before the device opens, a second stop is a no-op, and every
  exit from a mic test — cancel, error, system take — ends it.
- **A chunk rejected during stop() still reaches the words.** A continuous
  take hands a piece to the final pass and takes it out of the live buffer;
  when a slow receiver rejected it after `stop()` had already drained, the
  speech disappeared from both the text and the history. `stop()` now waits
  out an in-flight handoff (4 s, joins included) before it finalizes, so a
  rejected piece is back in the buffer it drains; a receiver that outlives
  the wait is reported as a lost chunk, never as kept.
- **Insertion cannot land in a foreign window.** When the modifiers were
  still held after the wait, the selection read now skips instead of
  sending a shortcut that copies nothing; the foreground window is compared
  again right before the keystroke; a clipboard holding files or images is
  never "restored" with an empty text write; and a paste sent under a held
  combo reports `RESULT_COPIED`, not a paste that did not happen.
- **A failed model check no longer says "up to date".** An offline pass
  left the previous state and offer alone and wrote no `last_check`; a
  "Not now" clicked during a pass cannot be overwritten, and a rollback
  that cannot remove an open folder keeps the weights in the backup,
  reports the error, and never leaves the tab stuck.
- **A hand-edited config cannot crash the app.** Config saves are
  serialized and write to a unique temp name; a locale file that is not an
  object of strings falls back to English; the pipe returns exactly one
  line per read; a numeric take limit written as a string is coerced; an
  unusable hotkey rolls back to the default with a log line instead of
  raising on boot; a hook command with an unbalanced quote returns False
  with a status line; and a live idle service keeps its status file fresh,
  so `--status` answers after minutes of silence.
- **The dictionary and the text rules keep what the person confirmed.**
  The corrections store evicts its oldest pair instead of silently
  dropping the new one, a confirmed pair replaces the old entry for the
  same word, a profile term without a replacement inherits the global one,
  dictionary matches are NFC-normalized and attributed by the matcher
  itself, snippets longer than the limits are refused instead of cut, a
  dot inside a two-letter abbreviation ("i.e.", "e.g.") no longer starts a
  sentence, and the last item of a list keeps its question or exclamation
  mark.
- **Updates and the installer respect a local model.** A manual update
  check always leaves "checking" even when the failure is not an OSError;
  the install timeout kills the whole process tree and the install marker,
  not the timeout, decides the outcome; and an update keeps a configured
  CT2 folder or a cached Hugging Face model without downloading the
  catalog default or reserving its disk space.
- **Tray submenus open, and the MCP transcribe tool writes no file.** The
  three tray items were bound to bare methods, so pystray never drew a
  submenu; each now carries a `Menu` built from a factory. The MCP
  transcribe tool no longer asks for an output file — the text comes from
  the job result, so a second run over the same source cannot fail on an
  existing sidecar.

## 0.5.11 — 2026-11-28

### Fixed
- **A cancelled take keeps its words to itself.** Cancelling a long
  continuous dictation left the background chunk recognizer draining its
  queue, and its finished pieces went into the common state: the next take
  could paste words from the cancelled phrase. Each take now owns its
  chunks; a cancelled take's worker writes only into its own registers, the
  panel's live text is updated only by the take being recorded, and the
  backpressure answer goes to the recorder that produced the piece.
- **The MCP server never sends the local token through a proxy.** With
  `HTTP_PROXY` or a registry proxy set, the loopback request could leave
  the host through that proxy with the API token in a header. The opener
  now uses an empty proxy handler, so the request always goes straight to
  `127.0.0.1`; a regression test sets an unreachable proxy and still gets a
  200 from the local stand.
- **Private mode hides the dictation draft.** With the eye on, the panel
  used to show the recognized draft anyway: only the live partial was
  replaced by the privacy hint. The draft is now drawn through the privacy
  check both when it appears and when the eye is toggled, the text comes
  back when private mode goes off, and the edit mode is left untouched.
- **Settings, the setup assistant and diagnostics open with the panel
  off.** With `hud: false`, the tray items wrote flags that only the HUD
  could read, so the windows never opened and the panel could not be
  brought back. The first such request now starts the panel on demand,
  once, and any thread may make it.
- **The journal keeps no dictated text on a repetition flag.** The
  repetition guard's flag reason included the first 60 characters of the
  phrase, so a repeated phrase left dictated text in the log while the
  README promised the log holds none. The reason now carries the
  compression ratio and the text length only.

## 0.5.10 — 2026-11-28

### Fixed
- **The recording cues are heard on every take.** The cue played before the
  capture stream opened, and on many devices that opening cut the 160 ms
  tone to a 40 ms click: the start and stop beeps seemed to fire at random,
  about one take in five to ten. The start cue now plays after the
  microphone stream is open and the device has settled, both cues run on a
  dedicated player thread so the hotkey never waits for the output device,
  and a playback that fails is written to the journal instead of
  disappearing; the old beep stays as the fallback.

## 0.5.9 — 2026-11-28

### Fixed
- **The recording cues are audible.** The start and stop checkboxes on the
  Recording tab were on by default but silent on laptops: the cue used
  `winsound.Beep`, which drives the PC speaker rather than the sound card.
  The cues are now short two-note WAVs played through the default output
  device — rising for the start, falling for the stop — so they are heard in
  speakers and headphones; when playback is unavailable the old beep remains
  as a fallback. The checkboxes and their default stay as they were.
- **Invented subtitle credits are cut.** The stop list now knows the
  "thanks for the subtitles <name>" family and close credits in Russian and
  English — "captions by", "subtitles provided by", the feminine forms and
  the translation variants. The 0.5.8 tail guard cuts such a line together
  with the name and everything after it when the VAD, the word duration and
  the tempo do not support speech; a phrase really said aloud keeps its
  place.

## 0.5.8 — 2026-11-28

### Fixed
- **A long take keeps the words before an invented ending.** The 0.5.7 guard
  read the take's last 20 words but then used the phrase's position in that
  window as if it were the position in the whole take. On a take longer than
  20 words the cut started up to a window too early, so real words before the
  invented line disappeared with it. The position is now carried from the
  window back into the take, and a 25-word regression take keeps every word
  before the phrase. Short takes and the spoken-phrase policy are unchanged.

## 0.5.7 — 2026-11-28

### Fixed
- **An invented ending hidden in speech is cut too.** The 0.5.6 guard read
  only the last segment and kept a stop phrase whenever its word timestamps
  overlapped the VAD's speech. A short take where the model continues itself
  packs the invented line into the same speech, so the phrase could still
  reach the inserted text. The guard now reads the take's words as one stream
  across segments and cuts from the phrase's first word through the end: a
  phrase split between segments, a phrase before a final punctuation-only
  segment, and a take without word timestamps in silence are cut. A phrase is
  kept only when the VAD hears speech under the tail, its own words last a
  plausible time each, and the take is not denser than a person can speak; a
  text-only segment in real speech is left alone. The cut is logged with the
  phrase and its time span, never the dictated text.

## 0.5.6 — 2026-11-28

### Fixed
- **An invented ending is cut from the take.** Whisper sometimes appends a
  boilerplate line it never heard — most visibly a "to be continued" line —
  after the last word, and the stop-list alone kept it whenever the phrase
  sat in a segment with real speech. The final dictation pass now checks the
  trailing stop phrase against the take's own audio through the VAD: when the
  phrase's words overlap less than 0.15 s of detected speech, the phrase and
  everything after its first word are cut from the segment — text, word list
  and subtitle cues together. A phrase the person really said keeps its
  place; a take without word timestamps or with a failing VAD is left
  untouched. The cut is logged with the phrase and its time span, never the
  dictated text. Partial previews and file transcription are unchanged.

## 0.5.5 — 2026-11-27

### Added
- **Whisper model updates by consent.** A background pass every
  `model_update_interval_h` hours (24 by default, `model_update_check` turns
  it off) compares the Hugging Face repo's `main` commit sha with the sidecar
  marker `.vibeforma-model.json` (`repo`, `revision`, `downloaded_at`) of
  each catalog model folder under `MODELS_DIR`; network errors go to debug
  and leave the check intact offline. A different revision shows a proposal
  in **Model & language** with **Update** and **Not now** buttons, one tray
  notification, and a manual **Check model updates** button; a declined
  revision is not offered again, even after a restart. An update runs only on
  consent, one model at a time and only while the service is idle with no
  file queue — otherwise the localized "wait for the current cycle" refusal
  writes nothing. The new revision is downloaded into a temporary folder
  inside `MODELS_DIR`, validated by the existing model-folder gate, and
  swapped in while the service is busy; after the new model loads, the
  previous revision is kept on disk as `previous-<model>-<revision>` — an
  update that loads fine but behaves worse can be rolled back without
  re-downloading (delete the kept folder to reclaim the space). Any failure
  of the download, validation or load
  restores the folder, `cfg["model"]` and the working model. A model that
  lives only in the shared Hugging Face cache gets a copy in `MODELS_DIR`
  and the cache is never removed; an installed model without a marker gets
  its current revision recorded as a baseline on the first pass and is not
  offered by it. Local `model_folders` folders are never checked or updated.

## 0.5.4 — 2026-11-27

### Fixed
- **"Open" works before the first recording.** The "Open" button next to
  the recordings folder failed with "Could not open the recordings folder"
  on a clean setup: the folder is created by the first system-audio take,
  not at install, and the button handed a non-existent path to Explorer.
  The button now creates the folder with the same rule a take uses before
  opening it, and shows the message only when the folder genuinely cannot
  be created (a blocked path, an access denial).

## 0.5.3 — 2026-11-27

### Added
- **The system-audio recordings folder is a setting.** The Recording tab
  shows the folder system-audio takes are written to, with the active path,
  and offers "Change…" (folder picker), "Open" and "Default"
  (`Documents\VibeForma\Recordings`). An unusable folder is rejected with a
  localized message before a take starts; the WAV, TXT and SRT of a take
  land in the chosen folder.

### Fixed
- **A busy clipboard no longer eats the phrase.** When another program held
  the clipboard for a moment, the copy of the recognized text threw and the
  take died before any paste. The copy now retries for a short moment and,
  if it still fails, ends the insert with an explicit error status; the
  text stays in the dictation history for a manual re-insert.
- **Holding `Esc` cancels once.** Every autorepeat press of a held `Esc`
  used to spawn its own cancel thread — dozens of parallel cancels and
  repeated notifications. The watcher now keeps a single cancel in flight
  and ignores autorepeat presses until it finishes.
- **Recording stops safely and the sound monitor comes back.** Stopping a
  take no longer races the audio writer; the live system-audio monitor
  revives itself after a device failure, and a partial iteration failure
  is reported honestly.
- **Hand-written hotkey aliases start the service.** A `config.json` value
  like `control+alt+space` or `win+escape` used to kill the start; one
  shared keymap now normalizes the aliases for the hotkey and the
  onboarding window alike, with reserved-combo warnings unchanged.
- **The installer survives Cyrillic and special-character paths.** Dollar,
  backtick, quote and wildcard-bracket characters in the target folder are
  escaped, child output is read as UTF-8, `~/VibeForma` expands to the home
  folder, a broken locale placeholder can no longer crash an error message,
  and a CUDA driver mismatch gives its own hints.
- **A failed update rolls back to the old installation.** The previous
  version marker is snapshotted into the backup before anything overwrites
  it, the backup survives a failed restore with its path written to the
  log, and the virtual environment is rebuilt from the restored
  requirements.
- **Uninstall finds shortcuts at odd paths.** Shortcut lookup escapes the
  `-like` wildcard metacharacters, so shortcuts are removed even when the
  install path contains `$`, a backtick, quotes or square brackets.
- **A failed model switch keeps the previous model.** Loading a new model no
  longer tears the recognizer down mid-flight: the replacement loads before
  the running state is replaced, and if it fails to load, the previous
  model keeps dictating instead of leaving the engine silent.
- **The hotkey survives heavy load.** Windows silently removes low-level
  hooks that take too long, and the handlers used to run on the hook thread
  itself, so a loaded machine could kill the toggle without a trace. The
  heavy work now runs on a worker with a queue; the hook thread only notes
  the press.
- **A broken config.json no longer stops the service.** A config.json that
  is not a dictionary (`null`, a list) used to crash the start with a
  TypeError; it is now read as the defaults, so the service starts and the
  settings window can write a fresh file.
- **The installer log moved out of the target folder.** The log is written
  to `%LOCALAPPDATA%\VibeForma\logs` and its handle is closed before the
  cleanups, so a failed install no longer blocks a retry or an uninstall.

### Changed
- CI measures coverage on a Python matrix (3.10–3.14 on Windows, 3.12 on
  Linux) with a `fail_under` threshold, and the root modules are covered by
  strict mypy; the installer stays a thin entry under 400 lines.

## 0.5.2 — 2026-11-26

### Fixed
- **Insertion no longer races the hotkey.** Stopping a dictation with the
  same combo that started it could send the paste while Ctrl and Alt were
  still physically held: the window received Ctrl+Alt+Shift+Insert, which no
  app treats as paste, and the phrase silently stayed on the clipboard while
  the log said "Pasted" (measured 2026-11-26 in Chromium: Shift+Insert pastes,
  Ctrl+Alt+Shift+Insert does not). VibeForma now waits for the combo to come
  up — at most one second — and checks the target window again after the
  wait; when the wait times out the text is deliberately left on the
  clipboard as the manual fallback. The same wait covers the selected-text
  read at the start of a take and the undo keystroke. The previous clipboard
  is restored after a successful paste again: the sequence number used to be
  read before the private-format writes of the same call, so every restore
  looked like a foreign change and was skipped.



## 0.5.1 — 2026-11-26

### Added
- **A system-audio take is recorded to files.** With the sound source set to
  **System audio**, the take is written as a 16-bit, 16 kHz mono WAV into
  `system_recordings_dir` — empty means `Documents\VibeForma\Recordings`, a
  date subfolder, the file named by the take's start time — and on stop TXT
  and SRT are queued beside it through the file queue. The path is shown on
  the panel, in the tray and in the HUD. Nothing is inserted, and the
  dictation history and statistics stay untouched. A folder that cannot be
  written is reported before the take starts, and the live subtitle buffer
  stays at 30 s. Limits: a take longer than `file_max_s` (6 hours) or larger
  than `file_max_mb` (4 GB) keeps its WAV but gets no transcript; `Esc` and
  exit close the WAV without queueing the transcript.
- **A take clock on the panel.** A monospaced clock sits in a fixed-width
  column left of the level bar and appears only during a take. A microphone
  take with a limit (`continuous: false`) counts down to `max_record_s` with
  a minus sign and turns amber under 30 seconds and red under 10; continuous
  dictation and a system-audio take count elapsed time in neutral color.
  Hovering says which time it shows, and the digits never shift the line
  below. The limit is fixed when the take starts; a silence auto-stop can
  still end a limited take earlier.
- **A complete uninstall.** `uninstall.cmd --remove-data` removes what the
  installer and the application created — the `vibeforma\` package,
  `mcp.cmd`, `requirements.in`, `requirements-cuda.in`, history and its
  sound, statistics, `status.json`, `location.json`, corrections, the
  top-level `.py` files, `__pycache__` and `.venv` — and leaves the folder
  empty or removed, which the installer accepts as a fresh install.
  `--keep-data` keeps models, configuration, logs, history, statistics and
  corrections; files that belong to you stay and are named on screen. The
  removal stays inside the install folder and removes a symbolic link or a
  junction as a link, never following it out.
- **Local model folders in Settings.** The **Model & language** tab lists
  CT2 model folders with their name, path and a validity mark computed every
  time the list is drawn (`model.bin` present, so a folder that lost it turns
  invalid instead of keeping a stale mark); the current model is marked.
  **Add folder** picks a directory and refuses one without `model.bin` with a
  clear message; **Use** switches through the existing progress dialog, and a
  failed switch keeps the model that was in use; **Remove from the list**
  deletes only the record and never a file (the current model's record is
  kept with an explanation); **Return to the built-in** selects a catalog
  model again. Switching away from a local folder never deletes its files,
  even with `model_keep_old=false`; downloaded models inside `models\` are
  still removed as before. The list lives in `config.json` under
  `model_folders` as `{name, path}` records, survives a restart, and a manual
  path in `model` keeps working; an old config without the key reads as an
  empty list.
- **Recognition quality presets.** The **Recording** tab offers **Normal
  (recommended)** — the final dictation pass's beam 5 with the 0.0 → 0.2
  fallback ladder; **Accurate** — beam 10 at temperature 0, slower; and
  **Fast** — beam 1 at temperature 0, quicker but weaker on a complex
  phrase. The choice is stored as `quality_preset` in `config.json`: an old
  config without the key and an unknown value both read as Normal, and the
  choice applies to the next final dictation pass without a restart. File
  transcription and the live system-audio subtitles keep their own settings.
  The settings panel exposes no raw temperature for this pass: the preset is
  its only source of beam and temperature.
- **"Recognize more precisely" for one history entry.** The **History** tab
  offers the button for the selected entry while its dictation WAV is still
  on disk; without the sound the button stays disabled with a hint, and a
  file that disappeared after the row was drawn is refused before anything
  runs. The pass runs in the background with a temporary ASR and the same
  wide search as the draft retry (beam 10, temperature 0), so the table
  stays usable and a progress bar is visible while it runs. The new engine
  text and the pass's confidence reading (the mean word probability) replace
  the entry's `text` and `confidence` in `history.jsonl`; the row is redrawn
  with the new text and the entry stays selected. The dictionary, text
  rules, snippets and voice actions are not re-applied — only the engine's
  own text changes, as in the draft retry. A failed, empty or unreadable
  pass leaves the entry exactly as it was and shows a localized reason.

## 0.5.0 — 2026-11-25

### Added
- **Live subtitles of system audio.** Switch the sound source to **System
  audio** and the same hotkey starts a take that shows the last one or two
  phrases in the panel instead of inserting text. The take has no auto-stop
  on silence and no 120 s cut, keeps a 30 s buffer and refreshes the plate
  no more often than every 4 s; the same hotkey stops it. Nothing reaches
  the active window, the draft, the history or the statistics. Two live
  takes of 409.5 s and 844.4 s held. Known limits: the subtitle filter
  drops only short stop phrases and repeated loops, so invented text over
  music can still reach the plate; the system mode does not write an audio
  or subtitle file yet, and that is the next round.
- **A doubtful draft offers "Recognize more precisely".** When the final
  pass ran with `temperature > 0` or the phrase looks uncertain, the panel
  keeps it as a draft, underlines the doubtful words and offers **Recognize
  more precisely** and **Restore previous**. The retry runs the same
  recording through the same loaded model with beam 10, temperature 0 and
  word timestamps; it replaces only the engine text — dictionary, rules,
  snippets and voice actions are not re-applied — and **Restore previous**
  returns the exact previous text and marking. The offer needs the take's
  WAV, so a long take in continuous mode without history sound cannot be
  retried; the rollback is one level.
- **Optional text cleanup.** `text_cleanup` (off by default, no settings tab
  yet) turns numbers and dates spoken as words into digits for ru and en
  through `wetext` 0.2.1 (Apache-2.0, installed with the app), removes a
  curated list of ru and en filler words as whole words only, and
  capitalizes sentence starts. Protected fragments — code, snake_case and
  camelCase names, dotted paths, URLs, e-mail, Windows paths and backticked
  text — stay byte for byte. The step runs after the dictionary, text rules,
  snippets and voice actions, before the draft and the insertion;
  punctuation stays Whisper's. Limits: a lone small numeral outside a
  recognized phrase stays words (wetext's own rule), and a wetext failure
  leaves the words as said and is not logged.
- **Application profiles.** `app_profiles` ties a profile to a process name
  and/or a window-title fragment; a profile carries its own dictionary and
  snippets. The profile of the window that will receive the text — the one
  active at the hotkey — applies, not the window active when recognition
  ends; profile rules merge over the global ones without duplicates, and
  other windows keep the global rules. The **Dictionary** tab has an
  **Application profiles** section: the list, add/edit/remove, the profile's
  terms and snippets, save and reset; the limit is 50 profiles.
- **History with sound and re-recognition of the last take.**
  `history_audio` (off by default) keeps a WAV of each dictation in
  `history_audio\` next to `history.jsonl` when `history` is on too, under a
  200 MiB cap; deleting a record or clearing the history deletes its WAV,
  and turning the option off removes the stored sound. The tray item
  **Re-recognize the last dictation** asks for a prompt (prefilled with
  `hotwords`), runs a temporary ASR with the current or another model and
  leaves the new text in the panel draft.
- **Voice actions.** `actions` in `config.json` — a whole dictated phrase,
  matched after the dictionary and snippets — runs `hook_command`, switches
  the model or runs its own command for an external agent. A matched action
  is not inserted as text; a failed command leaves the normal insertion and
  writes a status line with the exit code to the log. The phrase still
  counts in the statistics. Config-only for now.
- **Dictation context, opt-in.** `dictation_context` (off by default) sends
  the previous phrase (a 160-character tail) and the text selected in the
  target window (up to 400 characters, read through Ctrl+Insert) into the
  window's hotwords, so a name keeps its spelling; with the option off
  nothing is read. Config-only.
- **Punctuation presets for all 26 menu languages.** The recognition prompt
  preset now covers every language code in the menu (it covered six), each
  written in its own script and alphabet.
- **A language hint.** After the final pass the panel can say "looks like X
  (..%), Y is pinned (..%)" for 20 s when the pinned language's probability
  is below 0.5 and another language leads with at least 0.5. Recognition
  stays on the pinned language; a failed detection or an English-only model
  simply gives no hint.
- **A CT2 model from a folder.** `model` accepts a folder path as well as a
  catalog name or a Hugging Face repo id. The folder is loaded with
  `local_files_only=True` and checked structurally — `model.bin` with its
  CT2 header, `config.json` as a JSON object, `tokenizer.json` and the
  vocabulary; a broken folder raises a named error instead of silently
  downloading the catalog model.
- **Sentence captions in SRT and VTT.** With word timestamps on, cues are
  cut by sentences: a sentence end or a pause of 0.6 s or longer closes a
  cue, a shorter pause glues words across engine windows and 600 s blocks; a
  segment without words stays its own cue; without word timestamps the
  engine segments stand. TXT and JSON are unchanged.
- **The agent contract reaches the engine.** `prompt`, `word_timestamps` and
  `clip_timestamps` are accepted by `/jobs`, `/v1/audio/transcriptions`, the
  CLI (`--prompt`, `--words`, `--clip`) and the MCP tools; a job reports the
  applied prompt and range. `verbose_json` follows the OpenAI schema with
  `segments[].avg_logprob`, `no_speech_prob`, `compression_ratio` and
  `temperature`, plus a top-level `words[]` with `probability`.
- **Confidence is no longer discarded.** Segment readings and word
  probability are published in JSON and `verbose_json`; a low-confidence or
  `temperature > 0` phrase waits in the panel draft with its doubtful words
  highlighted instead of a blind paste. Thresholds: `avg_logprob -1.0`,
  `no_speech_prob 0.6`, `compression_ratio 2.4`, word probability 0.6.
- **A local WER/CER reference for the engine.** `tests/wer/manifest.json`
  lists 24 short ru+en recordings with the correct text (names, numbers,
  terms, noise, music, silence) and `tools/wer_cer.py` measures WER and CER
  with `--self-test`, `--transcribe`, `--hyp-dir` and `--baseline`. The
  baseline `test_ru.wav` reads WER 0.00 % / CER 0.00 % on large-v3, CPU
  int8. The recordings themselves are not in the repository; the tool lists
  the missing files and exits 2 until they are recorded.

### Changed
- **Long dictation is continuous by default.** `continuous` (default true)
  lifts the `max_record_s` cut: the take is cut at a pause of at least 400 ms
  after at least 1 s of speech, or at 30 s with the last 0.3 s carried into
  the next chunk so a split word stays whole; chunks are recognized by the
  final pass in order, seams drop duplicated words and carry a sentence mark
  across, and the text is inserted once. Turning the option off restores the
  old stop at `max_record_s`; the system-audio take has its own path. When
  recognition falls behind and the receiver does not take a chunk, the buffer
  stops growing at 240 s: the buffered audio is dropped whole and the log
  carries a warning ("Continuous chunk dropped: ... while recognition is
  behind"). That is a memory guard, not the normal phrase limit — a very slow
  pass can cost up to those 240 s of audio instead of growing memory without
  bound.
- **The dictionary reaches every window.** Terms go to the `hotwords`
  parameter on dictation, the live partial, the sequential and the batched
  file path, not only to the first 30-second window; the recognition prompt
  carries the language preset only; terms use their target form and are
  selected by correction frequency within a 223-token budget. A term that
  does not fit is skipped whole, not cut mid-word, and each dictation window
  writes one INFO line with the number of terms.
- **File blocks continue each other.** A 200-character tail of the previous
  block joins the prompt of the next block on both the sequential and the
  batched path, so a name set in the first block survives into the second
  and third. The tail does not accumulate — the prompt length stays
  constant — and a gap in `clip_timestamps` resets it.
- **The batched file path is checked like the sequential one.** Every
  batched segment is measured against the same thresholds; a segment that
  fails is re-recognized sequentially over its own slice of the block, the
  replacement passes the same post-filter, and the failure and the retry are
  written to the log. The 1.35 `compression_ratio` threshold applies to
  English; other languages keep the library's 2.4 in this guard and the 1.35
  post-filter under `no_speech_prob`, because a clean Russian sample
  measures 1.466–1.476. On the reference phrase both paths read WER 0.00 %
  and CER 0.00 %.

### Fixed
- **The bootstrap hashes archives without `Get-FileHash`.** `install.ps1`
  computes SHA-256 through .NET, so the checksum gate works even when
  PowerShell inherits a module path without the Windows PowerShell utility
  modules.
- **The bootstrap unpacks through .NET `ZipFile`.** The archive is extracted
  into a fresh subfolder with `ZipFile.ExtractToDirectory`, avoiding the
  PowerShell `Expand-Archive` overload failure on some runners and keeping
  the downloaded checksum files out of the release tree.
- **A word-timestamp crash no longer fails a file job.** `IndexError` from
  faster-whisper's `find_alignment` (issue #1342) is caught at the block
  when word timestamps are on: the block is retried without them, the retry
  is logged, already delivered segments are not repeated, and the following
  blocks still ask for words. Without word timestamps the crash is not
  hidden and the job fails as before.
- **Invented text is filtered from files and system audio.** A stop list of
  typical ru and en false phrases (subscribe lines, "thanks for watching",
  subtitle credits, Amara.org and similar), a 2.0 s silence threshold with
  word timestamps, and a compression-ratio guard drop a segment when
  `no_speech_prob` is at least 0.6 and the phrase is a known fake or the
  ratio is above 1.35; a loop the engine still reads as speech stays and is
  flagged. The guard works on the sequential and batched file paths and in
  the final dictation pass; on the reference phrase it kept 17/17 words with
  no drops.

### Not included
- **Silero text enhancement.** Punctuation stays Whisper's: the Silero
  punctuation model is not part of 0.5.0. Its license is CC BY-NC-SA 4.0
  (non-commercial), torch and the model would add about 219 MB, the quality
  on Russian was not confirmed and there is no official ONNX build; the
  decision and the rejected options are recorded as ADR 0001 in the
  project's decision log. A commercial license or a punctuation model under
  MIT/Apache would reopen the question.

## 0.4.5 — 2026-11-24

### Added
- **An AI agent can use the local transcriber over MCP.** `app\mcp.cmd`
  starts a stdio MCP server that finds the running service through
  `location.json`, reads the token from `config.json` and offers three
  tools: `vibeforma_capabilities`, `vibeforma_transcribe_file` and
  `vibeforma_job_status`. Transcription queues the file through `/jobs` and
  returns the text when the job finishes. No listener is added and the
  requests are pinned to `http://127.0.0.1` with redirects refused.
- **Settings show the connection facts.** The new section **AI and
  automation** displays the loopback endpoint, the MCP launcher and two copy
  buttons: the key and a ready connection block for a local AI client. The
  key itself stays in `config.json`.

## 0.4.4 — 2026-11-24

### Added
- **The release archive is verified before anything is unpacked.** The app
  downloads `SHA256SUMS` together with the release zip, checks the hash and
  hands the verified local files to the bootstrap through
  `VIBEFORMA_UPDATE_ZIP` and `VIBEFORMA_UPDATE_SUMS`, never through the
  command line. `install.ps1` verifies the archive on its own download path
  too, and a missing sums file, a missing line or a mismatch stops the
  install before unpacking.
- **Updates wait for file work.** An update is deferred while a recording
  is in flight or `FileJobs` still has an unfinished single job or folder
  batch; in `auto` mode it retries by itself once the work completes. The
  deferred text and the notification name the recording or transcription.
- **Release notes come from the CHANGELOG.** The release workflow writes the
  current version's section into `RELEASE_NOTES.md` and attaches it as the
  GitHub release body, so a release is never published empty.

### Changed
- **A source checkout says so.** Running from a git checkout (a
  `pyproject.toml` beside `app/`, no install marker) shows a clear
  `source_checkout` state instead of installing a release zip over the
  sources; an installed copy updates as before.
- The updates documentation page describes the job-aware deferral and the
  checksum check before unpacking.

### Fixed
- **A failed relaunch no longer tears the service down.** The service shuts
  down only after the new process really started; when the spawn fails it
  keeps running and reports a failed install, and the interpreter is looked
  up in the installed copy and then in the parent dev clone.

## 0.4.3 — 2026-11-23

### Added
- **The update check is always in sight.** The settings window header now
  carries the running version and a Check for updates button next to it on
  every page. A click checks GitHub and answers right in the window: the
  latest version, an available release with Download and Later, a network
  failure, or a request to wait while a recording finishes. Download runs
  the same installation command as before and restarts the app; Later
  dismisses the offer until the next check. The duplicate check button at
  the bottom of the System page is gone; the update toggles stay.

## 0.4.2 — 2026-11-23

### Fixed
- **Rare 10–20 s waits before the final text are gone.** A live partial now
  reads only the last 10 seconds of the take and decodes greedily at one
  temperature, so it no longer holds the engine lock for the whole growing
  buffer. The final dictation pass keeps beam 5 and a two-step temperature
  fallback (0.0 and 0.2) instead of six steps. Each partial's duration is
  logged: above 2 s as `Slow partial`, otherwise at debug level. File mode
  keeps its full temperature fallback and its behavior is unchanged.

## 0.4.1 — 2026-11-23

### Added
- **System audio capture.** A take can now record what the computer plays
  instead of the microphone: set `"audio_source": "system"` in `config.json`
  and press the hotkey; the same hotkey stops the take. The default output
  is captured through its WASAPI loopback (works on Bluetooth, USB and HDMI
  outputs, not only the on-board jack), so a YouTube video or a film can be
  transcribed. Silence auto-stop and live partial text are off in this mode;
  `max_record_s` still applies. An unavailable loopback shows a clear
  notification instead of pasting an empty result. The Sound source switch
  (Microphone / System audio) now lives on the Settings window's Record tab;
  it ships in this same release.
- **A PortAudio device refresh.** When Windows re-creates an audio endpoint
  while the service runs, the cached device table is re-read once and the
  same capture plans are retried, so a 48 kHz WASAPI take comes back without
  restarting the application. The log line now names the host API
  (`api=Windows WASAPI`) next to the device and rate.

### Changed
- **The speech band is kept whole.** The resampler from a device rate to
  16 kHz now uses 127 taps with a Kaiser beta of 10 instead of 25/8: flat to
  6 kHz, aliases from 9 kHz suppressed (previously a 9 kHz tone folded to
  7 kHz at -13.7 dB).
- **The VAD keeps the beginning of a phrase.** `speech_pad_ms` grows from 30
  to 400 and `min_silence_duration_ms` from 250 to 1000, so the first word
  and the closing punctuation survive in both dictation and file mode.
- `soundcard>=0.4.6` joins the runtime dependencies for the loopback.

## 0.4.0 — 2026-11-22

### Added
- **Batch folder transcription and a visible progress strip.** Pick
  **Transcribe folder…** in the tray or call `--transcribe-folder <dir>`:
  every supported audio and video file in the folder (top level by default,
  `--recursive` for subfolders) joins the same queue and the same engine, one
  file at a time. Outputs land beside each source or mirror the tree under
  `--out`; an existing output is skipped unless `--force`; two sources with
  the same stem make the second one a recorded failure, not a stopped batch.
  One bad file is recorded and the rest continue. Dictation keeps priority: a
  batch pauses between segments and resumes on the same file. Cancel stops
  the current file and the queue. The CLI answers with a JSON summary and
  exit codes 0/1/2/3/4 (4 = nothing to transcribe). The HUD now shows a real
  bottom strip for a single file and a batch: a moving bar, the current file
  name, its percent, the batch counter `N/M — P%`, distinct
  queued/running/paused/done/error states, the error of one file while the
  batch goes on, and a result that hides 8 s after the end. The dictation
  overlay, the hotkey and drag behaviour stay untouched.

### Changed
- **Batched file transcription for long files.** File jobs at or above 60 s
  now run through `faster_whisper.BatchedInferencePipeline` on the same loaded
  model, in 600 s blocks, with the same language, VAD, prompt and
  anti-hallucination settings; short files and dictation stay sequential. If
  the batched path is unavailable or fails mid-file, the job falls back to the
  sequential path without duplicates. New keys: `file_batched` (default true)
  and `file_batch_size` (default 8, kept within 1-16). Measured on
  `long_ru.mp4` (660 s, large-v3-turbo, cuda float16): 5.21x against the
  sequential run (103.6 s vs 19.9 s median), CER 0.79 % on `long_ru.mp4` and
  0 % on `test_ru.wav`, peak RSS 1.00x.

### Fixed
- **No popup when the target window changed.** A hotkey dictation that
  finishes in another window no longer asks where to paste: with
  `confirm_focus_change` on, the text waits in the panel draft with its
  insert, correct, copy, dictionary and cancel actions; with it off, the
  text goes to the clipboard as before. The Tk focus dialog, its
  `ask_focus_change` helper and the `focus.*` locale keys are gone.

## 0.3.0 — 2026-11-22

### Added
- **File transcription.** The same faster-whisper engine now takes audio and
  video files (mp4, mkv, mov, webm, mp3, wav, m4a) in addition to the
  microphone. PyAV decodes the file to 16 kHz mono float32 with a decoder of
  our own: faster-whisper 1.2.1 passes `metadata_errors` to `av.open`, which
  av 19.0.2 rejects, so a path handed to `transcribe` raised TypeError.
  Recognition yields segments with start and end times; no ffmpeg binary is
  needed.
- **TXT, JSON, SRT and VTT output.** Results land beside the source file by
  default (`--out` overrides); an existing file is not overwritten without
  `--force`. JSON carries the text, language, model, duration and the
  segments with their timestamps.
- **File job queue with dictation priority.** One queue, one worker, one
  running job. A dictation that starts while a file is being transcribed
  pauses the job between segments and resumes it when the service is idle
  again; cancel is cooperative; progress is measured against the file
  duration.
- **Tray action and HUD progress.** Tray -> **Transcribe file...** opens a
  file dialog and queues the job; the panel shows its own line
  ("Transcribing: 42%") without touching the dictation number; a finished
  job offers **Open result folder**.
- **OpenAI-compatible endpoint.** `POST /v1/audio/transcriptions` takes
  multipart form data (`file`, `model`, `language`, `response_format`,
  `prompt`, `temperature`), accepts `Authorization: Bearer` and
  `X-VibeForma-Token`, answers `json`, `text`, `srt`, `vtt` and
  `verbose_json`, and refuses a file longer than `file_max_sync_s` (900 s)
  with 413 pointing at `/jobs`.
- **Job API.** `POST /jobs`, `GET /jobs/<id>`, `DELETE /jobs/<id>` and
  `GET /jobs/<id>/result?format=...` for long files, plus
  `GET /capabilities` and new `file_mode`, `jobs_running` and `jobs_queued`
  fields in `GET /health`.
- **CLI over a named pipe.** `--transcribe` asks the running service over
  the current user's pipe (`VibeForma-<user>` under the pipe namespace,
  owner-only DACL), needs no port and no token, prints progress to stderr and
  the result to stdout (`--json` for a machine-readable answer). Exit codes:
  0 success, 1 service or job error, 2 bad arguments, 3 cancelled. `--help`
  prints the whole contract.
- **Launcher and discovery.** `run.cmd` without arguments still starts the
  panel with `pythonw.exe`; with arguments it forwards them to
  `python.exe main.py`, so stdout, stderr and the exit code reach the caller.
  `location.json` is now schema 2 and publishes `launcher`, `python`,
  `entry`, `pipe`, `formats`, `languages` and the limits, written atomically
  and without secrets.
- **Config and limits.** `file_roots`, `file_max_mb`, `file_max_s`,
  `file_max_sync_s`, `job_keep_s` and `file_word_timestamps` join the
  defaults; an existing `config.json` keeps working.

## 0.2.4 — 2026-11-22

### Added
- **Recognition overlay.** While the model turns a phrase into text, the
  panel dims and a fast percentage runs across it, with a thin ice-to-cyan
  line underneath. The counter rises quickly, holds below 100% while the
  model is still busy, and jumps to 100% only when the text is ready (the
  recognizer reports no measured percentage, so the number is an animated
  estimate). The overlay fades out as the recognized text appears.
- **Settings history is a table.** The History section fills the right side
  with a sortable-by-time table (when / chars / application / text), a phrase
  search, and three filters — application, date (today, 7 or 30 days) and
  direction (inserted or copied). Rows are selected (several at once), Delete
  works via the button or key, and the actions sit above the table. The two
  history switches stay below it; the settings window now sits above the
  monitoring panel so the table is not covered.
- **Panel dictation.** The monitoring panel has a microphone button again.
  Press it and the recognized text stays in the panel, with **Edit**,
  **Copy**, **Insert at the cursor** and **Cancel** buttons underneath — no
  separate popup. Insert pastes into the window you focus after the draft
  appears and keeps a maximized window maximized; if no window is picked,
  the text goes to the clipboard. The **‹ ›** arrows in the panel header
  flip through saved dictations when history is on, and the same action
  row works on the shown record. The panel keeps its top edge and grows
  downward, so the header and the arrows stay in place. With the panel
  focused, the hotkey starts a new panel draft and clears the history view.
  The hotkey flow from other windows is unchanged.
- **Snippets.** A spoken trigger becomes prepared text after recognition:
  the match is literal, case-insensitive and respects word boundaries, the
  longest trigger wins, one pass runs, and the text keeps its line breaks.
  The section has add / update / remove, import and export as JSON, and a
  preview of what a sample phrase becomes; up to 500 pairs.
- **Local statistics.** A Statistics section counts dictations, words,
  characters and seconds per day in `stats.json` beside `config.json`.
  Only numbers are stored, never the text; the table can be reset.
- **Dictionary learning.** The panel draft, history and the dictionary
  dialog turn a correction into a pair "as heard -> as needed"; when the
  same replacement repeats, the settings window offers it as a suggestion.
  A pair enters the dictionary only after an explicit confirmation, and the
  small corrections file stays on this computer.
- **Text rules (off by default).** A spoken correction ("no, more precisely",
  "I mean") replaces the abandoned phrase from its start with the new
  wording, or drops it when nothing follows; spoken enumerators become a
  numbered list. Deterministic and offline, no model.
- **Hold to talk.** The hotkey can work as a hold key: press, speak, release
  to stop, instead of the press-to-start / press-to-stop toggle.
- **Esc cancels a dictation.** The listener exists only while a dictation is
  in flight, so Esc keeps its ordinary meaning everywhere else.
- **External hook (off by default).** The recognized text goes to the user's
  command on stdin, UTF-8, without a shell; the timeout is kept inside
  1-30 s. A failure or a timeout is a status line in the log, never the text,
  and it never breaks the insertion.
- **Command line.** `--toggle`, `--cancel` and `--status`: the last one reads
  `status.json`, which the service writes on every state change, and refuses
  an answer older than 60 s.
- **A local API for forms.** `GET /health` says whether the service is up,
  which model is loaded and whether it is idle; `POST /transcribe` takes a
  16 kHz mono WAV (up to 10 MB, one call per second, idle only) and deletes
  the temporary file. The settings switch starts and stops the listener live,
  and the key is minted and saved on the first start, so a hand-written
  config with the switch on still works.
- **Automatic API port and discovery.** If the configured port (8787 by
  default) is busy, the service binds a free loopback port instead of
  silently losing the API. It publishes
  `%LOCALAPPDATA%\VibeForma\location.json` with the config path, the actual
  port and the API state, so a form reads the endpoint from one file and
  never hardcodes a port. `/health` now identifies the app and names the
  actual port.
- **Hotkeys tab.** Settings lists every key the app listens for: the
  dictation hotkey (toggle or hold-to-talk), Esc cancelling a phrase,
  Ctrl+Enter inserting a panel draft, the paste keys, and the settings and
  history shortcuts. Only the dictation hotkey is editable; the rest are
  fixed and shown for reference.

### Fixed
- **Microphones that only open at 44.1 or 48 kHz.** Capture follows the
  device: WASAPI at the device rate in mono, then in stereo when the device
  offers it, the legacy host API at its native rate, and 16 kHz only as the
  last resort. A rate above 16 kHz is converted by a windowed-sinc resampler
  with a real stopband instead of linear interpolation, so speech no longer
  picks up aliasing from the rate conversion.
- **A failed device open is retried once** through the clean path, and the
  log names the one-line reason for the fallback.

## 0.2.3 — 2026-11-20

### Removed
- **The microphone icon is gone from the monitoring panel.** It could not
  place the cursor or insert text reliably; dictation is started with the
  hotkey only.

### Added
- **Update button on the panel.** When a newer release is found, a blue
  **Update** button appears on the monitoring panel next to the close icon.
  It installs the release through the same GitHub bootstrap as the README
  and restarts the service.
- **Updating section in the README (en/ru).** The manual command is spelled
  out, including `-Target` for an install outside the default folder.

### Changed
- **The repository is English-only outside localization resources.** Code,
  comments, logs, the changelog and commit messages are English; Cyrillic is
  allowed only in `app/locales/*.json`, the installer's Russian texts, the
  ru/uk ASR prompts and `README.ru.md`. A test (`tests/test_english_only.py`)
  enforces the rule.
- **Updates are the plain GitHub installation.** The Update button and the
  automatic check use the same command as the README: the release zip from
  GitHub, no extra secrets and no extra install step.

### Removed
- **The separate Windows setup and its build tooling are gone.** The release
  is a plain zip with `SHA256SUMS`; the release workflow needs no secrets,
  and the packed-setup docs were removed with it.

## 0.2.2 — 2026-11-20

### Changed
- **Settings got a redesign.** A sidebar with six sections replaces the tab
  strip: every section has a heading and a one-line description, rows are
  grouped with hairlines, boolean options are switch-style toggles, and the
  footer with Save / Cancel stays pinned at the bottom. `Ctrl+F` focuses the
  search, `Ctrl+S` saves, `Esc` closes.
- **Rounded, dark window chrome.** The settings window and the model-switch
  dialog use the Windows 11 rounded corners and a dark title bar; the
  borderless monitoring panel is clipped to rounded corners as well.

## 0.2.1 — 2026-11-20

### Fixed
- **Shortcuts launch the app directly.** Desktop, Start menu and autostart
  shortcuts now run `pythonw.exe main.py` instead of `run.cmd`, so a broken
  `.cmd` association no longer blocks the launch. The installer starts the
  service the same way.
- **The monitoring panel can be brought back.** The tray has **Show panel**,
  and launching the app again asks the running instance to show the panel
  instead of exiting silently.
- **The settings footer is always visible.** Save / Cancel are packed before
  the expanding notebook: at 150% scaling the tab content scrolls and the
  buttons are not cut off.

### Added
- **Install folder choice.** The installer asks where to install (default
  `%LOCALAPPDATA%\VibeForma`); `--target` and the bootstrap `-Target` set the
  folder without the question, for example `D:\VibeForma`. The README (en/ru)
  describes the choice.

## 0.2.0 — 2026-11-20

### Added
- **A Quick start at the top of the README.** README (en/ru) now opens with
  the one-command PowerShell install (`irm .../install.ps1 | iex`), what it
  does, where it installs, and the bootstrap options `-Model`, `-Cpu`,
  `-DryRun`, `-NoRun`, plus an honest note that only released builds are
  installed, and the source installer flags from `install.py --help`.
- **A support report and a troubleshooting guide.** `--doctor`
  (`run.cmd --doctor`, tray → **Diagnostics…**,
  Settings → **System** → **Diagnostics…**) checks Python and the service
  dependencies, the model on disk, the CUDA/CPU profile, the microphone,
  the hotkey, update settings, disk space and the privacy switches, prints
  `OK` / `WARN` / `FAIL` and exits 0 or 1. The Tk window has a
  **Copy report** button. The report is read-only and never contains
  dictated text, window titles, `hotwords`, the dictionary, the history or
  the HTTP token. `docs/TROUBLESHOOTING.md` covers the microphone, a busy
  HTTP port, disk space, model loading, the hotkey, insertion and updates;
  README (en/ru) links it and answers "where the audio goes" and
  "what stays on disk".
- **Release notes at update time.** The update notification carries a short
  plain-text excerpt of the release notes, and the tray adds **What's new
  in …** that opens the https release page only. A release without a page
  keeps the plain notification.
- **An error catalog, a Russian installer, calmer settings.** Every UI
  error — microphone, model download or load, recognition, a bad dictionary
  file — now comes from `app/errors.py`: a plain message plus a next action,
  localized; the raw exception text goes only to the log. The installer
  speaks Russian on a Russian Windows (English fallback) in the setup
  dialog, the console menu and the final line. Settings gained a search
  field, a Reset button (the model, dictionary and history are kept), Save
  no longer closes the window and confirms in place, and a model switch
  shows its progress inside the settings window. The Russian docs use one
  term for the panel.
- **Dictionary and history.** A Dictionary tab keeps term -> replacement
  pairs: terms go into the recognition prompt, replacements are applied
  after recognition (case-insensitive, longest term wins), and JSON import /
  export plus a sample preview make the list easy to check. An opt-in
  History tab stores the last 100 dictations locally in `history.jsonl`
  with copy, paste again, delete and clear; turning it off deletes the file,
  and the dictated text is never written to the log. "Undo last insert"
  sends Ctrl+Z by virtual key only to the same window within 30 s and warns
  instead otherwise; "Restore clipboard" returns the clipboard from before
  the dictation.
- **The installer is a transaction.** Before writing anything it checks
  Windows 10 build 1809+, x64/ARM64, Python 3.10–3.14, free space
  (model + 4 GB) and the target folder (empty, an existing install, or a
  folder marked by `.vibeforma-install.json`). System folders, Program
  Files, drive roots and the profile root are refused. The first failed
  step stops the chain — no shortcuts, no config, no launch; a failed first
  install removes its folder, an existing install is restored from a
  backup. Every step, command and error tail goes to `install.log`
  (`%LOCALAPPDATA%\VibeForma\logs`, `--log` overrides), and the console
  prints the path. A rerun continues from the failed step, reusing the
  venv, model and config already in place.
- `install.ps1` installs a released build only: without a release zip it
  stops with an explanation instead of falling back to the main branch.
- **CI and a test suite.** GitHub Actions runs the tests on Windows and the
  platform-independent subset on Ubuntu (`-m "not windows"`), plus a ruff
  gate. The 34 tests need no model, GPU or network: config load/save and
  atomic replace, en/ru locale key and placeholder parity, version-to-changelog
  sync, `updater.version_tuple` and release parsing, clipboard insertion with
  substituted clipboard/keyboard modules, the installer with a substituted
  `subprocess`, and the HTTP API guards (loopback, idle, known path).
- `requirements-dev.txt` with pinned `ruff`, `pytest` and `pytest-cov`.
- `tools/ruff_gate.py` and `tools/ruff-baseline.json`: the 164 findings of
  0.1.9 are a recorded ceiling; any new finding fails CI, while fixing the
  old ones stays a separate cleanup task.
- README badges and a local test command.
- **Consent-based updates.** A release ships `SHA256SUMS` next to the zip;
  `auto_update` defaults to `notify`: the tray offers Update / Later, and
  only an explicit opt-in installs without asking. The `updating` state
  blocks the hotkey and recording.
- `tools/build_release.py` and `.github/workflows/release.yml`: build the zip
  with `test_ru.wav` and write `SHA256SUMS`.
- `test_ru.wav` is now part of the repository and the release; `install.py`
  copies it and gained `--selftest`.
- **A CPU profile: the installer fits the machine.** Base dependencies come
  from `app/requirements.txt`; the CUDA wheels (`nvidia-cublas-cu12`,
  `nvidia-cudnn-cu12`) are installed from `app/requirements-cuda.txt` only
  when CUDA is detected, so a CPU install no longer downloads them. On CPU
  the dialog preselects the `small` model and `config.json` gets
  `device: "cpu"`, `compute_type: "int8"`; an existing config that still
  says `cuda` on a machine without CUDA is corrected. The recognition
  language defaults to the Windows locale (`en` when no code matches) and
  `--language` overrides it.
- **Migration from WhisperDictation.** When the old
  `%LOCALAPPDATA%\WhisperDictation` folder is found, its `config.json`
  (with `hotwords`) and downloaded `models` are copied into the new install,
  and its desktop/startup/Start menu shortcuts are removed, so two copies
  never autostart. The old folder is copied, not deleted.
- **Uninstall.** `uninstall.cmd` / `uninstall.py` (stdlib) remove the
  shortcuts, the startup entry, the Settings > Apps record and the service
  files; models and `config.json` are kept unless `--remove-data`, so a
  reinstall starts offline. `Settings > Apps` and the Start menu now list
  VibeForma; the version is shown in the settings window.
- **A three-step first-run wizard.** Language (interface and recognition),
  microphone (live level and a test phrase whose recognized text is shown,
  never inserted), and the hotkey recorded by pressing it. The hotkey is
  checked with `pynput.keyboard.HotKey.parse`; modifiers alone are refused,
  a Windows-reserved combination is a warning. "Skip" writes safe defaults;
  the wizard reopens from the tray and from Settings > System, and the new
  `onboarding_done` flag (default `false`) remembers that it ran.

### Changed
- **The one-command install from GitHub is the main path.** The README says
  so explicitly: the bootstrap command installs the latest release into the
  user's Python environment.
- **Code hygiene: the service package, typed modules, blocked lint, pinned
  dependencies.** `app/main.py` is a 46-line entry shim over the new
  `vibeforma` package (`service`, `actions`, `settings_ops`, `update_ops`,
  `http_api`, `updates`, `selftest`, `app`, `util`, `base`); the installer
  is a flow plus `install_core`, `install_env`, `install_steps` and
  `install_system`; `SettingsWindow.__init__` builds the window through
  named step methods; the model catalog lives in one module. Strict mypy
  covers the package in CI. Ruff is blocking with the whole recorded set
  fixed (blind catches in UI, ctypes and PortAudio boundaries are narrowed
  or suppressed with a reason; `%` formatting is gone). The service venv
  installs from hashed locks (`app/requirements.txt` and
  `requirements-cuda.txt`, generated from `requirements.in` /
  `requirements-cuda.in` with `uv pip compile --generate-hashes`), split
  base / CUDA as before.
- **Insertion knows its target and leaves your clipboard alone.** When the
  window that was active at the hotkey press is no longer in front,
  VibeForma no longer steals the focus: it asks "Paste into the current
  window / Copy / Cancel" (30 s without an answer means Copy; without a
  dialog the text is only copied). The previous clipboard is restored only
  when `GetClipboardSequenceNumber` shows that nobody wrote to it in the
  meantime — an empty clipboard is restored too (it used to be skipped) —
  and the restore can be turned off in settings.
- On Windows 10+ the dictated text is marked as excluded from the clipboard
  history and cloud sync (`ExcludeClipboardContentFromMonitorProcessing`,
  `CanIncludeInClipboardHistory=0`, `CanUploadToCloudClipboard=0`); the
  settings note states that other clipboard managers may still keep it.
- **Notifications no longer show the dictated text by default** — "Inserted,
  N chars"; the phrase appears only with the new "show the dictated text in
  notifications" opt-in. A tray message explains when the text was left in
  the clipboard because the window changed.
- New settings (System tab): ask on a focus change, exclude from the
  clipboard history, show the dictated text in notifications. Defaults keep
  the private behavior: ask, exclude, hide.
- The service window and launcher are titled VibeForma instead of
  WhisperDictation; shortcuts are created on the desktop, in the Start menu
  and in startup.
- Settings refuse an invalid hotkey instead of saving it; a changed hotkey
  starts the new listener before the old one stops, and a failed start keeps
  the previous combination with a visible notification.

### Fixed
- The settings window opens at one stable size and place. Its geometry is
  computed once from the tallest tab, clamped to the screen (short screens
  scroll instead of cutting fields off), centred on the monitor and given a
  minimum size; every tab body scrolls with a dark scrollbar that appears
  only when needed, and the Save/Cancel footer stays visible. Spacing scales
  with the display DPI, and the footer is separated from the content.
- The monitoring panel no longer stretches during dictation. Its height is
  computed from the base on every change (it used to be recomputed from the
  previous, already grown height, so the panel ratcheted taller and crawled
  past the screen edge); it now follows the text the widget actually shows,
  keeps its bottom edge in place and returns to the base size when the text
  is short.
- A fresh default install no longer refuses itself: the installer wrote
  `install.log` into `%LOCALAPPDATA%\VibeForma\logs` before the target
  preflight, so the empty-folder check saw a non-empty target. The log
  opens after the preflight and buffers its first lines.
- `--selftest` and `--doctor` find `test_ru.wav` in a fresh git checkout
  (the file sits at the repository root, not in `app/`); an installed copy
  is unchanged.
- `install.py --dry-run` no longer creates `install.log` in the default
  data folder: the plan is printed only, and a log is written only when
  `--log` names a file (matching "execute nothing").

### Security
- **The log no longer names windows or quotes dictation.** The service used
  to write the paste target's window title at recording start and after each
  paste; it now records only the character count and the window handle.
  `log_window_titles: true` brings the title back for a diagnosis. The
  dictated text was never logged and still is not.
- **The local HTTP API needs a token and is bounded.** With `http_api` on,
  `http_token` is mandatory — the server refuses to start without it; every
  request needs `X-VibeForma-Token` (constant-time compare),
  `Content-Type: audio/wav`, a body up to 10 MB and at most one request per
  second. The request moves the service to `processing`, and the temporary
  WAV (`_http_in_*.wav`) is deleted in `finally`, success or failure.
- **The panel has a privacy mode** (the eye button): the streaming and last
  text are hidden, the mic level stays, and the status line disappears 30 s
  after it was set. `hud_privacy: true` starts the panel in this mode.
- README (en/ru) gained "What stays on disk" and the HTTP API contract.

## 0.1.9 — 2026-11-20

### Fixed
- **The monitoring panel keeps its size at any display scaling** — its
  pixel geometry (width, height, paddings, level bar) scales with the DPI
  factor like the rest of the UI (at 150% it had shrunk 1.5×).

### Added
- **A record button on the panel** (🎤 / ⏹ while recording): clicking it
  starts and stops dictation — the same state-guarded toggle as the hotkey.

### Fixed
- The status line shows the actual hotkey ("Ready — Ctrl+Alt+Space")
  instead of the raw "{hotkey}" placeholder — in the panel and the tray
  tooltip alike.

## 0.1.8 — 2026-11-20

### Fixed
- **Tab labels are readable now.** The clam theme ignores a static tab
  foreground, so the inactive tabs rendered near-invisible dark-on-dark.
  All tab text colors now go through the style state map (white on the
  selected tab, light gray on the rest).

## 0.1.7 — 2026-11-20

### Fixed
- **The relaunch after an update now really starts.** Even with the
  non-daemon spawner (0.1.6), `os.startfile("run.cmd")` turned out to be a
  silent no-op in some session contexts. The service now relaunches itself
  as a detached `pythonw` process directly — no `.cmd` wrapper, no flashing
  console. Proven end-to-end in a sandbox: an old install finds the release,
  applies it and comes back up on the new version by itself.

## 0.1.6 — 2026-11-20

### Fixed
- **Auto-update restart actually restarts.** The first real update cycle
  (0.1.4 → 0.1.5) applied fine but the process exited before the delayed
  relaunch fired — the relaunch thread was a daemon and died with the
  process. It is non-daemon now, so `run.cmd` really starts the updated
  service.

## 0.1.5 — 2026-11-20

### Fixed
- **Crisp text at Windows scaling >100%** (150% is the common laptop default):
  the service and the installer's model dialog are now DPI-aware — Tk renders
  natively instead of a stretched bitmap that made all labels blurry.
  Fixed-pixel sizes (slider lengths, note wrapping) scale with the DPI factor.
- The settings drop-downs are dark-themed now (they were glaring white) and
  the small helper notes are brighter and slightly larger.

## 0.1.4 — 2026-11-20

### Added
- **Model choice at install**: without an explicit `--model` the installer
  shows a Tk dialog — four models with size and description, Install/Cancel
  (Cancel stops the installation cleanly). Fallbacks: a console menu when a
  tty is attached but Tk is unavailable; the default `large-v3-turbo` silently
  on an unattended run. On an existing install the configured model is kept.
  `install.ps1` no longer pre-selects a model (`-Model` stays optional).
- **Model switching in settings**: the *Model & language* tab has the model
  selector (with a per-model description) and the "keep the previous model
  on disk" switch (`model_keep_old`, default on). Switching downloads the
  new model first, reloads the service without a restart and — only when
  keep-old is off — deletes the previous model from the service folder; a
  model in the shared Hugging Face cache is left there (honestly noted in
  the dialog). A failed download reverts to the previous model.
- **Switch progress dialog**: phases download → load → (remove) → done,
  with a close button at the end; a dictation cycle in progress reports
  "busy" instead of switching.
- Settings window reorganized into tabs — Recording / Model & language /
  Appearance / System (ttk.Notebook, dark theme) — the window no longer
  clips at the bottom.

## 0.1.3 — 2026-11-20

### Added
- Auto-update: a background check for a newer GitHub release every 2 h by
  default (first pass ~90 s after startup, only while idle). A newer release
  is downloaded and installed into the same folder, then the service
  restarts itself.
- Settings section "Updates": auto-check on/off, interval (1–24 h), and a
  "Check now" button with a visible result.
- The startup log line includes the service version.

## 0.1.2 — 2026-11-20

### Added
- **One-command install**: `irm https://raw.githubusercontent.com/FormaMindPro/vibeforma/main/install.ps1 | iex`
  — the bootstrap downloads the latest release (or the main branch), unpacks
  it and runs the installer; options via
  `iex "& { $(irm …) } -Model large-v3 -NoRun"`.

### Changed
- Languages in the tray and settings are written as endonyms — every
  language in its own script (English, Russian, Ukrainian, German,
  Japanese…). Codes are still stored in config.json.

## 0.1.1 — 2026-11-20

### Changed
- Recognition language is **pinned exactly** — no per-phrase guessing. The
  model recognizes exactly the chosen code; `auto` removed from the tray and
  settings selectors. Product default: `en` (was `auto`). A legacy `auto`
  value in config.json maps to `en`.

## 0.1.0 — 2026-11-20

First international release.

- Local voice dictation for Windows: hotkey → speak → text inserted into the
  focused field (clipboard + layout-independent Shift+Insert, old clipboard
  restored)
- Recognition language: auto-detection per phrase or a pinned code (26 codes
  in the UI); per-language prompt presets; user terms via `hotwords`
- Interface localization: English and Russian (`app/locales/*.json`,
  drop-in files for more languages)
- Monitoring panel: mic level, Silero VAD, near-real-time streaming partials,
  transparency slider, autogrow
- Settings window applied live (no restart): silence pause, streaming
  interval, max recording, paste method, sounds, hotkey, input device,
  autostart
- Tray menu: pause, input device, model switch without restart, recognition
  language, logs folder
- Models: large-v3 / large-v3-turbo / medium / small; models live in
  `models/` inside the service folder or the shared Hugging Face cache;
  offline-first loading (network only for a first download)
- Installer `install.cmd` / `install.py`: venv → dependencies → model →
  shortcuts (branded icon) → launch; flags `--model`, `--target`,
  `--dry-run`, `--cpu`, `--no-run`
- CUDA float16 on NVIDIA GPUs, automatic CPU (int8) fallback
- Single-instance lock, rotating logs, machine selftest (`run.cmd --selftest`)

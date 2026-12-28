# GitHub prep log — FitSense

Public-repo preparation for a resume-linked GitHub push. Every change made
during prep is recorded here (what, why, files touched). Rules followed:
no `git commit`, no `git push` (owner reviews the diff first); no files
deleted without listing them first; `data/body_measurements_dataset/` and
`tests/photos/` not touched; photo-free tests run after each step.

## Baseline (before any prep change)

- Photo-free tests: `python -W ignore -m unittest tests.test_fusion
  tests.test_recommend tests.test_learned` — **23 tests OK**.
- Environment: Python 3.11.18, mediapipe 0.10.21 installed.
- A local-only commit (`c963408`) exists from an earlier push attempt. It was
  never pushed anywhere. Because it contains the per-person CSVs listed
  below, it is undone with `git reset --soft HEAD~1` as step A.1 so those
  CSVs never enter any publishable history. A soft reset deletes no working
  files; everything stays staged for the owner's diff review.
- Website titles checked: input page `FitSense – Intelligent Body
  Measurement System`, results page `Your results – FitSense` — consistent,
  no change needed.

---

## A.1 — Privacy: per-person CSVs out of git

**Why:** `data/cleaned/*.csv` hold per-person rows (age, gender, height,
weight, tape measures) for 21 real people including minors, adapted from a
CC BY-NC-ND 4.0 dataset. They must not be published.

**Files removed from the git index only (NOT deleted from disk):**

- `data/cleaned/body_measurements_clean.csv`
- `data/cleaned/features.csv`
- `data/cleaned/outliers.csv`

**Changes:**

- `.gitignore` — added `data/cleaned/*.csv` with an explanatory comment
  (generated locally by the audit/extract tools).
- Root commit undone (`git update-ref -d refs/heads/main`; a root commit
  has no parent for `HEAD~1`) — the never-pushed commit is no longer
  reachable from any branch, so the CSVs are not in any publishable
  history; index and working files untouched. Verified: 113 files staged
  (116 minus the 3 CSVs), CSVs still on disk.
- `git rm --cached` on the three CSVs above — untracks them; copies remain
  on disk, now covered by `.gitignore`.
- `data/cleaned/audit_report.md` — the "Suspicious measurements" section
  listed individual people (ids, gender, height, weight, single tape
  values). Replaced with aggregates only: flagged/hard-quarantined counts
  per field and per reason category. The `_tbr` heavy-rows sentence named
  row ids; replaced with a count.
- `tools/audit_and_clean_dataset.py` — same fix in the generator so a
  re-run cannot regenerate per-person report lines: report now aggregates
  by field/severity and counts heavily-`_tbr` rows.
- `data/cleaned/training_report.md` — checked: aggregate LOOCV table only,
  no per-person rows or ids. No change.
- `tests/test_learned.py` — `AuditOutputs` tests read the two CSVs at test
  time; they now skip cleanly when either file is absent. Per-person
  specifics removed from assertion comments.
- `README.md` — project-structure line claiming `data/cleaned/` tables are
  "in git" corrected (full README rework in section C).

**Verified:** the three CSVs still exist on disk after untracking;
tools that need the CSVs (`extract_features.py`, `train_model.py`) are
retraining-time tools, not test-time; the only test-time consumer was
`tests/test_learned.py`.

Tests after this step: `py_compile` clean on both edited files; skip
behaviour verified by pointing the test class at an empty temp dir
(2 skipped, 0 failures); photo-free suite **23 tests OK**.

## A.2 — Licence permission + NOTICE

**Why:** recruiters/viewers need an explicit right to clone and run the
project locally for evaluation; third-party and dataset attribution must
be collectable in one place.

**Changes:**

- `LICENSE` — kept the copyright holder name and "All rights reserved";
  added permission to view, clone and run locally for non-commercial
  evaluation (copies needed for that are permitted). All other uses still
  require prior written permission. Added a pointer to `NOTICE`.
- `NOTICE` (new) — credits MediaPipe, Flask, OpenCV, NumPy, Pillow, each
  under its own licence. Licence names/versions verified from installed
  package metadata (mediapipe 0.10.21 Apache-2.0; Flask 3.1.3
  BSD-3-Clause; opencv-contrib-python 4.11.0.86 Apache-2.0; NumPy 1.26.4
  BSD-3-Clause; Pillow 13.0.0 MIT-CMU). Cites the Hugging Face dataset
  `UniqueData/body-measurements-dataset` (CC BY-NC-ND 4.0) and states
  `app/engine/learned_model.json` was trained on features derived from it
  and is included for portfolio/non-commercial evaluation use only.
  Attribution record only — no legal conclusions.

Tests after this step: photo-free suite **23 tests OK** (run together with
A.3 below).

## A.3 — Pre-push guard script

**Why:** make the privacy rules above mechanically checkable before any
push.

**Changes:**

- `tools/prepush_check.sh` (new) — fails if `git ls-files` contains
  `data/body_measurements_dataset…`, `data/cleaned/*.csv`, `tests/photos…`
  or `measurement_outputs…`, or any tracked file over 50 MB; fails if
  `git grep` finds an absolute local user-profile path or the author's name
  outside `LICENSE`/`NOTICE`/`README.md` (the script itself is also
  excluded, and its patterns are split so it cannot match itself).
  Run with Git Bash on Windows: `bash tools/prepush_check.sh`.

**Verified:** passes on this repo (`prepush_check: OK`); negative test in
a throwaway temp repo (tracked `data/cleaned/x.csv` + a leak line) failed
with exit 1 and the expected FAIL lines; temp dir removed afterwards.
Photo-free suite after A.2+A.3: **23 tests OK**.

## B.4 — environment.yml pins

**Why:** fresh-clone reliability; the conda env must match the tested
pip pins.

**Changes:**

- `environment.yml` — `mediapipe>=0.10.14` → `mediapipe==0.10.21`;
  `numpy>=1.26` → `numpy>=1.26,<2.0` (both now match `requirements.txt`).
- `README.md` — added "Tested with: Python 3.11, mediapipe 0.10.21,
  Windows" (kept in the section-C rewrite).

## B.5 — Neural-mask version guard (vision.py)

**Why:** newer MediaPipe builds can hard-crash (C++ abort, uncatchable)
when the segmentation mask is read via `numpy_view()`; the app must not
take the whole server down on a fresh install with a newer mediapipe.

**Changes:**

- `app/engine/vision.py` —
  - `TESTED_VERSIONS = ("0.10.21",)` and a pure helper
    `neural_mask_allowed(version, force=False)`.
  - `_neural_mask_allowed(version=None)` applies the
    `FITSENSE_FORCE_NEURAL_MASK=1` env override and logs **one** warning
    when the mask is skipped, then the existing GrabCut fallback in
    `analyse_bgr` is used (`seg` stays `None`).
  - `detect_person` only calls `numpy_view()` when the guard allows it.
- `tests/test_vision_guard.py` (new) — unit tests for the guard (tested
  version allowed; untested/empty rejected; force flag and env override;
  warning logged exactly once). Imports `vision` but never calls
  MediaPipe (`vision.py` imports mediapipe lazily).

**Verified:** installed mediapipe is 0.10.21 → guard allows. Guard tests
7 OK without calling MediaPipe.

## B.6 — CI workflow + badge

**Why:** recruiters (and the owner) should see at a glance that the
photo-free suite passes on a clean install.

**Changes:**

- `.github/workflows/tests.yml` (new) — Python 3.11 on Ubuntu,
  `pip install -r requirements.txt`, then the photo-free unittest suite.
  The run list adds `tests.test_vision_guard` to the three specified
  modules so the B.5 guard test actually runs in CI.
- `README.md` — tests status badge (repo `Ross-Susal/fitsense`, matching
  the suggested repo name in C.11).

Tests after B: photo-free suite + guard = **30 tests OK** (23 original +
7 guard). The badge itself cannot be verified until the repo exists on
GitHub.

## C — README rewrite (363 → 228 lines)

**Why:** original README repeated reassurances, embedded screenshots of a
previous brand showing a real person, and buried the honest numbers.

**Changes (`README.md` rewritten; `docs/images/.gitkeep` added):**

- New top: one-paragraph summary, badges (CI, Python, MediaPipe),
  "How it works" ASCII pipeline diagram, quick start + tested-with line.
- **Results** table from `data/cleaned/training_report.md` /
  `app/engine/learned_model.json` aggregates (prior vs photo vs chosen
  MAE in cm, per measurement, with n). Under it: n=21, one source,
  leave-one-person-out, variant selected on the same folds so chosen
  numbers are slightly optimistic (nested CV is future work, also added
  to Roadmap); stated plainly that the height+weight prior beats the
  photo alone for most measurements and only shoulder width benefits
  from the photo.
- "Challenges we faced — and resolved" replaced with "Challenges and how
  they were addressed": repeated "resolved in the current build" removed;
  each item labelled **Mitigated** or **Open**, consistent with
  Limitations — loose clothing, hidden chest edge (arms-down) and small
  n are **Open**, not solved.
- Screenshots: no image files edited. `Website_images/` screenshots are
  no longer embedded (they show the old brand and a real person). New
  clearly-marked TODO placeholder section lists the 4 screenshots to
  retake with target filenames in `docs/images/` (`input-page.png`,
  `results-tiles.png`, `what-the-system-saw.png`, `size-cards.png`);
  `docs/images/.gitkeep` added so the folder exists in git. The page
  walkthrough text is kept, lower in the README, without images.
- Kept (condensed): photo guide, walkthrough, limitations, project
  structure, training commands, API table, tests, configuration table.
- **Author** section with placeholders only (LinkedIn / portfolio /
  email as `<YOUR …>`; GitHub handle is the owner's published profile).
- Suggested GitHub settings (apply when creating the repo, not README
  content): repo name **`fitsense`**, topics `computer-vision`,
  `mediapipe`, `flask`, `body-measurement`, `size-recommendation`.

Tests after C: README-only; verified together with D below (30 OK).

## D.12 — download script into tools/

**Why:** all other data/training scripts already live in `tools/`.

**Changes:**

- `download_body_images.py` → `tools/download_body_images.py` (`git mv`).
- `tools/download_body_images.py` — dataset path now resolved from the
  script location (repo root) instead of the caller's working directory,
  so `python tools/download_body_images.py` works from anywhere.
  Not run (would download into the untouched raw-dataset folder).
- References fixed: `.gitignore` comment (A.1), `requirements.txt`
  comment, `NOTICE`, `README.md` (structure + training commands).

## D.13 — legacy env-var aliases removed

**Why:** previous brand prefixes should not be supported in the public
repo; only `FITSENSE_*` env vars remain.

**Changes:**

- `app/engine/vision.py` — removed the legacy model-path and
  min-edge env fallbacks (the `FITSENSE_MODEL` / `FITSENSE_MIN_EDGE`
  variables remain).
- `app/server.py` — products/outputs folders now read `FITSENSE_*` only.
- `tests/test_api.py` — test-photos folder now reads
  `FITSENSE_TEST_PHOTOS` only.
- `docs/SIZE_CHARTS_AND_WAREHOUSE.md` — removed the alias mention.
- `README.md` — configuration table rewritten in section C with
  `FITSENSE_*` variables only. Verified: no legacy-prefix env names
  remain anywhere in the working tree (grep).

## D.14 — MEASUREMENT_METHOD archived

**Why:** it describes the historical v1 method; keep it for provenance
without presenting it as current docs.

**Changes:**

- `docs/MEASUREMENT_METHOD.md` → `docs/archive/MEASUREMENT_METHOD.md`
  (`git mv`; file content unchanged except its banner now points to the
  README "Results" section instead of the old "Accuracy" heading).
- Links fixed: `README.md` documentation list,
  `docs/GRADIENT_RECONSTRUCTION_APPROACH_AND_UPDATES.md` cross-reference.

Tests after D: `py_compile` clean on all edited Python files; photo-free
suite + guard = **30 tests OK**. (`tests/test_api.py` only compile-checked:
running it would load the untouched `tests/photos/` folder.)

## Proposed commit messages (for the owner — nothing committed in prep)

Suggested split, in order (all changes are currently staged together;
`git restore --staged .` then selective `git add` per commit if splitting,
or one commit "Prepare FitSense for public GitHub" works too):

1. `Privacy: keep per-person training CSVs out of git, aggregate audit report`
2. `License: permit local clone/run for evaluation; add NOTICE attributions`
3. `Reliability: pin mediapipe/numpy, guard neural mask by version, add CI`
4. `README: honest results table, challenges reframed, screenshot TODO`
5. `Cleanup: tools/download_body_images.py, drop legacy env aliases, archive docs`

Do not push before re-running `bash tools/prepush_check.sh` on the staged
tree and re-running the photo-free suite.

## Post-push update — website screenshots embedded

**Why:** owner replaced the website screenshots; the README TODO section
should now show the real pages.

**Changes:**

- `Website_images/` — owner replaced 8 old screenshots (deleted:
  `Screenshot 2026-12-22 …` ×8) with 8 new ones
  (`Screenshot 2026-12-28 …` ×8, current FitSense branding). Image files
  not edited.
- `README.md` — TODO placeholder replaced with a Screenshots section
  embedding all 8 new images in walkthrough order (input page; results
  tiles; lengths/shape/scaled view; gradient edges; where-it-measured;
  frontalised; shirt/t-shirt cards; t-shirt/trouser cards), each with a
  caption. Project-structure lines for `docs/` and `Website_images/`
  updated accordingly.
- `docs/images/.gitkeep` — removed (file listed here first): the folder
  was only a placeholder for retaken screenshots, which now live in
  `Website_images/` and are embedded from there.

Verified before push: every embedded link resolves to an existing file,
`tools/prepush_check.sh` passes, photo-free tests pass. Committed and
pushed as a docs-only follow-up after the initial public push.

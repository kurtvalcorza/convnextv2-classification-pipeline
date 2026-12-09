# ConvNeXt V2 Tiny image classification pipeline

DIMER pipeline for **ConvNeXt V2 Tiny** (`facebook/convnextv2-tiny-1k-224`), a pure convolutional network pre-trained as a masked autoencoder and fine-tuned on ImageNet-1k.

> **Non-commercial weights.** The upstream `ConvNeXt-V2` repository releases its ImageNet models under **CC-BY-NC-4.0**, although the Hugging Face card is tagged Apache-2.0. This repository follows the upstream licence; see `MODEL_CARD.md`. The pipeline loads the checkpoint only from a digest-verified local snapshot, returns top-k softmax scores over the ImageNet-1k classes, and adds a bounded fine-tuning workflow that replaces the head for a new set of classes, compares it with majority-class and zero-shot baselines, and exports a SafeTensors adapter.

> **The upstream snapshot is pinned** to Hub commit `f4db009e63145e02b3c075aa64d90ce41bcca4b1` (pinned 2026-09-25). The manifest records every file's byte size and SHA-256, and each LFS digest matched the Hub's record. A Kaggle T4 default-path run on 2026-09-26 completed only after a manual restart (not a one-pass `Run all`); the 2026-10-04 review-fix revision `5570b65` the tier C blob `ef5a609a5e8f` (commit `fa361a4`) and blob `5700491c2140` (commit `d08b3b0`), both on 2026-10-25, each completed a one-pass Colab T4 run with no restart; blob `ab9766b3` passed its default path (2026-10-30) and a scripted DAT20 refusal (2026-10-29) on a hosted Colab T4 (history now, REL14); blob `08ef4efc` (`6e4dd0e`) passed both on a hosted Colab T4 on 2026-11-02 (the current blob on 2026-11-03; history now, REL14); blob `e2d169c3` (`a0f35e3`, lock-header text only) passed both on a hosted Colab T4 on 2026-11-07 (history now, REL14); the current blob `92e4c8f1` (`314ea29`, transformers 5.20.2) passed its default path on a hosted Colab T4 on 2026-12-09 (printed metrics equal to the 4.57.6 run of `e2d169c3`; the DAT20 refusal was not re-run); REL12 (hosted BYOD) and REL2 (browser `Run all`) pending (see [Release status](#release-status)).

## Upstream alignment

- Model: `facebook/convnextv2-tiny-1k-224`
- Revision: `f4db009e63145e02b3c075aa64d90ce41bcca4b1`
- Upstream weight license: CC-BY-NC-4.0 (upstream repository; the Hub card metadata says Apache-2.0)
- Upstream task: single-label classification over the 1000 ImageNet-1k classes
- Repository adaptation: bounded gradient fine-tuning of a new head, with the whole network trained by default or the convolutional backbone frozen
- Executed artifact: `model.safetensors`; `pytorch_model.bin` and `tf_model.h5` are recorded for provenance, never staged
- Preprocessing: the snapshot's `ConvNextImageProcessor` settings (bicubic resize to 256 px, centre crop 224, ImageNet mean/std), re-implemented with torchvision and tested against `ConvNextImageProcessorPil` (transformers 5 loads `ConvNextImageProcessor` on its torchvision backend, which resizes slightly differently; the PIL class reproduces the 4.57.6 processor's output)
- Tutorial sample: `Cleanlab/cifar-10-subset` at commit `bb5a7aabf1d14d2d1e3e49d0d8f917bda3622f75` (MIT), `frog` and `truck` folders

## Quick start

```python
from PIL import Image
from convnextv2_classification_pipeline import (
    SAMPLE_CLASSES, ConvNextV2Pipeline, assign_duplicate_groups, fetch_sample_archive, majority_class,
    read_class_archive, split_dataset,
)

pipe = ConvNextV2Pipeline.from_pretrained(allow_download=True)   # stages + verifies weights/convnextv2-tiny-1k-224
print(pipe.predict(Image.open("photo.jpg"), top_k=5)["predictions"][0]["top_k"])

info = fetch_sample_archive("data", allow_download=True)             # pinned archive, SHA-256 checked
records = read_class_archive(info["path"], classes=SAMPLE_CLASSES)
records, _summary = assign_duplicate_groups(records)                # copies of one photograph share a group
train, held_out = split_dataset(records, train_fraction=0.7, group_key="group")
adapter = ConvNextV2Pipeline.from_pretrained(class_names=SAMPLE_CLASSES)
adapter.finetune(train)                                               # 5 epochs, whole network
print(adapter.evaluate(held_out, majority=majority_class(train)))     # accuracy, balanced accuracy, baseline
adapter.save_artifact("outputs/convnextv2_adapter.safetensors")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`, and run `pytest` for the offline test suite. No weights or dataset are needed: `tests/test_small_model.py` builds a one-block-per-stage `ConvNextV2ForImageClassification` with random weights on 32 px inputs, and the data tests build their own small archives.

## Pinning the snapshot

The snapshot is pinned (see [Upstream alignment](#upstream-alignment)). To move to a newer upstream commit, from the repository root with network access to huggingface.co:

1. Run `python tools/pin_snapshot.py` (or `--revision <commit>`). It resolves `main` to a commit, downloads the four manifest files at that commit into `weights/convnextv2-tiny-1k-224/`, checks each LFS file against the Hub's SHA-256, records the LFS SHA-256 of `pytorch_model.bin` and `tf_model.h5` without downloading them, and writes the commit and digests into the manifest and `MODEL_REVISION`.
2. Commit, then run `python tools/build_notebook.py` and commit the regenerated notebook.
3. Update the commit and digests cited in `README.md`, `MODEL_CARD.md`, `STATUS.md`, `docs/WEIGHTS.md`, `tutorials/README.md` and `docs/release-verification.md`.
4. Run `python tools/validate_release_assets.py` and `pytest`. A new pin invalidates any recorded execution, so the status returns to Candidate until the new commit is run.

## Weights layout

```
weights/convnextv2-tiny-1k-224/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files + 2 reference files)
  preprocessor_config.json   # committed; ConvNextImageProcessor, shortest edge 224, crop_pct 0.875
  config.json                # staged; ConvNextV2ForImageClassification, depths 3-3-9-3, widths 96-768
  model.safetensors          # git-ignored, 114,565,784 bytes; the executed artifact
  README.md                  # staged with the weights
```

## Input ceilings and decision rule

`MIN_IMAGE_SIDE = 8`, `MAX_IMAGE_SIDE = 4096`, `MAX_BATCH = 64`, `NUM_IMAGENET_CLASSES = 1000`, `DEFAULT_TOP_K = 5`. The reported label is the softmax argmax; there is no threshold and no reject option. Adaptation datasets hold up to 5,000 records over 2 to 1,000 classes, with at least 2 images per class. See `MODEL_CARD.md` for what the score means and who owns an abstention rule.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/convnextv2-classification-pipeline/blob/main/tutorials/convnextv2_classification_colab.ipynb)

`tutorials/convnextv2_classification_colab.ipynb` is declared `E2E` / `GUIDED` under DIMER Notebook Specification 2.5 and is **standalone** (§4); since 2026-10-04 the tutorial builds its own isolated `uv` Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt` and runs every later cell there, so nothing is installed into the kernel and `Run all` needs no restart (**Linux x86_64 runtimes only**): `tools/build_notebook.py` generates it, and it carries the package modules, the model identity, the manifest and the runtime pins, so it runs without this repository. Its default `Run all` path downloads and verifies the pinned CIFAR-10 subset, groups its 200 duplicate and darkened pairs so that no photograph lands on both sides of the split, measures the majority-class and zero-shot ImageNet baselines, probes a blank and a noise image, fine-tunes, evaluates the held-out split with counts and 95% Wilson intervals (zero-shot is already at ceiling on frog versus truck, and the notebook says so), classifies an unseen split, and exports and reloads the adapter. BYOD image and dataset branches are off by default. See `tutorials/README.md` and `docs/release-verification.md`.

## Release status

**Candidate** — The current blob is `92e4c8f1` (`314ea29` on branch `deps/transformers-5.20.2`: transformers 5.20.2 and huggingface-hub 1.32.0, the hashed lock recompiled). On 2026-12-09 its default path (16/16 code cells, exit 0, 0 errors, one pass, no restart) passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`), and every printed metric line equals the 2026-11-07 transformers 4.57.6 run of `e2d169c3`; its scripted DAT20 refusal was not re-run for this blob. Blob `5a5a1e90` (`main` at `f042843`, the filelock 4.3.3 lock bump of PR #9) has no hosted run recorded. The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); see `docs/release-verification.md`.

**History (REL14, 2026-11-07, transformers 4.57.6): Candidate.** Blob `e2d169c3` (`main` at `a0f35e3`, PR #7, the lock-header text naming pillow 13.0.0), the current blob until the transformers 5.20.2 move and history now (REL14), passed on a hosted Colab T4 on 2026-11-07: its default path (16 code cells, exit 0, 0 errors, one pass, no restart) and its scripted DAT20 refusal (one `Refused:` line at cell `convnextv2_classification-33`, no traceback); REL14 for this blob. It differs from `08ef4efc` only in lock-header text (`git diff 6e4dd0e a0f35e3 -- tutorials/convnextv2_classification_colab.ipynb`): the header of `requirements-colab.lock.txt` and its copy in the install cell now name pillow 13.0.0 instead of 11.3.0, so the install cell's `LOCK_SHA256` changed, and the generator revision stamps moved from `0fdd6924075d` to `b5da536e1806`; no locked pin changed. Blob `08ef4efc` (`main` at `6e4dd0e`, the lock-upgrade revision of PRs #5 and #6), which was the current blob on 2026-11-03 and is history now (REL14), passed the same two runs on a hosted Colab T4 on 2026-11-02. Blob `ab9766b3` (code commit `2dfacd0`), which was the current blob on 2026-10-30 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); its default path (2026-10-30; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-10-29; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `convnextv2_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).

**History (before REL14): Candidate.** The snapshot is pinned (`f4db009`). The default-path execution recorded on 2026-09-26 (Kaggle T4, exact notebook blob `f7d1d0f11ae1`, commit `8356fef`, both BYOD branches off) needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence; its split was not duplicate-aware. The 2026-10-04 review-fix revision (uv isolated environment, duplicate-aware split, guided layer) ran in one pass on a fresh Colab Tesla T4 on 2026-10-04, the tier C blob `ef5a609a5e8f` (commit `fa361a4`) did the same on 2026-10-25 (Colab CLI, 16/16 code cells, 142.8 s), and so did blob `5700491c2140` (commit `d08b3b0`, 2026-10-25, 150.7 s; held-out zero-shot 60/60, fine-tuned 59/60). On one seeded split of 60 held-out CIFAR-10 thumbnails, accuracy was 1.000 for both the zero-shot ImageNet mapping and the fine-tuned head (majority baseline 0.500, untrained head 0.8167), so the fine-tune shows no measurable gain there; one runtime. The historical-wording blob `c2525d1c` (commit `3f0a95c`; the current blob on 2026-10-26, history now, REL14) ran its default path in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 16/16 code cells, 124.1 s; zero-shot 60/60, fine-tuned 59/60, at ceiling). REL12 BYOD exercise and REL2 browser Run all pending before promotion: release step 7 has not been run. Static checks, unit tests and the small-model test do not constitute notebook execution evidence; `docs/release-verification.md` defines the release gate.

## Documentation

- `MODEL_CARD.md`: MODEL_CARD_SPEC 1.2 card, provenance, input/output contract.
- `docs/WEIGHTS.md`: weight and sample-data provenance, pinning and hosting notes.
- `STATUS.md`: release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are CC-BY-NC-4.0 (non-commercial) according to the upstream repository, although the Hub card is tagged Apache-2.0, and the tutorial's sample archive is MIT; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.

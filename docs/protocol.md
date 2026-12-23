# Short-run protocol

These are the rules for the first evaluation, which stopped at 2,048 tokens. My edit
missed its target there. [Short-run result](study.md#my-first-edit-fell-short-at-2048-tokens) ·
[Long-budget protocol](mit-replication.md)

## Data

The 30 development cases contain 14 archived newly capped responses, eight
GSM8K train problems sampled with seed 42 from the 200 longest worked solutions,
and eight generated label tasks. The evaluation contains 24 random GSM8K test
problems and eight disjoint label tasks. The source is
[OpenAI's GSM8K release at `3101c7d`](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c).
Question-text deduplication excludes the archived cases and the reserved test
questions from the earlier distillation project.
[GSM8K license](../data/GSM8K-LICENSE.txt)

`study.py freeze` reconstructs both manifests from the original releases. The
frozen evaluation contained 32 questions before the editor received any data.
The editor's fresh session received the development activation summary and the
[editor prompt](editor_prompt.txt). It was not given evaluation generations or
the MIT replacement tensors. Prior exposure through model training is unknown.

## Diagnostic and interventions

A CPU Transformers forward pass independently scores all prefixes with the
official BF16 source weights. The diagnostic captures the gated MLP channels
immediately before the second occurrence of a repeated block. Clean examples
use an interior token of a naturally completed response. Both sets came from
the archived November 28 experiment, with Qwen's public chat template and
retokenized archived continuation text. These are forced prefixes from earlier
checkpoints. Differences in content, position, and generator can affect the
activation contrast.

The [Sol recipe](../data/sol-recipe.json) projects selected MLP columns away
from a normalized direction derived from the signed mean activation contrast.
Eight columns in one matrix were edited at strength 0.25, with no gradient
updates. The baseline and tokenizer are preserved. The
[MIT files](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/edit)
are `manifest.json` and `edit.npz`. Copy them into a directory and use
`python edit.py apply --source <original> --output <mit> --mit <patch-dir>`.
The importer validates both original and reconstructed tensor hashes and
verifies every tensor after writing the separate checkpoint.

## Generation and scoring

The primary protocol uses the pinned tokenizer's chat template, max 2,048
new tokens, seeds 42 and 123, temperature 0.6, top-p 0.95, top-k 20, presence
penalty 1.5, and F16 GGUF throughout. The original thinking-off condition changes
the template and retains the same sampler parameters. This is shorter than MIT's
32,768-token cap.

Repetition means a line or sentence of at least five words appears three times,
or a contiguous block of 6 to 128 tokens appears four times in succession.
This detector can miss internal self-correction without verbatim repeats. EOS
and token-limit stops are counted separately. Math correctness requires a
matching boxed number in the final answer. Non-math correctness requires the
requested JSON array. The evaluation compares the intersection of prompt/seed
pairs. A partial intersection is reported with its observed size.

A promising result needs at least three fewer repeats, at least as many
natural endings, and no drop in strict math matches. Fewer than three baseline
repeats leave the repetition question inconclusive at this sample size and cap.

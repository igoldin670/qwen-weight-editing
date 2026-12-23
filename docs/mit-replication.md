# MIT long-budget replication

MIT’s published patch helped Qwen solve and finish more problems on both question
sets where I compared it with the original weights. Every run below used a
32,768-token limit.

| Run | Checkpoint | Correct | Hit the token limit |
| --- | --- | ---: | ---: |
| [First run](#completed-run), 16 questions, one seed | Original Qwen | 1/16 | 15/16 |
| | MIT patch | **8/16** | **3/16** |
| [Follow-up](#two-seed-follow-up), 8 questions, two seeds | Original Qwen | 0/16 | 16/16 |
| | MIT patch, layers 15 and 19 | 8/16 | 7/16 |
| | [Layer 15 only](#single-layer-comparison) | 6/16 | 7/16 |
| | [Layer 19 only](#single-layer-comparison) | 9/16 | 7/16 |
| [Fresh check](#fresh-questions-for-layer-19-versus-both-layers), 16 questions, one seed | MIT patch, layers 15 and 19 | 9/16 | 3/16 |
| | Layer 19 only | 7/16 | 8/16 |

Layer 19 alone was one answer ahead of the full patch on the follow-up questions
and two behind on the fresh ones, so these samples don’t settle which is better.

This follow-up applies the exact published 50-pass patch to Qwen3.5-0.8B and
evaluates it with thinking enabled. The original and edited GGUF receipts are
[recorded here](../data/gguf-sha256.txt). The original Qwen weights and patch
stay local. The experiment uses no new editor calls.
[MIT write-up](https://rikiyat.github.io/blog/weight-space-programming/)

MIT found a direction in the feed-forward blocks of layers 15 and 19 that it
associated with repeated reasoning. The published patch subtracts that
direction from 64 output columns in each layer. The reconstructed tensors
match the publisher's hashes and change 130,188 stored values. This experiment
tests the resulting checkpoint on a separately selected sample from the same
benchmarks.
[Tensor audit](../data/mit-edit-audit.json) · [Patch instructions](protocol.md#diagnostic-and-interventions)

## Frozen comparison

The [design manifest](../data/mit-replication-design.json) identifies eight
GSM8K and eight MATH-500 questions selected before generation using a fixed
SHA-256 ordering. Previously used or reserved question text was filtered before
selection. Each checkpoint gets one attempt per question, with seed 0 and the
same thinking-mode prompt.

The main run allows 32,768 output tokens in a 34,816-token llama.cpp slot. The
sampler uses temperature 0.6, top-p 0.95, top-k 20, and presence penalty 1.5.
The full-slot penalty window covers all preceding generated tokens. This build
also feeds prompt tokens to the sampler. MIT used vLLM and BF16, while this
local run uses llama.cpp and F16 GGUF. Sampling may differ across the runtimes
even with the same settings.

There is one generation per checkpoint per question. The scorer reads the full
response and its first 2,048 generated tokens. The short-budget numbers use a
slice of the same output. A repeat, a natural ending, a token-cap stop, and a
correct boxed answer are recorded separately. Box extraction follows MIT's
last-box convention. `math-verify==0.9.0` checks mathematical equivalence.
A response can contain a correct box before the token cap.
[MIT evaluator](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/code/evaluate.py)

## Completed run

The CUDA run collected all 32 generations on an NVIDIA RTX 3060 Laptop GPU.
The run receipts record the case and GGUF hashes, sampler settings, and slot
configuration. Re-scoring the saved generations produced the same summary.
The published results include both budgets for every pair. The long response
texts and model weights stay local.
[Per-question scores and receipts](../data/mit-replication-results.json) ·
[Replication report](Qwen_Weight_Editing_MIT_Replication.pdf)

## Run locally

Install the project requirements and obtain the GSM8K test split and the
[MATH-500 test split](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)
at the revisions in the manifest. Save those upstream JSONL files as
`gsm8k-test.jsonl` and `math500-test.jsonl` under your local sources directory.
Set `reserved_cases` to the earlier on-policy distillation project's archived
Notebook 02 `responses.jsonl`. Set `study_dir` and `LLAMA_SERVER` to your local
model directory and the executable for llama.cpp b12756.

```bash
study_dir='/path/to/qwen-weight-editing-models'
reserved_cases='/path/to/on-policy-distillation/notebooks/assets/02_baseline_evaluation/recorded_run/responses.jsonl'
run_dir="$study_dir/runs/mit-replication"
python mit_replication.py freeze --sources "$study_dir/sources" \
  --reserved "$reserved_cases" --cases "$run_dir/cases.json" \
  --manifest "$run_dir/design.json"
cmp "$run_dir/design.json" data/mit-replication-design.json
export STUDY_PROTOCOL=mit-long STUDY_JOBS=4 GPU_LAYERS=99
for arm in original mit; do
  nice -n 12 ./run_arm.sh "$arm" "$study_dir/$arm-f16.gguf" "$study_dir/original" \
    "$run_dir/cases.json" "$run_dir/$arm.jsonl"
done
python mit_replication.py summarize --runs "$run_dir" --cases "$run_dir/cases.json" \
  --tokenizer "$study_dir/original" --output "$run_dir/summary.json"
```

Re-running the same command continues from complete responses. The streaming
runner saves completed rows and rejects context truncation or a missing final
event. If interrupted during a response, that one response restarts.
Run both conditions with the same offload and slot settings. For CPU use
`STUDY_JOBS=2 GPU_LAYERS=0` with a separate output directory.

## Two-seed follow-up

The [follow-up manifest](../data/mit-confirmation-design.json) freezes four
fresh questions from each benchmark using a new SHA-256 ordering. The exclusion
list also covers all 16 questions in the first long-budget run. Both checkpoints
see the same eight questions at seeds 0 and 42, for 32 generations total.
The model files, prompt template, sampler, and output limit match the first run.
Each seed gets its own resumable files. The scorer checks all four sets of run
receipts and reports each seed separately. The pooled counts describe eight
questions sampled twice.

On the local RTX 3060 Laptop GPU, the edit produced four correct answers at
each seed, compared with zero for the original. The edit hit the token limit
four times at seed 0 and three times at seed 42, compared with eight times at
each seed for the original. All responses contained an exact repeat.
[Scores and receipts](../data/mit-confirmation-results.json) ·
[Report (PDF)](Qwen_Weight_Editing_MIT_Replication.pdf#page=4)

Use the same environment and paths as above.

```bash
run_dir="$study_dir/runs/mit-confirmation"
python mit_replication.py freeze --confirmation --sources "$study_dir/sources" \
  --reserved "$reserved_cases" --cases "$run_dir/cases.json" \
  --manifest "$run_dir/design.json"
cmp "$run_dir/design.json" data/mit-confirmation-design.json
for seed in 0 42; do
  for arm in original mit; do
    nice -n 12 ./run_arm.sh "$arm" "$study_dir/$arm-f16.gguf" "$study_dir/original" \
      "$run_dir/cases.json" "$run_dir/seed-$seed/$arm.jsonl" --seed "$seed"
  done
done
python mit_replication.py summarize --confirmation --runs "$run_dir" \
  --cases "$run_dir/cases.json" --tokenizer "$study_dir/original" \
  --output "$run_dir/summary.json"
```

## Single-layer comparison

The published patch changes two weight matrices. I applied one replacement at
a time to copies of the pinned original checkpoint, then held the eight
follow-up questions, two seeds, sampler, and 32,768-token limit fixed. The first
two arms use their saved responses. The layer 15 and layer 19 arms each add 16
generations.

Layer 15 answered 4/8 correctly at seed 0 and 2/8 at seed 42. Layer 19 scored
4/8 and 5/8. The combined patch scored 4/8 at both seeds. All three edited
variants hit the token limit on 7 of 16 attempts. I paused the run during the
eighth layer 15 response at seed 0 and regenerated that one response after
resuming. The seven completed responses were reused.
[Scores and receipts](../data/mit-layer-ablation-results.json) ·
[Checkpoint audit](../data/mit-layer-ablation-audit.json)

The new repeat metric is the longest uninterrupted exact token span formed by
four or more complete copies of a 6-to-128-token block. It counts the first copy
and returns zero when no block qualifies. This measures sustained verbatim
loops. The earlier yes-or-no flag also detects repeated sentences that may
appear apart, so it can be positive even when the longest block is zero.

Use the preceding follow-up directory as `confirmation` and set `converter`
to the `convert_hf_to_gguf.py` script from llama.cpp b12756. The verifier uses
that checkout’s `gguf-py` on `PYTHONPATH`. Set `patch_dir` to the published patch
directory from the original [patch instructions](protocol.md#diagnostic-and-interventions).

```bash
confirmation="$study_dir/runs/mit-confirmation"
ablation="$study_dir/runs/mit-layer-ablation"
mkdir -p "$ablation"
for layer in 15 19; do
  arm="mit-layer$layer"
  python edit.py apply --source "$study_dir/original" --output "$ablation/$arm" \
    --mit "$patch_dir" --mit-layer "$layer"
  python "$converter" "$ablation/$arm" --outtype f16 --outfile "$ablation/$arm-f16.gguf"
  python verify_gguf.py "$study_dir/original-f16.gguf" "$ablation/$arm-f16.gguf" \
    "blk.$layer.ffn_down.weight"
  if [[ "$layer" == 15 ]]; then other=19; else other=15; fi
  python verify_gguf.py "$study_dir/mit-f16.gguf" "$ablation/$arm-f16.gguf" \
    "blk.$other.ffn_down.weight"
done
(cd "$ablation" && sha256sum mit-layer15-f16.gguf mit-layer19-f16.gguf > gguf-sha256.txt)
for seed in 0 42; do
  for arm in mit-layer15 mit-layer19; do
    nice -n 12 ./run_arm.sh "$arm" "$ablation/$arm-f16.gguf" "$study_dir/original" \
      "$confirmation/cases.json" "$ablation/seed-$seed/$arm.jsonl" --seed "$seed"
  done
done
python mit_replication.py summarize --ablation "$ablation" --runs "$confirmation" \
  --cases "$confirmation/cases.json" --tokenizer "$study_dir/original" \
  --output "$ablation/summary.json"
```

## Fresh questions for layer 19 versus both layers

The [frozen design](../data/mit-layer-check-design.json) selects eight GSM8K
and eight MATH-500 questions with a new SHA-256 order. It excludes normalized
question text from the development set, the earlier evaluations, and the
reserved Notebook 02 test. The comparison reuses the verified F16 GGUFs for
layer 19 alone and the full patch. Each checkpoint sees all 16 questions at
seed 0 with thinking enabled and a 32,768-token budget.

The main comparison counts correct answers, token-limit stops, and responses
with at least one sustained exact loop. The loop definition matches the
single-layer comparison. Correctness and stopping are separate outcomes. A
response can contain a correct boxed answer and still reach the token limit.

With the full patch, 9/16 answers were correct, compared with 7/16 for layer 19
alone. On the two questions where correctness differed, the full patch was
right both times. Token-limit stops fell from 8/16 to 3/16, and responses with
a sustained loop fell from 9/16 to 4/16. The full patch gained one correct
answer on each benchmark. All 32 responses were generated locally on the RTX
3060 Laptop GPU and re-scored from the saved token streams.
[Scores and run receipts](../data/mit-layer-check-results.json)

From the same local environment, use the single-layer experiment directory
as `ablation` and the same `reserved_cases` and `$study_dir` paths as above.

```bash
run_dir="$study_dir/runs/mit-layer-check"
python mit_replication.py freeze --layer-check --sources "$study_dir/sources" \
  --reserved "$reserved_cases" --cases "$run_dir/cases.json" \
  --manifest "$run_dir/design.json"
cmp "$run_dir/design.json" data/mit-layer-check-design.json
for arm in mit-layer19 mit; do
  model="$study_dir/$arm-f16.gguf"
  if [[ "$arm" == mit-layer19 ]]; then model="$ablation/$arm-f16.gguf"; fi
  nice -n 12 ./run_arm.sh "$arm" "$model" "$study_dir/original" \
    "$run_dir/cases.json" "$run_dir/$arm.jsonl" --seed 0
done
python mit_replication.py summarize --layer-check --runs "$run_dir" \
  --cases "$run_dir/cases.json" --tokenizer "$study_dir/original" \
  --output "$run_dir/summary.json"
```

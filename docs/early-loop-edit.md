# Trying earlier layers on Qwen’s loops

Breaking a loop turned out to be easier than keeping Qwen’s correct answers. My
best edit built only from Qwen’s activations broke the loop in 4/4 separate
replays, compared with 1/4 for original Qwen, but lost one of the original’s two
correct answers on clean questions. I ruled it out. Breaking the loop didn’t mean
finishing: no checkpoint, including MIT’s, finished an answer in those replays
within the 1,024 new tokens allowed.

A hybrid that kept my columns and used MIT’s directions also passed 4/4 replays
and got 4/4 clean questions right. At a 32,768-token budget it tied MIT’s patch at
10/16 correct and stopped on its own less often, 10/16 against 13/16.
[Replay results](#replay-results) ·
[Long-budget benchmark](#confirm-the-saved-hybrid-at-a-longer-budget)

The layer 23 edit produced the same tokens as original Qwen when both started
inside a loop. The full MIT patch interrupted those loops, so I tested two
earlier layers that it had identified, 15 and 19. I used the activation
contrasts measured from the four development cases in my earlier replay.
[MIT’s study](https://rikiyat.github.io/blog/weight-space-programming/) ·
[Earlier replay](manual-loop-edit-v2.md)

## Reversible changes during inference

For each layer, I pick the 64 MLP input columns with the largest activation
change from the start of the first copy to the start of the second. Multiplying
those activation changes by the corresponding weights gives one direction in
the layer’s output. A rank-one adapter temporarily subtracts the component
along that direction from those columns. I calculate the adapter directly from
the activations and weights, then load it in llama.cpp for inference. I try
layer 15, layer 19, and both together alongside original Qwen and MIT’s patch.
[llama.cpp adapter options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

I start each replay after four consecutive copies of the archived loop.
Every arm gets up to 1,024 new tokens at seed 0. A continuation passes the
loop screen if the archived block never appears four times in a row and
the longest exact repeated span stays below 512 tokens. I search for blocks
of 6 to 128 tokens. I check natural stopping and correct answers separately.

To advance, a candidate must pass the loop screen on at least two additional
development cases where original Qwen fails, with no reversals. I choose the
candidate with the most such gains and break ties in favor of fewer edited
layers. I then repeat that comparison on four separate archived loops and
check four short math questions that original Qwen previously answered in
non-thinking mode. The candidate must meet the same loop screen on the
separate cases and preserve the clean answers the original gets right in
this run. These are practical checks on a small sample.

## Separate strength from the chosen direction and columns

I compared the saved MIT tensors with the original. In each matrix, a single
direction explains over 99.99% of the squared difference. A projection at
strength 6 reconstructs those changes to within 0.30% relative error. Our
initial adapters used strength 1. At strength 1 the selected directional
component is removed. At strength 6 the component along that direction is
reversed and amplified in the selected columns.

The layer 15 edit shared 10 of 64 selected columns with MIT’s edit. Layer 19
shared 11 of 64. The absolute cosines between our directions and MIT’s were
0.076 and 0.020. I kept the development cases and sampler fixed and compared
our two-layer edit at strengths 1 and 6 with a reconstruction of MIT’s
directions and columns at the same strengths. I also ran the exact published
patch as a reference.

The three strength-1 activation edits and their two-layer strength-6 variant
all failed the development loop screen. Reconstructing MIT’s edit at strength 6
matched the patch’s loop, completion, and answer scores on all four cases.
Their continuations matched token for token on one case.

I then swapped one factor at a time at strength 6. MIT’s columns paired with
the activation-derived directions passed on zero cases. MIT’s directions
paired with the activation-derived columns passed on two. These hybrids test
parts of the published edit. Fixing the strength coefficient still allows the
total size of the weight change to vary across variants.

For a second direction estimate derived from activations, I compared every
token of the first copy with the corresponding token in the fourth copy. I
averaged across the token positions and gave each of the four development
cases equal weight. I then used the same 64-column rule and strength 6.

Each selected weight column $w_j$ is a vector in the layer’s output. If $u$
is the unit direction and $s$ is the strength, the change is
$-s u (u^\top w_j)$. This formula makes the three choices explicit. The
columns determine where to apply it, $u$ determines which component to
change, and $s$ determines the size and sign of the new component.

## Replay results

| Edit | Passed on development loops | Passed on separate loops | Correct on clean questions |
| --- | ---: | ---: | ---: |
| Original Qwen | 0/4 | 1/4 | 2/4 |
| Layer 15 or 19 alone, activation-derived, strength 1 | 0/4 each | | |
| Both layers, activation-derived, strength 1 | 0/4 | | |
| Both layers, activation-derived, strength 6 | 0/4 | 1/4 | 2/4 |
| Both layers, whole-block activations, strength 6 | 3/4 | 4/4 | 1/4 |
| Reconstructed MIT patch, strength 1 | 0/4 | | |
| Reconstructed MIT patch, strength 6 | 3/4 | | |
| Hybrid using MIT’s columns | 0/4 | | |
| Hybrid using MIT’s directions | 2/4 | 4/4 | 4/4 |
| Published MIT patch | 3/4 | 4/4 | 4/4 |

Blank cells indicate an arm was run on development cases only. On the
development loops, the published MIT patch, its strength-6 reconstruction,
and the hybrid using its directions each finished one answer correctly. That
answer briefly returned to the old loop and counted as a failure under the
loop screen. On the separate loops, all continuations reached 1,024 tokens
without a correct answer.

The whole-block edit had the strongest loop result among the versions built
from Qwen’s activations. It lost one of the original’s two correct answers
on the clean non-thinking prompts. For that question, original Qwen added
20 and 10, tripled the sum, and stopped at 90. The edited model repeatedly
reconsidered what to triple and reached the cap without a boxed answer.
I ruled out that edit under the clean-answer check.

The hybrid using MIT’s directions passed the clean-answer check and broke
the loop on three additional separate cases. I tested it as a follow-up to
the factor swap, to check whether the published directions still help if I
change which columns they act on.

[Per-question replay results and run hashes](../data/early-loop-edit-results.json) ·
[Strength and direction checks](../data/early-loop-edit-strength.json)

## Fresh questions with the MIT-direction hybrid

I materialized the hybrid as a separate BF16 checkpoint, then converted it to
F16 GGUF for a direct comparison with original Qwen and the exact MIT patch.
The frozen set contains two GSM8K questions and two MATH-500 questions selected
by a hash of their IDs. Earlier study questions and the reserved distillation
test questions were excluded. All models used thinking mode, seed 0, and an
8,192-token limit. This is a small generalization check.

| Checkpoint | Finished | Correct boxed answer | Exact repeat spanning 512+ tokens |
| --- | ---: | ---: | ---: |
| Original Qwen | 0/4 | 0/4 | 1/4 |
| Published MIT patch | 0/4 | 0/4 | 0/4 |
| MIT-direction hybrid | 1/4 | 1/4 | 0/4 |

The hybrid finished the GSM8K question about counting pens in 5,032
tokens and gave the correct answer, 98. The other three responses reached the
limit. Shorter or separated repetition appeared in all twelve responses.
One extra correct answer at one seed shows a difference in this run. The
sample is too small to infer a general accuracy improvement.

The checkpoint audit found 62,978 changed entries in layer 15 and 63,432 in
layer 19, across 64 columns in each layer. Comparing the converted GGUF with
the original verified the same counts and exactly those two changed tensors.
[Fresh scores and checkpoint audit](../data/early-loop-edit-results.json)

## Reproduce the comparison

The study uses llama.cpp b12756, the pinned F16 GGUFs, and the saved response
archives from earlier runs. The replay inputs
include the original prompt and all tokens leading up to the fourth copy. The
scorer checks that each arm received the same token IDs. It also checks model
and adapter hashes and verifies the adapter reported by the inference server.

```bash
study_dir='/path/to/qwen-weight-editing-models'
run_dir="$study_dir/runs/early-loop-edit"
llama_src="$study_dir/sources/llama.cpp"

python early_loop_edit.py prepare --source "$study_dir/original" \
  --runs "$study_dir/runs" --output "$run_dir"
python early_loop_edit.py strength-controls --source "$study_dir/original" \
  --mit "$study_dir/mit" --output "$run_dir"
python early_loop_edit.py phase-control --source "$study_dir/original" \
  --output "$run_dir"

# Convert an adapter and run it on one of the frozen case groups.
arm=early-phase6
stage=development
python "$llama_src/convert_lora_to_gguf.py" --base "$study_dir/original" \
  --outtype f32 --outfile "$run_dir/$arm.gguf" "$run_dir/$arm"
export STUDY_PROTOCOL=mit-long STUDY_JOBS=4 GPU_LAYERS=99
STUDY_LORA="$run_dir/$arm.gguf" ./run_arm.sh "$arm" \
  "$study_dir/original-f16.gguf" "$study_dir/original" \
  "$run_dir/$stage/cases.json" "$run_dir/$stage/$arm.jsonl" --loop-resume
python early_loop_edit.py score --run "$run_dir/$stage" --arms "$arm"
```

For the original and published MIT controls, use their respective F16 GGUFs
with `STUDY_LORA` unset. The phase probe uses Transformers 5.3.0 and PyTorch
2.14 with BF16 on CUDA. Generation used one RTX 3060 Laptop GPU and
`math-verify` to grade boxed answers. The saved scores refer to exact repeats
and one sampled continuation per case.

To rebuild the hybrid checkpoint, use the verified original and the
`mit-direction-only` adapter produced by `strength-controls`.

```bash
python edit.py apply --source "$study_dir/original" \
  --output "$run_dir/mit-direction-merged" \
  --adapter "$run_dir/mit-direction-only/adapter_model.safetensors"
python "$llama_src/convert_hf_to_gguf.py" "$run_dir/mit-direction-merged" \
  --outtype f16 --outfile "$run_dir/mit-direction-merged-f16.gguf"
python verify_gguf.py "$study_dir/original-f16.gguf" \
  "$run_dir/mit-direction-merged-f16.gguf" blk.15.ffn_down.weight blk.19.ffn_down.weight

# Use the reserved Notebook 02 responses JSONL from the distillation project.
python mit_replication.py freeze --early-edit-check --sources "$study_dir/sources" \
  --reserved "$reserved_cases" --cases "$run_dir/fresh/cases.json" \
  --manifest "$run_dir/fresh/design.json"
for arm in original mit mit-direction-merged; do
  model="$study_dir/$arm-f16.gguf"
  if [[ "$arm" == mit-direction-merged ]]; then model="$run_dir/$arm-f16.gguf"; fi
  STUDY_LORA= ./run_arm.sh "$arm" "$model" "$study_dir/original" \
    "$run_dir/fresh/cases.json" "$run_dir/fresh/$arm.jsonl" --early-edit-check
done
python early_loop_edit.py score-fresh --run "$run_dir/fresh" \
  --source "$study_dir/original" --merged "$run_dir/mit-direction-merged-f16.gguf"
```

## Confirm the saved hybrid at a longer budget

The [frozen design](../data/hybrid-confirmation-design.json) selects four fresh
GSM8K questions and four fresh MATH-500 questions, excluding all earlier samples
and the reserved distillation test. Compare original Qwen, the published patch,
and the saved MIT-direction hybrid at seeds 0 and 42. Each attempt receives a
32,768-token budget. The scorer also grades the first 8,192 tokens of each
recorded attempt and counts uninterrupted exact repeats of at least 512 tokens
separately from natural stops and correct answers. A correct answer inside
the shorter prefix can count even if the response continues past that budget.

The completed run has eight responses per checkpoint and seed. The hybrid
and MIT patch both got 10/16 correct at the full budget. The MIT patch finished
naturally on 13/16, compared with 10/16 for the hybrid. The scorer reproduced
the saved summary byte for byte from all 48 local responses.
[Per-question scores and receipts](../data/hybrid-confirmation-results.json) ·
[Study results](study.md#the-hybrid-matched-mit-on-correct-answers)

Use the same base checkpoint, pinned test files, and runtime described above.
Set `reserved_cases` to the earlier distillation project's archived Notebook 02
responses JSONL. To reproduce the recorded GGUF checksums, keep the Hugging
Face model card outside the checkpoint directory during conversion. llama.cpp
uses the card to populate GGUF metadata. The scorer checks all three GGUF
hashes against the receipts and requires all 48 generations.

```bash
confirm_dir="$study_dir/runs/hybrid-confirmation"
python mit_replication.py freeze --hybrid-confirmation --sources "$study_dir/sources" \
  --reserved "$reserved_cases" --cases "$confirm_dir/cases.json" \
  --manifest "$confirm_dir/design.json"
cmp "$confirm_dir/design.json" data/hybrid-confirmation-design.json

export STUDY_PROTOCOL=mit-long STUDY_JOBS=4 GPU_LAYERS=99
for arm in original mit mit-direction-merged; do
  model="$study_dir/$arm-f16.gguf"
  if [[ "$arm" == mit-direction-merged ]]; then model="$run_dir/$arm-f16.gguf"; fi
  for seed in 0 42; do
    STUDY_LORA= ./run_arm.sh "$arm" "$model" "$study_dir/original" \
      "$confirm_dir/cases.json" "$confirm_dir/seed-$seed/$arm.jsonl" --seed "$seed"
  done
done

python mit_replication.py summarize --hybrid-confirmation --runs "$confirm_dir" \
  --cases "$confirm_dir/cases.json" --tokenizer "$study_dir/original" \
  --output "$confirm_dir/summary.json"
```

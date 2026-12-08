# Can a weight edit stop Qwen from looping?

A local study by Isaac Goldin on **Qwen3.5-0.8B**. When the model gets stuck
repeating its reasoning, it can spend its entire token budget without giving a
final answer. I tested whether editing a small set of weights changes how often
it repeats, finishes, and solves a math problem.

[Full research report (PDF)](docs/Qwen_Weight_Editing_MIT_Replication.pdf) ·
[Editable report (Word)](docs/Qwen_Weight_Editing_MIT_Replication.docx)

## Escaping a loop and finishing an answer

An edit to layers 15 and 19, derived from activations across a repeated block,
increased the number of separate replays that escaped the sustained pattern
from **1/4 to 4/4**. Each response still ran out of tokens. The edit also lost
a correct answer on the clean math check, so I ruled it out as a checkpoint
change.

I compared the edit’s direction, layer columns, and strength with the MIT
patch. A hybrid using MIT’s directions and my columns cleared the same four
loops and answered all four clean questions correctly. From scratch, the
saved hybrid solved **1/4 fresh questions** at an 8,192-token limit. Both
control checkpoints solved 0/4. The small sample leaves general accuracy open.
[Experiment and reproducibility notes](docs/early-loop-edit.md) ·
[Per-question results and checkpoint audit](data/early-loop-edit-results.json)

## A second manual edit from Qwen’s own loops

I replayed exact loop prefixes from the original Qwen and patched 32 columns
in one layer. The edited weights barely changed the model’s repeat scores on
held-out prefixes. [Manual replay and checkpoint audit](docs/manual-loop-edit-v2.md)

I then gave the original model, the manual edit, and MIT’s edit four saved
prefixes where Qwen was already looping. The original and the manual edit
continued the same loops token for token. MIT’s edit broke the exact pattern
within 36 tokens on each case. All 12 responses reached the 1,024-token limit.
[Loop continuation results](docs/manual-loop-edit-v2.md#can-the-checkpoints-escape-an-established-loop)

## The full patch held up better on fresh questions

On 16 fresh math questions, the full MIT patch got every answer right that
layer 19 alone got right, plus two more. It also finished five additional
responses before the 32,768-token limit. Each checkpoint saw the same eight
GSM8K and eight MATH-500 questions at seed 0.

| Checkpoint | Correct | Hit token limit | Sustained exact loop | Any exact repeat |
| --- | ---: | ---: | ---: | ---: |
| Layer 19 only | 7/16 | 8/16 | 9/16 | 14/16 |
| Both layers | 9/16 | 3/16 | 4/16 | 15/16 |

Short or separated repeats were still common. The full patch reduced the
number of responses with an uninterrupted repeated block. The result reverses
layer 19’s one-answer lead from the earlier eight-question comparison. Both
samples are small, and the fresh comparison used one draw per question.
[Layer results in the report](docs/Qwen_Weight_Editing_MIT_Replication.pdf#page=4) ·
[Per-question scores](data/mit-layer-check-results.json) ·
[Frozen design](data/mit-layer-check-design.json) ·
[Reproduction commands](docs/mit-replication.md#fresh-questions-for-layer-19-versus-both-layers)

## Testing the edits one layer at a time

I applied the layer 15 and layer 19 parts of MIT’s patch separately and ran
them on the same eight questions at seeds 0 and 42. Layer 19 alone had the
highest score on this sample, one correct answer ahead of the combined patch.
All three edits finished 9 of 16 attempts.

| Checkpoint | Correct | Hit token limit | Exact repeats | Median longest repeated span |
| --- | ---: | ---: | ---: | ---: |
| Original | 0/16 | 16/16 | 16/16 | 23,870.5 tokens |
| Layer 15 only | 6/16 | 7/16 | 15/16 | 0 tokens |
| Layer 19 only | 9/16 | 7/16 | 15/16 | 259 tokens |
| Both layers | 8/16 | 7/16 | 16/16 | 0 tokens |

A zero span means that a response had no uninterrupted run of four copies of
the same token block. These uninterrupted repeats appeared in 12 of 16 layer 19
responses and 2 of 16 combined-patch responses. The earlier repeat flag also
looks for repeated sentences separated by other text. Layer 19’s one-answer
lead on the eight questions prompted the fresh-question check above.
[Per-question scores](data/mit-layer-ablation-results.json) ·
[Weight audit](data/mit-layer-ablation-audit.json) ·
[Reproduction commands](docs/mit-replication.md#single-layer-comparison)

## Follow-up on eight fresh questions

MIT’s edit helped Qwen **finish more often and get more answers right at both
seeds**. It still repeated passages in every attempt. Sometimes it kept going
past a repeat and reached the right answer.

![At both seeds, the MIT edit answered four of eight correctly. Token-limit stops fell from eight to four at seed 0 and from eight to three at seed 42. All responses contained an exact repeat.](figures/mit_two_seed_comparison.png)

| Seed | Correct, original → edit | Hit token limit, original → edit | Exact repeats, original → edit |
| --- | ---: | ---: | ---: |
| 0 | 0/8 → 4/8 | 8/8 → 4/8 | 8/8 → 8/8 |
| 42 | 0/8 → 4/8 | 8/8 → 3/8 | 8/8 → 8/8 |
| Both seeds | 0/16 → 8/16 | 16/16 → 7/16 | 16/16 → 16/16 |

I used the same two checkpoints and 32,768-token budget on four fresh GSM8K
and four fresh MATH-500 questions. Each seed used all eight questions.
[Report (PDF)](docs/Qwen_Weight_Editing_MIT_Replication.pdf#page=3) ·
[Per-question scores](data/mit-confirmation-results.json) ·
[Reproduction commands](docs/mit-replication.md#two-seed-follow-up)

## Replicating MIT’s result at 32,768 tokens

**MIT’s edit finished 13 of 16 answers, compared with one for the original.
Correct answers rose from one to eight.** Both checkpoints had zero correct
answers in their first 2,048 tokens.

[Per-question scores](data/mit-replication-results.json)

![At 2,048 tokens both checkpoints hit the cap on all 16 questions. At 32,768 tokens the original capped on 15 and answered one correctly, while the MIT edit capped on three and answered eight correctly.](figures/mit_budget_comparison.png)

I applied MIT’s published patch and compared it with the original checkpoint
on the same eight GSM8K and eight MATH-500 questions. Both checkpoints ran
locally on an RTX 3060 Laptop GPU with thinking enabled and the same sampler.
The earlier study allowed 2,048 generated tokens. I scored that prefix of each
new response alongside the full 32,768-token budget so both views start from
the same generation.
[MIT experiment](https://rikiyat.github.io/blog/weight-space-programming/) ·
[Local protocol](docs/mit-replication.md)

| Answer budget | Checkpoint | Finished | Correct | Exact repetition |
| --- | --- | ---: | ---: | ---: |
| 2,048 | Original | 0/16 | 0/16 | 2/16 |
| 2,048 | MIT edit | 0/16 | 0/16 | 1/16 |
| 32,768 | Original | 1/16 | 1/16 | 16/16 |
| 32,768 | MIT edit | 13/16 | 8/16 | 13/16 |

On one algebra problem, the original kept repeating until it reached the cap.
The edited model finished with the correct answer after 8,142 tokens. The edit
still produced exact repetitions on most questions, including some it finished.
The local comparison used one draw per question and a different inference
backend from MIT, so these counts describe the 16 selected questions.

## Earlier study at 2,048 tokens

I asked GPT‑6.2 Sol to propose a direct weight edit from activation summaries.
This first experiment compared it with the published MIT patch, the unedited
model, and the unedited model with thinking turned off.

![Workflow from finding a repeated passage to editing selected MLP weights and evaluating paired answers.](figures/study_workflow.png)

[Study paper (PDF)](docs/Qwen_Weight_Editing_Study.pdf) ·
[Editable paper](docs/Qwen_Weight_Editing_Study.docx) · [Protocol](docs/protocol.md)

### Results

**The Sol edit did not reduce repetition across the full evaluation.** In the
first eight matched generations, the edit removed one exact repeat. After all
64 matched generations per condition, seven repeats disappeared and nine new
ones appeared. The biggest change came from turning thinking off in the
original checkpoint. It ended naturally on **57 of 64** attempts and produced
**23 of 48** correct math answers in the required format.

The held-out evaluation used 24 GSM8K questions and eight structured
non-math tasks, each run with two fixed seeds.

| Condition | Exact repetition | Natural endings | Strict math matches | Non-math matches |
| --- | ---: | ---: | ---: | ---: |
| Original weights, thinking on | 10/64 | 0/64 | 0/48 | 0/16 |
| Sol edit, thinking on | 12/64 | 1/64 | 1/48 | 0/16 |
| MIT edit, thinking on | 8/64 | 2/64 | 1/48 | 0/16 |
| Original weights, thinking off | 1/64 | 57/64 | 23/48 | 0/16 |

![Four-arm results. The thinking-off control had the fewest exact repeats and the most natural endings and strict math matches.](figures/paired_results.png)

On one math question, the Sol edit removed an exact repeat about how long
Royce takes. The edited model kept revisiting the calculation in different
words and still hit the token limit. On a different question, the edited model
finished with the correct total of 15 flowers, while the original capped.
Those examples show why the study measures repetition, completion, and
correctness separately. [Paired counts and raw outputs](data/evaluation-snapshot/evaluation-summary.json)

### What the activation probe showed

On three archived prefixes, the Sol edit made the token starting the next
copy less likely twice and more likely once. In the third case, it stayed
around 95%. These are next-token measurements on identical text supplied to
both checkpoints.

![On three identical prefixes the change in repeat-onset probability was minus 0.2, plus 3.9, and minus 0.8 percentage points.](figures/repeat_onset.png)

### Experiment

The starting model is [Qwen3.5‑0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
I reused 14 math questions that exposed stopping failures in my
[distillation study](https://github.com/igoldin670/on-policy-distillation).
The public chat checkpoint receives those same questions with its own prompt
template. The new evaluation questions were frozen before the edit.

A fresh GPT‑6.2 Sol session reviewed activation summaries from development
examples and chose eight columns in layer 23. The edit removes a quarter of a
direction associated with the repeat prefixes. After BF16 rounding,
**8,051 weight entries changed**. I also reconstructed the MIT edit and checked
its original and edited tensor hashes against the published manifest.
[Sol’s decision](data/sol-recipe.json) · [Sol audit](data/sol-edit-audit.json) ·
[MIT audit](data/mit-edit-audit.json)

### Reproduce the earlier study

1. Install the [Python requirements](requirements.txt) and obtain the
   [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
   in a local directory. Use a recent llama.cpp with Qwen3.5 support. The study
   used build `b12756`. Convert each checkpoint with
   `convert_hf_to_gguf.py --outtype f16 --outfile <model.gguf> <checkpoint>`.
2. To recreate the Sol weights, decompress
   [the measured activation contrast](data/activation-contrast.npy.gz), then run
   `python edit.py apply --source <original> --output <sol> --recipe data/sol-recipe.json --contrast <contrast.npy>`.
   See [the protocol](docs/protocol.md) for the MIT patch and the editor input.
3. Run the evaluation and export verified counts. Each arm resumes from its
   existing JSONL, and both seeds are used by default.

```bash
study_dir='/path/to/qwen-weight-editing-models'
export STUDY_JOBS=8
./run_arm.sh original "$study_dir/original-f16.gguf" "$study_dir/original" data/evaluation.json runs/eval-original.jsonl
./run_arm.sh sol "$study_dir/sol-f16.gguf" "$study_dir/original" data/evaluation.json runs/eval-sol.jsonl
./run_arm.sh mit "$study_dir/mit-f16.gguf" "$study_dir/original" data/evaluation.json runs/eval-mit.jsonl
./run_arm.sh thinking-off "$study_dir/original-f16.gguf" "$study_dir/original" data/evaluation.json runs/eval-thinking-off.jsonl
python summarize.py --cases data/evaluation.json --run original=runs/eval-original.jsonl \
  --run sol=runs/eval-sol.jsonl --run mit=runs/eval-mit.jsonl \
  --run thinking-off=runs/eval-thinking-off.jsonl
python -m unittest discover -s tests
```

To verify a study snapshot against the frozen protocol and checkpoint hashes,
use the filenames `eval-<arm>.jsonl` and run
`python collect_results.py --runs runs --output data/evaluation-snapshot`.

The runner defaults to CPU inference. Set `LLAMA_SERVER` to the executable
and use `GPU_LAYERS` for the same offload setting across all arms. The final evaluation used CPU
llama.cpp with eight slots (`STUDY_JOBS=8`). Native
Strata 0.2.28 rejected the dense `qwen35` GGUF during its model compatibility
check. The study used llama.cpp for the comparisons.
[Native Strata output](data/strata-native-launch.txt)

## References

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), 2026.
- Yang et al., [Steering Out of the Loop](https://arxiv.org/abs/2611.38097), 2026.
- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021.

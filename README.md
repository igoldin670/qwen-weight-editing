<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cover-dark.svg">
  <img src="figures/cover-light.svg" alt="One algebra problem. Original Qwen ran for 32,768 tokens and the MIT patch solved it in 8,142. Each groove gives every token the same length. Thick orange marks repeated 16-token sequences." width="100%">
</picture>

# Qwen Weight Editing

**Can a small edit to a model’s weights help it stop repeating itself and finish a math problem?** I tested Qwen3.5-0.8B on my laptop. A weight edit changes some of the numbers the model uses to predict the next piece of text, without training it again.

On eight questions sampled twice, original Qwen got 1 of 16 attempts right. With MIT’s published patch it got 10 right. A hybrid of MIT’s edit directions and columns I picked also got 10 right, though it hit the token limit more often.

[Read the study](docs/study.md) · [Try it with saved outputs](#try-it-with-saved-outputs) · [Run inference locally](docs/study.md#rerun-inference) · [Original MIT study](https://rikiyat.github.io/blog/weight-space-programming/)

## One problem, two endings

I picked this example from an earlier MATH-500 run because it shows how Qwen could get the math right and still miss the question. Both versions had the same prompt, seed and token limit. The task was to write $\frac{4+6a}{5} - \frac{1+3a}{4}$ as one fraction.

Original Qwen finished writing $\frac{11+9a}{20}$ at **token 699**. Tokens are the pieces of text the model generates. Then it wrote “Wait, let me double check the arithmetic.” By the time it ran out of room, it had written `Wait, $4+6a$ is $4+6a$.` 1,377 times, almost all of them in one unbroken run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/one-problem-dark.svg">
  <img src="figures/one-problem-light.svg" alt="Original Qwen wrote (11+9a)/20 by token 699, wrote the same line 1,377 times in total and hit 32,768 tokens without a box. With the MIT patch it boxed the correct fraction and stopped at 8,142 tokens." width="100%">
</picture>

The grader checks the last boxed answer. Original Qwen never boxed its result. With the patch, it boxed the right fraction and stopped on its own at 8,142 tokens.

On the cover and the strips above, orange marks tokens in a sequence of 16 tokens that appeared earlier in the same reply. [Excerpts and token counts](data/repeat-map.json) · [Per-question scores](data/mit-replication-results.json)

## Final benchmark

I compared original Qwen, MIT’s patch and a hybrid. For the hybrid, I recovered an approximate edit direction for each layer from MIT’s published weights. I then picked which columns to change using Qwen’s activations, the values it computes as it writes. Each model got the same four GSM8K and four MATH-500 questions at seeds 0 and 42.

A natural stop means Qwen emitted an end token before the 32,768-token cap. A sustained exact loop means at least four consecutive copies of a 6- to 128-token block that together span 512 tokens or more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/benchmark-48-dark.svg">
  <img src="figures/benchmark-48-light.svg" alt="48 runs grouped by question and seed. Original Qwen, the MIT patch and the hybrid got 1, 10 and 10 answers right, stopped naturally 1, 13 and 10 times and had 9, 1 and 4 sustained loops." width="100%">
</picture>

| Checkpoint | Correct answers | Natural stops | Sustained exact loops |
| --- | ---: | ---: | ---: |
| Original Qwen | 1/16 | 1/16 | 9/16 |
| MIT patch | 10/16 | 13/16 | 1/16 |
| Hybrid | 10/16 | 10/16 | 4/16 |

The hybrid got 5/8 right at each seed. On MATH-500 problem 975 at seed 0, its final box was correct even though it reached the cap. MIT’s patch stopped more often in this sample. With just **eight distinct questions**, I can’t tell how often either edit would help across the full benchmarks.

[Per-question scores and run receipts](data/hybrid-confirmation-results.json) · [Frozen design](data/hybrid-confirmation-design.json) · [Run commands](docs/early-loop-edit.md#confirm-the-saved-hybrid-at-a-longer-budget)

## What changed in the weights?

Layers 15 and 19 each contain a weight matrix, a table with 1,024 rows and 3,584 columns. Each column controls how one activation contributes to the layer’s output. MIT found a pattern in that output associated with repetition. That pattern is the edit direction.

The patch subtracts a multiple of that pattern from each selected column. The amount depends on the column. **Only 10 of 64 columns overlapped in layer 15 and 11 in layer 19.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/the-edit-dark.svg">
  <img src="figures/the-edit-light.svg" alt="Two of Qwen’s 24 layers changed. The MIT patch and hybrid each edited 64 of 3,584 columns per layer. They shared 10 columns in layer 15 and 11 in layer 19." width="100%">
</picture>

The [MIT patch](data/mit-edit-audit.json) changed 130,188 stored values and the [hybrid](data/early-loop-edit-results.json) changed 126,410. In each of the four matrix comparisons, one direction accounts for over 99.99% of the squared change. [Column numbers and measurements](data/edit-columns.json) · [How I separated direction and strength](docs/early-loop-edit.md#separate-strength-from-the-chosen-direction-and-columns)

<a id="earlier-published-patch-replication"></a>

## How much had Qwen already written?

In the earlier replication, I ran original and patched Qwen once each on the same 16 questions, eight from GSM8K and eight from MATH-500. The saved token sequences show where each reply started repeating.

A token counts as repeated if it belongs to any 16-token sequence that appeared earlier in the same reply. This includes passages separated by other text, so it measures more than the sustained loops in the final benchmark.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/already-written-dark.svg">
  <img src="figures/already-written-light.svg" alt="On 16 matched questions, 416,409 of 497,491 original tokens (84%) and 126,510 of 310,105 patched tokens (41%) belonged to repeated 16-token sequences. Correct answers rose from 1 to 8." width="100%">
</picture>

On the 15 original replies that hit the cap, the repeated share ranged from 63% to 92%. With MIT’s patch the median reply was about 22% repeated. Longer replies contribute more to the **41% overall**.

Correct answers rose from 1/16 to 8/16 and natural stops from 1/16 to 13/16. Neither model had a correct boxed answer in the first 2,048 tokens of these same replies. [Frozen questions](data/mit-replication-design.json) · [Aggregate chart](figures/mit_budget_comparison.png) · [Per-question scores](data/mit-replication-results.json) · [Repeat map](data/repeat-map.json)

## What I learned from my own edit

I tried estimating the direction from Qwen’s own activations during a loop. To test it, I restarted four saved responses just after Qwen had written the same block four times. Each model got another 1,024 tokens. To break the loop, it had to avoid four more consecutive copies of the old block and any sustained exact loop.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/loops-vs-answers-dark.svg">
  <img src="figures/loops-vs-answers-light.svg" alt="Original Qwen, my edit, the hybrid and MIT broke 1, 4, 4 and 4 loops. None finished a replay. They got 2, 1, 4 and 4 of the separate math questions right." width="100%">
</picture>

My edit broke all four loops, yet every replay ran out of tokens. On four separate math questions with thinking turned off, my edit lost one of the two answers original Qwen got right. In this test the hybrid ran as an adapter, a small file loaded on top of Qwen. I merged it into the weights for the final benchmark.

On that question, Qwen had added 20 and 10, tripled the sum and stopped at 90. With my edit it kept reconsidering what to triple. I dropped that edit and now score **repetition, stopping and correctness separately**. [Replay and clean-question results](docs/early-loop-edit.md#replay-results)

In a [four-question pilot](docs/early-loop-edit.md#fresh-questions-with-the-mit-direction-hybrid) at an 8,192-token cap, the hybrid solved one question. Original Qwen and MIT’s patch solved none. That was enough to try the hybrid in the longer two-seed comparison above.

## Try it with saved outputs

From the repository root, use Python 3 and a Bash-compatible shell to re-score the committed 2,048-token evaluation. This short evaluation is separate from the 48 long runs above. The command reads real generations and checks their recorded settings. It needs no model download, GPU, or Python packages.

```bash
snapshot=$(mktemp -d)
python3 collect_results.py --runs data/evaluation-snapshot --output "$snapshot"
cmp "$snapshot/evaluation-summary.json" data/evaluation-snapshot/evaluation-summary.json
```

Expect **64 matched question and seed pairs** across four conditions. A silent `cmp` means the exported summary agrees byte for byte with the saved one. [Saved responses and summary](data/evaluation-snapshot/)

## Run the model

Use the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), the [Python requirements](requirements.txt), and llama.cpp build `b12756`. The instructions cover applying the patch, converting weights to F16 GGUF, generating matched responses, and scoring them. [Patch and setup](docs/study.md#rerun-inference) · [Long-budget commands](docs/mit-replication.md#run-locally)

Redraw all six figures from the saved scores and measurements with `uv run -q --with fonttools --no-project python tools/render_figures.py`. The renderer checks the counts before writing the light and dark SVGs.

<details>
<summary>Rebuild the two measurements from local files</summary>

With the [project requirements](requirements.txt) installed, set `study_dir` as in the [setup](docs/study.md#rerun-inference). Point `replication_runs` at the folder with `original.jsonl` and `mit.jsonl` from the [16-question replication](docs/mit-replication.md#run-locally). You also need the [merged hybrid checkpoint](docs/early-loop-edit.md#reproduce-the-comparison). The full long responses and weights stay local.

```bash
replication_runs="$study_dir/runs/mit-replication"
python3 tools/measure_repeats.py "$replication_runs" "$study_dir/original"
python3 tools/measure_columns.py "$study_dir"
```

[measure_repeats.py](tools/measure_repeats.py) slides a 16-token window one token at a time and marks every token in a window seen before. Overlapping matches count once per token. The [map](data/repeat-map.json) stores alternating lengths of unmarked and marked runs, starting with unmarked. Token 1 is the first generated token. Token 699 completes the first occurrence of the fraction.

[measure_columns.py](tools/measure_columns.py) checks the tensor hashes against the audits, then lists every column with a changed value in each `mlp.down_proj` matrix. Layers and columns start at zero. The [column file](data/edit-columns.json) also gives the fraction of the squared difference explained by the largest singular value.

</details>

<a id="study-files"></a>

## Study files and credit

- [Study and findings](docs/study.md) covers MIT’s experiment, the local comparisons, and what I learned from the failed edits.
- [Long-budget protocol](docs/mit-replication.md) and [loop-edit protocol](docs/early-loop-edit.md) contain the commands, settings, and evidence for each run.
- Replication report with the final hybrid benchmark. [PDF](docs/Qwen_Weight_Editing_MIT_Replication.pdf) · [Word](docs/Qwen_Weight_Editing_MIT_Replication.docx)
- Original short-run report. [PDF](docs/Qwen_Weight_Editing_Study.pdf) · [Word](docs/Qwen_Weight_Editing_Study.docx)

Based on Experiment 8 of Takehi, Teoh, Zhang, and Khattab’s 2026 MIT CSAIL study. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)

# Manual weight edit from Qwen’s own loops

The first manual patch used a contrast drawn from the earlier distillation
student’s traces. This attempt uses full-budget traces from the original
Qwen3.5-0.8B checkpoint, the model whose weights I edit.

## Replay the moment a loop starts

For each saved trace, I find the first exact token block repeated for at least
512 tokens. I pass Qwen the original prompt and generated tokens up to that
point. The model scores up to eight tokens at the first and second occurrence
of the block. Since the target tokens are identical at both positions, the
comparison measures how their context affects prediction. The first copy is a
matched control for the second. I also score part of the final answer from one
original-model response that finished naturally.

I select eight distinct looping questions with an eligible onset in the first
6,800 response tokens. Four questions are used to choose the edit, and four
different questions are held out for replay. The naturally completed response
is held out with them. Questions come from prior local runs. A fresh
generation evaluation must exclude all of them.

## Choose and check the edit

I capture the input to each layer’s MLP output matrix at the first token of
each copy. I rank layers by the consistency and size of the activation
difference across the four development cases. For each of the top two layers,
I try the existing rank-one projection on 32 columns at strength 0.25. Each
candidate changes one matrix, and the weights are restored between probes.
I prefer candidates that meet the gate below, then choose the one with the
larger average drop in repeat log probability. The held-out examples are
scored after the recipe is chosen. MIT’s published patch is a separate
reference on the same prefixes.

The edit moves on to a fresh generation test only if it meets all four rules
on both the development and held-out replays. Changes are measured in mean
natural-log probability per target token.

| Measure | Gate |
| --- | --- |
| Mean repeat delta | At most −0.10 |
| Loop cases with lower repeat scores | At least 3 of 4 |
| Mean first-copy or clean delta | At least −0.05 |
| Worst first-copy or clean delta | At least −0.20 |

Replay measures how the edit changes the likelihood of a recorded
continuation under a fixed prefix. In a generation test, Qwen chooses its own
tokens, so correctness and completion have to be measured there.

```bash
study_dir='/path/to/qwen-weight-editing-models'
python replay_weight_edit.py --source "$study_dir/original" \
  --mit "$study_dir/mit" --runs "$study_dir/runs" \
  --output "$study_dir/runs/manual-loop-edit-v2" --device cuda
```

The script uses the saved original response JSONL files and case manifests
from the 32,768-token replication and the two-seed follow-up. Its replay
manifest includes token IDs and stays with the local run files. The scored
run used BF16 on an RTX 3060 Laptop GPU with PyTorch 2.14.0+cu130 and
Transformers 5.3.0.

## What happened

The two candidates targeted layers 23 and 22. The development replays favored
layer 23, but its repeat score fell by only 0.0032 nats per token on average.
I saved that candidate as a separate BF16 checkpoint and verified that exactly
30,569 values in 32 columns of layer 23 changed. The saved tensor hash matches
the tensor tested during replay.

| Patch | Mean repeat delta on held-out prefixes | Mean first-copy or clean delta |
| --- | ---: | ---: |
| Manual layer 23 | −0.00000011 | −0.00039 |
| Published MIT patch | −0.06603 | −0.07035 |

The manual edit left repeat scores effectively unchanged and missed the replay
gate. The published patch lowered repeat scores on all four loops, but also
lowered the comparison-token scores. It missed the gate too, even though it
helped on free generation in the earlier experiments. This replay measures
selective suppression of a recorded continuation and has limited value as a
screen for all edits that might help generation. The manual candidate has a
replay result only.

[Replay scores](../data/manual-loop-edit-v2-results.json) ·
[Selected recipe](../data/manual-loop-edit-v2-recipe.json) ·
[Saved checkpoint audit](../data/manual-loop-edit-v2-audit.json)

The [recorded activation contrast](../data/manual-loop-edit-v2-contrast.npy.gz)
and recipe can rebuild the candidate from the pinned original weights.

```bash
run_dir="$study_dir/runs/manual-loop-edit-v2"
mkdir -p "$run_dir"
gzip -dc data/manual-loop-edit-v2-contrast.npy.gz > "$run_dir/recorded-contrast.npy"
python edit.py apply --source "$study_dir/original" \
  --output "$run_dir/manual-v2-rebuilt" --recipe data/manual-loop-edit-v2-recipe.json \
  --contrast "$run_dir/recorded-contrast.npy"
```

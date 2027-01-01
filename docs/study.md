# Can a weight edit help Qwen finish a math problem?

*Isaac Goldin · Local reproduction of Experiment 8 in Sparks of Weight-Space Programming*

I started this study after seeing a small Qwen model repeat its reasoning until it ran out of tokens. I wanted to know whether a direct edit to its weights could interrupt that pattern and help it reach the right answer. I tested the published MIT patch on a laptop, then used saved loops to try edits of my own.

The published patch helped Qwen finish and solve more problems in my 32,768-token runs. In the final benchmark, a hybrid of MIT’s directions and my columns matched the patch at 10/16 correct, up from 1/16 for original Qwen, but stopped on its own less often (10/16 against 13/16). One of the hybrid’s ten correct answers came from a response that hit the token limit. My strongest edit built from Qwen’s own activations interrupted loops on separate cases, yet it left each response unfinished and cost a correct answer on a clean question. Those outcomes convinced me to measure repetition, stopping, and correctness separately. [Final benchmark](../data/hybrid-confirmation-results.json) · [Long-budget scores](../data/mit-replication-results.json) · [Loop-edit scores](../data/early-loop-edit-results.json)

## What MIT found

Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab gave GPT-6 Astra a Python session with Qwen3.5-0.8B’s weights. Astra could inspect and change the weights and run batches of practice problems from GSM8K and MATH. The experiment used no gradients or training loop. The authors evaluated the resulting models on separate benchmark questions with thinking enabled and a 32,768-token output limit. [Original study, Experiment 8](https://rikiyat.github.io/blog/weight-space-programming/)

Astra identified a direction in the outputs of the feed-forward blocks in layers 15 and 19 that it associated with repeated reasoning. A direction describes a pattern of changes across many activations. Astra changed how strongly 64 columns in each layer’s output matrix contributed to that pattern. The authors report that the 50-forward-pass version targeted about 0.016% of the weights. [Original study](https://rikiyat.github.io/blog/weight-space-programming/) · [Published patch](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/edit)

| MIT evaluation | Original Qwen | Edit with 50 forward passes |
| --- | ---: | ---: |
| MATH-500 accuracy | 7.9% | 48.1% |
| GSM8K accuracy | 13.8% | 67.1% |
| IFEval instruction following | 21.0% | 62.3% |
| MATH-500 responses that hit the token limit | 93.0% | 33.1% |

These are the authors’ benchmark results, aggregated over four samples per MATH-500 question and two per GSM8K and IFEval question. The authors also tried direct edits on Gemma 3 270M, a model that seldom looped in their setup, and reported no established math improvement. Its failures often involved arithmetic errors or invalid algebraic steps. [Original results and Gemma experiment](https://rikiyat.github.io/blog/weight-space-programming/)

## What I ran locally

I reconstructed the released 50-pass patch on the same pinned Qwen checkpoint. The original and edited tensor hashes matched the publisher’s manifest. The hash-verified checkpoint had 130,188 stored values that differed from the original. I used the published patch as a control and ran my own edit experiments separately. [Tensor audit](../data/mit-edit-audit.json) · [Model-file checksums](../data/gguf-sha256.txt)

For the long runs, I used F16 GGUFs with llama.cpp `b12756` on an RTX 3060 Laptop GPU. MIT used BF16 with vLLM. I matched the long-run token budget and main sampling settings, including temperature 0.6, top-p 0.95, top-k 20, and a presence penalty of 1.5. Within each local comparison, the models got the same questions, prompts, and seeds. I froze small question sets from GSM8K and MATH-500 and excluded previously used questions and the reserved distillation test set. [Long-budget protocol](mit-replication.md#frozen-comparison)

I scored three outcomes. A natural stop means the model emitted an end token before the cap. A correct answer means the final boxed value matched the reference under the run’s checker. In the long runs, I used `math-verify` to accept mathematically equivalent answers. I also counted repeated lines or token blocks, and tracked the longest uninterrupted repeat in the later runs. A response can reach the cap with a correct box or stop naturally with a wrong one. [Short-run scoring rules](protocol.md#generation-and-scoring) · [Long-run scoring rules](mit-replication.md#frozen-comparison)

### My first edit fell short at 2,048 tokens

GPT-6.2 Sol used activation summaries from development examples to propose an edit to eight columns in layer 23. The evaluation covered 24 GSM8K questions and eight structured label tasks at two fixed seeds. Compared with the original thinking-on model, the Sol edit removed the repeat flag in seven matched attempts and introduced it in nine. It finished one response, which contained a correct math answer. That missed the requirement of at least three fewer flagged repeats without losing completions or correct math answers. [Editor recipe](../data/sol-recipe.json) · [Saved responses and scores](../data/evaluation-snapshot/)

Turning thinking off was the strongest control at that budget. The original weights with thinking off ended naturally on 57/64 attempts and had 23/48 strict math matches. With thinking on, the original ended naturally on 0/64 and had 0/48 strict math matches. All four conditions scored 0/16 on the label tasks. This comparison showed how much the prompt mode could change the outcome in a short run. [Per-condition and paired results](../data/evaluation-snapshot/evaluation-summary.json)

### The published patch helped with a longer budget

On 16 matched math questions, original Qwen got 1 correct and stopped naturally once. The patched model got 8 correct and stopped naturally 13 times. The first 2,048 tokens of those same outputs yielded zero correct answers for either model. On one algebra problem, the patched model needed 8,142 tokens to finish with the right answer. [Per-question scores at both budgets](../data/mit-replication-results.json)

The [repeat map](../data/repeat-map.json) marks tokens in a 16-token sequence that appeared earlier in the same reply. A token counts once even if several windows overlap. This includes separated passages and uses all generated tokens as the denominator. The sustained loop score below requires consecutive copies.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/already-written-dark.svg">
  <img src="../figures/already-written-light.svg" alt="On 16 matched questions, 416,409 of 497,491 original tokens (84%) and 126,510 of 310,105 patched tokens (41%) belonged to repeated 16-token sequences. Correct answers rose from 1 to 8." width="100%">
</picture>

On a separate set of eight questions, the patch got 4/8 correct at each of two seeds. The original got 0/8 both times. With the patch, token-limit stops fell from eight at each seed to four at seed 0 and three at seed 42. All 32 responses triggered the repeat detector, which includes repeated lines as well as repeated token blocks. [Two-seed scores](../data/mit-confirmation-results.json)

![Correct answers rose from zero to four of eight at each seed. Token-limit stops fell from eight to four at seed zero and from eight to three at seed 42.](../figures/mit_two_seed_comparison.png)

I also tested each edited layer by itself. Layer 19 led the full patch by one correct answer across the eight questions sampled at two seeds. On a separate set of 16 questions, the full patch won 9/16 to 7/16 and hit the token cap 3/16 times, compared with 8/16 for layer 19 alone. The order changed with the question set. [Layer ablation results](../data/mit-layer-ablation-results.json) · [Fresh layer comparison](../data/mit-layer-check-results.json)

### Breaking a replayed loop was easier than finishing the answer

I saved token prefixes immediately after four copies of a repeated block, then restarted generation from those exact tokens. A continuation passed the loop screen if it avoided four copies of the original block in a row and had no uninterrupted verbatim repeat spanning 512 tokens or more. A second layer 23 edit made from Qwen’s own activations produced identical continuation tokens to original Qwen on all four held-out replays. [Layer 23 replay](manual-loop-edit-v2.md#can-the-checkpoints-escape-an-established-loop) · [Loop screen](early-loop-edit.md#reversible-changes-during-inference)

Moving to layers 15 and 19, I estimated a direction from activation changes between corresponding token positions in the first and fourth copies of each loop. On four separate cases, this edit increased loop-screen passes from 1/4 to 4/4. All four edited continuations exhausted the 1,024-token budget. On a clean math check, it lost one of the two answers that original Qwen got right. I dropped this edit from further checkpoint testing. [Replay and clean-question scores](early-loop-edit.md#replay-results)

I also recovered the approximate direction and strength of MIT’s patch from the published weight differences. Swapping in MIT’s directions while keeping my chosen columns improved the development loop screen. Swapping in MIT’s columns while keeping my directions did not improve that screen. I saved the first hybrid as a checkpoint and verified that only the two intended weight matrices changed. On four fresh questions at one seed and an 8,192-token cap, the hybrid solved one question in 5,032 tokens. Original Qwen and the published patch capped on all four and got zero correct on this set. [Strength and direction analysis](early-loop-edit.md#separate-strength-from-the-chosen-direction-and-columns) · [Fresh pilot and checkpoint audit](../data/early-loop-edit-results.json)

The [column indices](../data/edit-columns.json) show where those two edits differ. The hybrid and MIT’s patch share 10 of 64 columns in layer 15 and 11 of 64 in layer 19. Layer and column numbers start at zero.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/the-edit-dark.svg">
  <img src="../figures/the-edit-light.svg" alt="Two of Qwen’s 24 layers changed. The MIT patch and hybrid each edited 64 of 3,584 columns per layer. They shared 10 columns in layer 15 and 11 in layer 19." width="100%">
</picture>

### The hybrid matched MIT on correct answers

I kept the saved hybrid fixed and compared it with the original and MIT’s patch on eight new questions, four from GSM8K and four from MATH-500. I ran each question at seeds 0 and 42 for 48 generations in total. The checkpoints used the same prompts, sampler, and 32,768-token budget. I also scored the first 8,192 tokens of each response. [Frozen questions and settings](../data/hybrid-confirmation-design.json) · [Reproduction commands](early-loop-edit.md#confirm-the-saved-hybrid-at-a-longer-budget)

| Checkpoint | Correct within 8,192 tokens | Correct within 32,768 tokens | Natural stops at full budget | Sustained exact loops at full budget |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen | 0/16 | 1/16 | 1/16 | 9/16 |
| MIT patch | 4/16 | 10/16 | 13/16 | 1/16 |
| Hybrid | 5/16 | 10/16 | 10/16 | 4/16 |

The hybrid scored 5/8 at each seed. MIT scored 4/8 at seed 0 and 6/8 at seed 42. Each edit got two matched attempts right where the other missed. With equal totals, I’d favor the MIT patch for stopping on this sample. It hit the token cap three times, compared with six for the hybrid. These 16 attempts per checkpoint come from eight distinct questions, so the benchmark leaves broader accuracy and stopping performance open. [Per-question scores and receipts](../data/hybrid-confirmation-results.json)

## What I learned

At the longer budget, I reproduced the direction of MIT’s result on two local question sets. The counts describe small samples drawn from two math benchmarks. The different runtime, precision, grader, and sampling layout limit comparisons of the exact effect size. I did not run IFEval, so the instruction-following result remains specific to the original study. [Local protocol](mit-replication.md#frozen-comparison) · [Original setup](https://rikiyat.github.io/blog/weight-space-programming/)

My first instinct was to treat fewer repeats as a sign that the model was doing better. The replays showed why that can fail. An edit can interrupt a verbatim block and leave the model revisiting the same idea in different words. The clean check also caught a regression the replay metric missed. The final comparison showed the same lesson in a different way. Two edits can solve the same number of problems and differ in how often they stop. I now score correctness, natural stops, and sustained loops separately. [Replay and clean checks](early-loop-edit.md#replay-results) · [Two-seed comparison](../data/hybrid-confirmation-results.json)

## Rerun inference

The [README quick start](../README.md#try-it-with-saved-outputs) re-scores the archived short evaluation without downloading a model. For inference, install the [project requirements](../requirements.txt) in a Python environment and obtain [llama.cpp build b12756](https://github.com/ggml-org/llama.cpp/releases/tag/b12756) with its converter dependencies. Put the [pinned original checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) in `$study_dir/original` and the [MIT patch files](protocol.md#diagnostic-and-interventions) in `$study_dir/mit-patch`. Set `converter` to the script in your llama.cpp checkout.

From the repository root, apply the edits and convert the checkpoints to **F16 GGUF**. The MIT importer verifies the published tensor hashes. The Sol edit uses the [committed activation contrast](../data/activation-contrast.npy.gz) and [recipe](../data/sol-recipe.json).

```bash
study_dir='/path/to/qwen-weight-editing-models'
converter='/path/to/llama.cpp/convert_hf_to_gguf.py'

python3 edit.py apply --source "$study_dir/original" \
  --output "$study_dir/mit" --mit "$study_dir/mit-patch"
contrast=$(mktemp)
gzip -dc data/activation-contrast.npy.gz > "$contrast"
python3 edit.py apply --source "$study_dir/original" --output "$study_dir/sol" \
  --recipe data/sol-recipe.json --contrast "$contrast"

for model in original mit sol; do
  python3 "$converter" "$study_dir/$model" --outtype f16 \
    --outfile "$study_dir/$model-f16.gguf"
done
```

The [long-budget commands](mit-replication.md#run-locally) freeze the benchmark sample, run both checkpoints, and score matching responses. The [loop-edit commands](early-loop-edit.md#reproduce-the-comparison) cover replay and rebuilding the hybrid. To rerun the short four-condition evaluation, set `LLAMA_SERVER` to the executable and use the same `study_dir`.

```bash
export LLAMA_SERVER='/path/to/llama-server'
export STUDY_JOBS=8
export GPU_LAYERS=0
for arm in original sol mit thinking-off; do
  model="$arm"
  if [[ "$arm" == thinking-off ]]; then model=original; fi
  ./run_arm.sh "$arm" "$study_dir/$model-f16.gguf" "$study_dir/original" \
    data/evaluation.json "runs/eval-$arm.jsonl"
done
python3 collect_results.py --runs runs --output runs/evaluation-snapshot
```

The original short evaluation used CPU llama.cpp. Native Strata 0.2.28 rejected the dense `qwen35` GGUF in its compatibility check. The long-budget runs used CUDA offload. [Strata launch record](../data/strata-native-launch.txt) · [Inference runner](../run_arm.sh)

### Sources and earlier reports

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), 2026.
- Yang et al., [Steering Out of the Loop](https://arxiv.org/abs/2611.38097), 2026.
- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021. [GSM8K license](../data/GSM8K-LICENSE.txt)
- [Local replication report and final hybrid benchmark (PDF)](Qwen_Weight_Editing_MIT_Replication.pdf) · [Original short-run report (PDF)](Qwen_Weight_Editing_Study.pdf)

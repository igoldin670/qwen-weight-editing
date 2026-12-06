# Can a weight edit stop Qwen from looping?

A local study by Isaac Goldin. I took a small Qwen model that can get stuck
repeating itself and asked GPT‑6.2 Sol to propose a direct edit to its weights.
The experiment tracks whether the model repeats, finishes, and answers correctly.

![Workflow from finding a repeated passage to editing selected MLP weights and evaluating paired answers.](figures/study_workflow.png)

[Study paper (PDF)](docs/Qwen_Weight_Editing_Study.pdf) ·
[Editable paper](docs/Qwen_Weight_Editing_Study.docx) · [Protocol](docs/protocol.md)

## First finding

The Sol edit made the token that starts a repeat **less likely on two archived
prefixes and more likely on one**. In the third case shown below, the probability
stayed around 95%. The probe measures the model's next-token choice after the
same text. The generation comparison tests whether that change carries through
to complete answers.

![On three identical prefixes the change in repeat-onset probability was minus 0.2, plus 3.9, and minus 0.8 percentage points.](figures/repeat_onset.png)

In the first **eight matched generations**, exact repeats fell from **2 to 1**.
Both models still hit the token limit on all eight attempts. On GSM8K test
question 519, the original repeated the phrase “Royce takes 40 minutes more
than double Rob.” The edited model kept recalculating the same 280-minute
answer in different words and ran out of tokens before giving a final answer.

![First eight matched generations. Repetition fell from two to one. Both checkpoints had zero natural endings and zero correct final answers.](figures/paired_results.png)

The [paired counts and raw outputs](data/evaluation-snapshot/evaluation-summary.json)
cover the first four evaluation questions at two seeds. The full four-arm
evaluation is in progress. The [loader smoke test](data/smoke-summary.json)
verified that each condition returns a response on the laptop.

## Experiment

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

## Reproduce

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
./run_arm.sh original <original-f16.gguf> <original> data/evaluation.json runs/original.jsonl
./run_arm.sh sol <sol-f16.gguf> <original> data/evaluation.json runs/sol.jsonl
./run_arm.sh mit <mit-f16.gguf> <original> data/evaluation.json runs/mit.jsonl
./run_arm.sh thinking-off <original-f16.gguf> <original> data/evaluation.json runs/thinking-off.jsonl
python summarize.py --cases data/evaluation.json --run original=runs/original.jsonl \
  --run sol=runs/sol.jsonl --run mit=runs/mit.jsonl \
  --run thinking-off=runs/thinking-off.jsonl
python -m unittest discover -s tests
```

To verify a study snapshot against the frozen protocol and checkpoint hashes,
use the filenames `eval-<arm>.jsonl` and run
`python collect_results.py --runs runs --output data/evaluation-snapshot`.

The runner defaults to CPU inference. Set `LLAMA_SERVER` to the executable
and use `GPU_LAYERS` for the same offload setting across all arms. Native
Strata 0.2.28 rejected the dense `qwen35` GGUF during its model compatibility
check. The study used llama.cpp for the comparisons.
[Strata output](data/strata-compatibility.txt)

## References

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), 2026.
- Yang et al., [Steering Out of the Loop](https://arxiv.org/abs/2611.38097), 2026.
- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021.

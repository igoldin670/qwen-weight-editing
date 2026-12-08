# Qwen Weight Editing

![Qwen Weight Editing. A schematic highlights selected weight columns in layers 15 and 19.](figures/study_header.png)

Can a small edit to a model’s weights help it stop repeating itself and finish a math problem? I applied MIT’s published patch to **Qwen3.5-0.8B** and tested several edits of my own, all without fine-tuning.

[Read the study](docs/study.md) · [Try it with saved outputs](#try-it-with-saved-outputs) · [Run inference locally](docs/study.md#rerun-inference)

## One problem, two endings

On one MATH-500 algebra problem, original Qwen reached the **32,768-token cap** without a boxed answer. With MIT’s published patch, it stopped naturally at **8,142 tokens** with the correct answer. Both runs used the same question, prompt, seed, and token limit. I selected this case to show what a successful edit looked like. [Per-question scores](data/mit-replication-results.json)

![For one selected algebra problem, original Qwen hit the 32,768-token limit without a boxed answer. With MIT’s patch, it stopped naturally at 8,142 tokens with the correct answer.](figures/mit_paired_algebra.png)

## What happened

Across **16 matched questions** from GSM8K and MATH-500, correct answers rose from **1/16 to 8/16** and natural stops rose from **1/16 to 13/16** with the published patch. I ran each checkpoint once per question. Neither checkpoint had a correct boxed answer in the first 2,048 tokens of those same outputs. [Frozen questions](data/mit-replication-design.json) · [Aggregate chart](figures/mit_budget_comparison.png) · [Per-question scores](data/mit-replication-results.json)

## What I learned from my own edit

I used Qwen’s activations during repeated reasoning to build a separate edit. It disrupted the sustained repeat in **4/4 saved replays**, compared with **1/4** for the original weights. All four edited continuations still reached the token cap, and the edit lost one answer that original Qwen got right on a clean question. I now score repetition, stopping, and correctness separately. [Replay and clean-question results](docs/early-loop-edit.md#replay-results)

| Other follow-up | What the run supports |
| --- | --- |
| Published patch, two seeds | At 32,768 tokens, the patch got 4/8 correct at each seed. The original got 0/8 at each seed. Shorter or separated repeats remained common. [Scores](data/mit-confirmation-results.json) |
| Hybrid using MIT’s directions and my selected columns | The saved hybrid finished and answered 1/4 fresh questions correctly at an 8,192-token cap. The original and published-patch checkpoints scored 0/4 on this set. Four questions at one seed leave the general accuracy effect open. [Pilot results](docs/early-loop-edit.md#fresh-questions-with-the-mit-direction-hybrid) |

## Try it with saved outputs

From the repository root, use Python 3 and a Bash-compatible shell to re-score the committed **2,048-token evaluation**. The command reads real generations and checks their recorded settings. It needs no model download, GPU, or Python packages.

```bash
snapshot=$(mktemp -d)
python3 collect_results.py --runs data/evaluation-snapshot --output "$snapshot"
cmp "$snapshot/evaluation-summary.json" data/evaluation-snapshot/evaluation-summary.json
```

Expect **64 matched question and seed pairs** across four conditions. A silent `cmp` means the exported summary agrees byte for byte with the saved one. [Saved responses and summary](data/evaluation-snapshot/)

## Run the model

Use the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), the [Python requirements](requirements.txt), and llama.cpp build `b12756`. The instructions cover applying the patch, converting weights to F16 GGUF, generating matched responses, and scoring them. [Patch and setup](docs/study.md#rerun-inference) · [Long-budget commands](docs/mit-replication.md#run-locally)

## Study files

- [Study and findings](docs/study.md) covers MIT’s experiment, the local comparisons, and what I learned from the failed edits.
- [Long-budget protocol](docs/mit-replication.md) and [loop-edit protocol](docs/early-loop-edit.md) contain the commands, settings, and evidence for each run.
- Earlier replication report. [PDF](docs/Qwen_Weight_Editing_MIT_Replication.pdf) · [Word](docs/Qwen_Weight_Editing_MIT_Replication.docx)
- Original short-run report. [PDF](docs/Qwen_Weight_Editing_Study.pdf) · [Word](docs/Qwen_Weight_Editing_Study.docx)

Based on Experiment 8 of Takehi, Teoh, Zhang, and Khattab’s 2026 MIT CSAIL study. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)

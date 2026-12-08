# Qwen Weight Editing

Can a small edit to a model’s weights help it stop repeating itself and finish a math problem? I applied MIT’s published patch to **Qwen3.5-0.8B** and tested several edits of my own, all without fine-tuning.

[Read the study](docs/study.md) · [Try it with saved outputs](#try-it-with-saved-outputs) · [Run inference locally](docs/study.md#rerun-inference)

## What happened

With a 32,768-token budget, the published MIT patch raised correct answers from **1/16 to 8/16** and natural stops from **1/16 to 13/16**. This was a local comparison on eight GSM8K and eight MATH-500 questions, with one generation per question and checkpoint. [Frozen questions](data/mit-replication-design.json) · [Per-question scores](data/mit-replication-results.json)

![Two bar charts compare original Qwen and the MIT patch. At 32,768 tokens, the token-limit count fell from 15 of 16 to 3 of 16, and correct boxed answers rose from 1 of 16 to 8 of 16. Both checkpoints scored zero in the first 2,048 tokens.](figures/mit_budget_comparison.png)

*The 2,048-token results score the beginning of the same outputs. Both checkpoints answered 0 of 16 correctly within that budget.*

| Follow-up | What the run supports |
| --- | --- |
| Published patch, two seeds | At 32,768 tokens, the patch got 4/8 correct at each seed. The original got 0/8 at each seed. Shorter or separated repeats remained common. [Scores](data/mit-confirmation-results.json) |
| Edit from Qwen’s activations | The sustained-loop check went from 1/4 to 4/4 on separate saved loops. All four edited continuations hit the cap, and the edit lost a previously correct answer on a clean question. [Replay results](docs/early-loop-edit.md#replay-results) |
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

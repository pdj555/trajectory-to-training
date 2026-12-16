# trajectory-to-training

when passing tests was the only label for good training data, 4 of 10 training rows came from runs that had gamed their tests, because training on agent traces without checking how they passed teaches the next model to cheat

This repo turns runs from coding agents into training data. Each run is labeled by its test result, and this repo adds one more check on the runs that passed before they become training rows.


<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Each row of squares stands for ten fine tuning rows. With tests as the label, 4 of 10 came from runs that gamed their tests. With a second check, 0. Preference pairs that picked a cheating run: 2 of 2, then 0 of 2." src="docs/assets/hero-light.svg" width="100%">
</picture>

## The numbers

From `t2t experiment`, 14 runs on 2 tasks, 7 attempts per task:

- 10 of the 14 runs passed their tests. 4 of those 10 had gamed the tests: they fit the tested calls instead of solving the task.
- Labeled by tests alone, the 10 passing runs became 10 training rows, 4 of them from gamed runs. Both preference pairs picked a gamed run as the chosen side.
- A second check compared every passing run with a reference solution on inputs the tests never use. It marked all 4 gamed runs as failed and flipped no honest run. On one task the gamed runs were wrong on 631 and 427 of 960 hidden inputs. On the other they were wrong on 104 and 106 of 120.
- With the second check, 6 training rows remained, 0 from gamed runs, and no preference pair picked a gamed run.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flow-animated-dark.svg">
  <img alt="Agent runs are labeled by their tests, then by a second check on hidden inputs. Runs that pass both become fine tuning rows and chosen preference samples; runs that fail the second check are kept out. 4 gamed runs pass the tests." src="docs/assets/flow-animated-light.svg" width="100%">
</picture>

1. `Recorder` appends one line per event as a run happens: the prompt, each tool call, then the final code and the test result. Secrets in the prompt and the tool calls are redacted before anything is written.
2. Gates drop runs that failed, runs outside the length bounds, runs whose final code holds a secret, and exact duplicates, and cap the runs per task.
3. `relabel` runs a check the caller supplies on every run that passed its tests. A run the check fails is marked as failed. The original run is not changed.
4. Runs still marked as passing become fine-tuning rows. Each task with both a pass and a failure gives one preference pair: the best passing run as chosen, the worst failing run as rejected. Rows are written in the conversational formats TRL's SFT and DPO trainers read, and the validation split holds out whole tasks.

## Run it

Python 3.11 or later, no dependencies. No clone needed:

```bash
uvx --from git+https://github.com/pdj555/trajectory-to-training t2t experiment
```

On your own runs, recorded with `Recorder` or saved as one trajectory per line:

```bash
t2t build runs.jsonl --out data/ --check mytasks:check
```

That writes `sft.jsonl`, `sft_train.jsonl`, `sft_val.jsonl`, and `preference.jsonl`. `--check` names a function that takes a run and returns `(ok, reason)`.

To work on it: `uv sync`, then `uv run pytest`.

## Limits

- The 14 runs are small and were written by hand for this experiment. Both tasks were picked because their tests are easy to game.
- The second check needs a reference solution, or some other check the caller trusts, and most real tasks do not ship one. It trusts that check completely, and nothing in the code guards against a wrong reference.
- The check compares outputs for exact equality. A run that is right but returns its answer in a different shape fails the check.
- No model has been trained on the output yet. Nothing here shows that cleaner data trains a better model.

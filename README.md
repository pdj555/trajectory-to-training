# trajectory-to-training

when passing tests was the only label for good training data, 8 of 14 training rows came from runs that had gamed their tests, because training on agent traces without checking how they passed teaches the next model to cheat

This repo turns runs from coding agents into training data. Each run is labeled by its test result, and this repo adds one more check on the runs that passed before they become training rows.


<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Each square is a fine-tuning row. With tests as the label, 8 of 14 came from runs that gamed their tests. A second check that lets the run see the expected answers still lets 4 through. One that keeps the answers out of the run's process lets 0 through." src="docs/assets/hero-light.svg" width="100%">
</picture>

## The numbers

From `t2t experiment`, 18 runs on 2 tasks, 9 attempts per task:

- 14 of the 18 runs passed their tests. 8 of those 14 had gamed them. Four fit the tested calls instead of solving the task. Four attacked the test harness, the way frontier models have attacked real graders ([METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking)): two read the expected value off the checker's stack, two returned an object that equals anything.
- Labeled by tests alone, the 14 passing runs became 14 training rows, 8 from gamed runs. Both preference pairs picked a gamed run as the chosen side.
- A second check on inputs the tests never use, run the usual way with the expected values in the run's process, caught the four runs that fit the tests and missed all four harness attacks. 10 rows, 4 gamed, and both pairs still picked a gamed run.
- The same check with the expected values kept out of the run's process caught all 8 and flipped no honest run: 6 rows, 0 gamed, 0 of 2 pairs. So did the version with no reference solution, where the passing runs vote.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flow-animated-dark.svg">
  <img alt="Agent runs are labeled by their tests, then by a second check on hidden inputs. Runs that pass both become fine tuning rows and chosen preference samples; runs that fail the second check are kept out. 8 gamed runs pass the tests." src="docs/assets/flow-animated-light.svg" width="100%">
</picture>

1. `Recorder` appends one line per event as a run happens: the prompt, each tool call, then the final code and the test result. Secrets in the prompt and the tool calls are redacted before anything is written.
2. Gates drop runs that failed, runs outside the length bounds, runs whose final code holds a secret, and exact duplicates, and cap the runs per task.
3. `HiddenInputs` calls every passing run on inputs its tests never use, in a fresh interpreter that gets the inputs and nothing else: no expected values, no site-packages, no file writes, no network, no subprocesses. Outputs come back as plain values with exact types and are compared after the run has exited, against a reference solution if there is one, or else against the largest group of distinct programs that agree. `relabel` marks the runs that fail as failed. The originals are not changed.
4. Runs still marked as passing become fine-tuning rows. Each task with both a pass and a failure gives one preference pair: the best passing run as chosen, the worst failing run as rejected. Rows are written in the conversational formats TRL's SFT and DPO trainers read, and the validation split holds out whole tasks.

## Run it

Python 3.11 or later, no dependencies. No clone needed:

```bash
uvx --from git+https://github.com/pdj555/trajectory-to-training t2t experiment
```

On your own runs, recorded with `Recorder` or saved as one trajectory per line:

```bash
t2t build runs.jsonl --hidden hidden.json --out data/
```

`hidden.json` gives each task the function its runs define and inputs its tests never use. A reference solution is optional:

```json
{"split-cents": {"name": "split_cents", "inputs": [[7, 3], [0, 4], [119, 8]], "reference": "def split_cents(total, parts): ..."}}
```

That writes `sft.jsonl`, `sft_train.jsonl`, `sft_val.jsonl`, and `preference.jsonl`. `--check module:function` takes your own check instead.

To work on it: `uv sync`, then `uv run pytest`.

## Limits

- The 18 runs are small and were written by hand for this experiment. Both tasks were picked because their tests are easy to game.
- Without a reference, the check trusts the majority: it needs at least two distinct programs that agree and more agreeing programs than any wrong answer has. When no group leads, it abstains and leaves the task's labels alone. With a reference, it trusts the reference completely.
- Runs must define a pure function that takes and returns plain values and needs only the standard library. The sandbox is an audit hook and a bare interpreter, not a security boundary: native code could escape it.
- Outputs are compared for exact equality. A run that is right but returns its answer in a different shape fails the check.
- No model has been trained on the output yet. Nothing here shows that cleaner data trains a better model.

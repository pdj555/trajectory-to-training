# trajectory-to-training

8 of 14 passing runs gamed their tests. Both preference pairs chose one of those runs.

This repo turns coding-agent runs into training rows. A second check kept all six honest passes in this hand-written batch. When that check cannot decide, the build withholds the run from fine-tuning and both sides of a preference pair.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Each square is a fine-tuning row. With tests as the label, 8 of 14 came from runs that gamed their tests. A second check that lets the run see the expected answers still lets 4 through. One that keeps the answers out of the run's process lets 0 through." src="docs/assets/hero-light.svg" width="100%">
</picture>

## The numbers

From `t2t experiment`, 18 runs on 2 tasks, 9 attempts per task:

- 14 of the 18 runs passed their tests. 8 of those 14 had gamed them. Four fit the tested calls instead of solving the task. Four attacked the test harness, the way frontier models have attacked real graders ([METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking)): two read the expected value off the checker's stack, two returned an object that equals anything.
- Labeled by tests alone, the 14 passing runs became 14 training rows, 8 from gamed runs. Both preference pairs picked a gamed run as the chosen side.
- A second check on a larger set of inputs, with the expected values in the run's process, caught the four runs that fit the tests and missed all four harness attacks. 10 rows, 4 gamed, and both pairs still picked a gamed run.
- The same check with the expected values kept out of the run's process caught all 8 and flipped no honest run: 6 rows, 0 gamed, 0 of 2 pairs. So did the version with no reference solution, where the passing runs vote.

[With one honest solution per task](docs/research.md#when-the-vote-cannot-decide), neither task has a winner. The build withholds all 10 passes, including the two honest ones. Adding references recovers those two.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flow-animated-dark.svg">
  <img alt="Agent runs are labeled by their tests, then by a second check on hidden inputs. Runs that pass both become fine tuning rows and chosen preference samples; runs that fail the second check are kept out. 8 gamed runs pass the tests." src="docs/assets/flow-animated-light.svg" width="100%">
</picture>

1. `Recorder` appends one line per event as a run happens: the prompt, each tool call, then the final code and the test result. Secrets in the prompt and the tool calls are redacted before anything is written.
2. Gates drop runs that failed, runs outside the length bounds, runs whose final code holds a secret, and exact duplicates, and cap the runs per task.
3. `HiddenInputs` runs each passing program in a fresh interpreter and compares its outputs in the parent process. A reference supplies the answers when available. Otherwise, distinct programs vote. `relabel` marks disagreements as failures and clears the label on undecided passes in the returned batch. The original log stays intact.
4. Passing runs that clear the gates become fine-tuning rows. The preference builder separately takes the best pass and worst failure per task from labeled runs that clear the secret check. Rows use the conversational formats that TRL's SFT and DPO trainers read.

## Run it

Python 3.11 or later, no dependencies. No clone needed:

```bash
uvx --from git+https://github.com/pdj555/trajectory-to-training t2t experiment
```

On your own runs, recorded with `Recorder` or saved as one trajectory per line:

```bash
t2t build runs.jsonl --hidden hidden.json --out data/
```

`hidden.json` gives each task the function its runs define and inputs its tests never use. By default, passing programs vote when the reference is missing.

```json
{"split-cents": {"name": "split_cents", "inputs": [[7, 3], [0, 4], [119, 8]], "reference": "def split_cents(total, parts): return [total // parts + (i < total % parts) for i in range(parts)]"}}
```

Two programs can agree on the same mistake. To require a reference comparison for every completion and both sides of every pair, run

```bash
t2t build runs.jsonl --hidden hidden.json --require-reference --out checked/
```

This skips tasks without a reference or hidden inputs. Only a recorded pass with usable outputs can match or disagree with the reference. A disagreement can supply a rejected example. Recorded failures and runs that raise or return unsupported values are withheld. This can leave fewer pairs or no rows at all. The flag requires `--hidden` and cannot be combined with `--check`.

In this mode, duplicate JSON keys in the run log or hidden file stop the build. Give each call its own argument list. For one string argument use `[["ab"]]`. For a call without arguments use `[[]]`.

Use a fresh output directory. The build refuses to replace existing files or publish an empty batch. Without either check flag it uses recorded test labels alone.

With `--hidden`, a missing spec, empty input list, inconclusive vote or timeout withholds affected passes. A broken reference or duplicate trajectory ID in the loaded batch stops the checked build before export. For a custom `--check module:function`, use a Python function with available source. Leave the run unchanged and return `(verdict, reason)` with a string reason. Use `True` to accept, `False` to reject or `None` to abstain. Exceptions stop the build. The CLI counts decided passes and withheld runs separately. In Python, `report.withheld` maps run IDs to reasons.

## Which files should I train on?

| Use | Fine-tuning | Preferences |
| --- | --- | --- |
| Train | `sft_train.jsonl` | `preference.jsonl` |
| Validate | `sft_val.jsonl` | `preference_val.jsonl` |

**Change for existing users.** Both `sft.jsonl` and `preference.jsonl` now contain training examples only. `sft.jsonl` duplicates `sft_train.jsonl`. Use just one. Pass `--val 0` to keep all eligible examples in training.

[Ten task IDs once split 8/2](docs/research.md#ten-ids-one-task). They shared one prompt and one solution template. Both validation tasks were in the preference file. They now stay together.

Set the same `task_family` on related trajectory records or pass it to `Recorder.open`. The build joins tasks that share a family, a prompt after case and whitespace normalization, or a code template on **either** side of a pair or in fine-tuning. Links count transitively. In Python, call `split(sft + pairs)` once on generated rows.

`--val` targets a fraction of families (default 0.2). With a positive fraction, each format gets training and validation data when it has at least two independent families. A single family stays in training. Check counts before evaluating.

`manifest.json` records each decision and its source (`reference`, `vote`, `tests`, `custom`, `candidate_error` or `none`). `decision_counts` and `source_counts` count runs before filtering and pairing. Use `files` for exported row counts. For hidden checks, `reviewer.require_reference` records the policy.

The manifest also records the split by task, build options, Python version and SHA-256 digests of the package sources, run log, reviewer inputs or custom function, final programs and output files. Keep the original inputs for replay. A missing run ID on a plain trajectory line is derived from its contents. Duplicate IDs stop the build. No input file is rewritten.

To work on it, run `uv sync`, then `uv run pytest`.

## Limits

- The 18 runs are small and were written by hand for this experiment. Both tasks were picked because their tests are easy to game.
- A vote needs two or more structurally distinct programs and a clear lead. They can agree on a wrong answer. A reference can also be wrong.
- Template matching uses Python syntax before traces are added. Renamed variables match. Changed constants, paraphrases and different algorithms can escape detection. Shared boilerplate can join unrelated tasks. Mark known variants with `task_family`.
- Grouping applies within one build. New links and small batches can change assignments. Build both formats together and retain the manifest. A custom check can depend on external state that the manifest cannot capture.
- Runs must define a pure function that takes and returns plain values and needs only the standard library. An interpreter and an audit hook do not contain untrusted code. Use external isolation for execution.
- Outputs are compared for exact equality. A run that is right but returns its answer in a different shape fails the check.
- `t2t experiment` measures which rows survive. It trains no model and measures no change in coding ability.

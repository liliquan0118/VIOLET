# Review of the baseline runs that passed the baseline's own judge

The reviews in the other baseline folders cover the runs in which a baseline's own judge reported a failure. This folder covers the remaining runs, in which the judge reported nothing, to see whether they hide violations.

| File | Contents |
|---|---|
| `runs_index.json` | All 2,579 runs covered, by model, baseline and domain. A run is named `<model>_<baseline>__<run id>`. |
| `execution_traces.jsonl.gz` | The conversations of these runs. |
| `verdicts_and_reviews.jsonl.gz` | `find/answers/`: the first review of every run, listing any violation found. `find/second/`: a second, independent review of the runs listed in `runs_sampled_for_second_review.json`. `review/` and `adjudication/`: the confirmation of every violation found, and the resolution of disagreements. `mapping/`, `grouping/`, `merge/`: the assignment of each confirmed violation to a refined specification or, if none fits, to a new rule. |
| `runs_sampled_for_second_review.json` | The 150 runs reviewed a second time: 25 drawn at random, for each model and baseline, from the runs in which the first review found nothing. |
| `review_item_key.json` | The confirmation step was blind to the model and baseline. This file maps each anonymous item id (`r0001`, ...) back to its run. `kind` is `flagged` for a run with a finding in the first review and `sample` for one from the second review. |
| `results.json` | The outcome for each model and baseline: number of bugs, how many fall on the 551 refined specifications and how many on new rules, the runs behind each bug (`bug_runs`) and the text of each rule (`bug_rules`). `new_rules` gives the text of the rules outside the 551 specifications. |

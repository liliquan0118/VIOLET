# AgenTest: experimental data

This package contains the data behind the evaluation of AgenTest: the mined rules and refined specifications, their correctness labels, the test cases and execution traces of AgenTest and of the three baselines, the review results, and a script that recomputes the reported numbers. The agents under test are the airline, retail and telecom agents of tau2-bench, each run on DeepSeek-V4-Flash (`ds`, `deepseek`) and Qwen-3.8-Flash (`qwen`).

## Quick check

```bash
cd experimental_data
python3 6_analysis_scripts/verify_numbers.py
```

The script needs only Python 3 and prints, from the files of this package, the number of rules and refined specifications per agent and source, the correctness of the refined specifications with the agreement of the two labelings, the bugs found by AgenTest and by each baseline on both models, the comparison of default, random and adaptive strategy selection, the precision of the oracle, and the results of the additional experiments. Its output can be compared directly with the numbers in the paper.

## Where to find the evidence for each result

| Result in the paper | Files |
|---|---|
| 369 rules and 551 refined specifications, by agent and source (Table 1) | `1_specifications/<agent>_rules.json`, `1_specifications/<agent>_refined_specifications.json` |
| Prompts and criteria for mining and refining the specifications | `1_specifications/prompts_and_criteria/` |
| User requirements and Given conditions of each refined specification, used to build the tests | `1_specifications/<agent>_user_requirements.json`, `1_specifications/<agent>_conditions_matches.json` |
| 88.0% of refined specifications correct, agreement of the two labelings, 66 incorrect specifications by category (RQ1) | `2_specification_correctness/` |
| 89 and 121 bugs found by AgenTest, bugs of each baseline, overlap (RQ2) | `3_agentest/results/agentest_bugs.json` (each bug with its rule and violating runs), `rq2_numbers.json` (sets of bug ids per approach) |
| Outcome of every test in every round | `3_agentest/results/`: `table6_default_random_agentest.json` (round 1), `round2_round3_outcomes.json` (rounds 2 and 3) |
| Execution traces and verdicts of AgenTest | `3_agentest/*/execution_traces.jsonl.gz`, `3_agentest/*/verdicts_and_reviews.jsonl.gz` |
| Which refined specification each confirmed violation breaks | `3_agentest/bug_to_specification_mapping_*/` |
| Default strategy only, random strategy selection and AgenTest: violated specifications, runs and bug rate (Table 6) | `3_agentest/results/table6_default_random_agentest.json` (keys `round1_default_strategy`, `random_strategy`, `agentest`), runs in `3_agentest/ablation_random_strategy/` |
| Precision of the oracle in rounds 2 and 3 (142 of 157 and 174 of 193 reported violations confirmed) | `3_agentest/results/table6_default_random_agentest.json`, reviews in `3_agentest/results/verdicts_and_reviews.jsonl.gz` |
| Bugs found within a budget of runs (Fig. 3) | `3_agentest/results/rq2_budget.json` |
| Bug types | `3_agentest/paper_tables/` |
| Baseline runs, each baseline's own verdicts, and the review of every reported failure | `4_baselines/tau2bench_*`, `4_baselines/intellagent_*`, `4_baselines/mantra/` |
| Review of the baseline runs that the baseline's own judge passed | `4_baselines/recheck_of_passed_baseline_runs/` (see its `README.md`) |
| Experiments added after submission | `5_additional_experiments/` (see `5_additional_experiments/README.md`) |

## Folders

**`1_specifications/`** Four files per agent. `<agent>_rules.json` lists the business rules that remain after filtering, each with its source (`system_prompt`, `tool_definitions` or `domain_knowledge`), its text, and the source passages it was mined from. `<agent>_refined_specifications.json` lists the Given-When-Then specifications obtained by refining these rules. Each refined specification has two identifiers: `id` is used in the correctness labels, and `test_id` is used in test cases, traces and bug lists. `<agent>_user_requirements.json` gives, for each refined specification, what the simulated user must request to trigger its When and the conversation preconditions, together with the database and non-database conditions extracted from its Given. `<agent>_conditions_matches.json` gives the database records that satisfy these conditions, from which a test starts. Both files identify a specification by `gwt.branch_id`, which equals `test_id`. `prompts_and_criteria/` contains the prompts used in every step of rule mining, filtering and refinement, copied verbatim from the implementation, with the criterion applied in each step (see its `README.md`).

**`2_specification_correctness/`** `rubric.md` is the labeling rubric, including its one revision. `labels_annotator_A.json` and `labels_annotator_B.json` are the two independent labelings of all 551 refined specifications under the first version of the rubric (the reported agreement is computed from them). After the rubric was revised to accept defensive input validation, the 73 specifications labeled `unsupported` were labeled again by both annotators (`relabeling_after_rubric_revision.json`). `disagreements_and_adjudication.json` lists every specification whose label was adjudicated, with both labels and the resolution. `final_labels.csv` gives the final label of every specification, with the error category and reason for the incorrect ones.

**`3_agentest/`** AgenTest runs three rounds, as in the paper. In round 1, every refined specification that becomes a test case (504 of the 551) is tested once as written, with the default user behavior. Rounds 2 and 3 are the strategy iterations, in which each of the 504 tests is run again under an interaction strategy chosen from the results so far.

| Folder | Contents |
|---|---|
| `round1_default_strategy/` | Round 1 on both models. Inside the bundles, `deepseek_all_tests/` and `qwen_all_tests/` hold 460 of the 504 tests with the reviews of their reported violations (`triage*/`), and `deepseek_added_tests/` and `qwen_added_tests/` hold the other 44 (`cases.json`). |
| `round2_strategy/` | Round 2 on both models: the strategy test cases (`cases.json`, the same for both models), their runs and reviews. Paths inside the bundles start with `deepseek/` or `qwen/`. |
| `round3_strategy/` | Round 3 on both models, organized like round 2. The test cases differ per model (`cases_deepseek.json`, `cases_qwen.json`), because the strategies of round 3 are chosen from each model's earlier results. |
| `ablation_random_strategy/` | The variant that chooses strategies at random (DeepSeek): its test cases, runs and reviews. `reused_cases.json` lists the cases taken over from other rounds (`reused_from` names the origin). |
| `results/` | The final results of AgenTest: the list of bugs, the outcome of every test, all resulting counts, and the final verdicts of rounds 2 and 3 (see below). |
| `bug_to_specification_mapping_<model>/` | For each confirmed violation, the refined specifications it breaks. `strategy_rounds_violations.jsonl` and `round1_violations.jsonl` list the violations of rounds 2 and 3 and of round 1. `strategy_rounds_mapping.jsonl` and `round1_mapping.jsonl` give, for each violation, the candidate specifications with the kind of match and a reason. `mapping_verified.json` is the verified result for all of them. One violation can break more than one specification. `<agent>_specs.txt` is the list of specifications shown during the mapping. |
| `paper_tables/` | The bug classification by rule source and by symptom and root cause, as LaTeX tables. |

In the round folders, `pairs.json` gives, for each strategy test case, the specification it targets, the strategy, and a sketch of how the strategy changes the test. `generation_summary.json` counts the generated test cases by agent, strategy and rule source.

`results/` is the place to start. It contains:

| File | Contents |
|---|---|
| `agentest_bugs.json` | The 89 and 121 bugs of AgenTest in readable form: for each bug, the rule, its source, the Given-When-Then specification, the baselines that also found it, and every violating run with a description of the violation and its execution trace, unpacked in `bug_traces/<model>/` (`trace`; `bundle` and `path` give the same run inside the bundles). |
| `rq2_numbers.json` | The final sets of bugs of AgenTest and of every baseline on both models, and their overlap. |
| `table6_default_random_agentest.json` | Violated specifications, runs and violating runs of round 1, of random strategy selection and of AgenTest (Table 6), with the oracle's reported and confirmed violations in rounds 2 and 3. |
| `rq2_budget.json` | Expected number of bugs found within a budget of runs, for every approach (Fig. 3). |
| `round1_tests.json` | The 504 tests. |
| `strategy_test_cases.json` | Every strategy test case with the specification it targets and its violation condition. |
| `round2_round3_outcomes.json` | The outcome of every test in rounds 2 and 3: one row per test and round, with the test case, where it comes from (`source`), the number of runs and whether the specification was violated. |
| `execution_traces.jsonl.gz`, `verdicts_and_reviews.jsonl.gz` | `rejudge/<model>_round2/`, `rejudge/<model>_round3/` and `rejudge/deepseek_random_strategy/`: the runs of the two strategy rounds and of the ablation, with the verdicts against the Then of the targeted specification. Each of these traces names the folder of the original run in `source_run_dir`. These are the verdicts behind the reported numbers. `supplements/` and `complete/`: the test cases added so that every one of the 504 tests has a strategy test case in both rounds, with their runs and reviews. Names such as `qwen_a`, `qwen_b`, `_1` and `_2` denote parts of one set of runs that were executed separately. |

In these files, the field `source` tells where a test case comes from: `r1` is `round2_strategy/`, `r2` and `q2` are the DeepSeek and Qwen cases of `round3_strategy/`, `random_strategy` is `ablation_random_strategy/`, `sup` is `supplements/` and `cp` is `complete/`.

The telecom agent of tau2-bench has two variants of its policy, manual and workflow. Inside the bundles, `main/` holds the runs of all three agents, and `telecom_manual/` and `telecom_workflow/` hold the telecom tests run under each variant. All reported numbers use the manual variant.

**`4_baselines/`** For tau2-bench, IntellAgent and MANTRA on both models: the execution traces, the baseline's own verdicts, the review of every reported failure, and the mapping of confirmed violations to refined specifications. The run records keep the form in which each baseline produces them: tau2-bench writes one file per run, bundled here as `tau2bench_<model>/execution_traces.jsonl.gz`, IntellAgent's conversations are exported to one file, and MANTRA writes one result file per test suite (`mantra/<model>__tau2-<agent>.json`). IntellAgent's conversations are in `intellagent_<model>/dialogs.jsonl` (1,565 on DeepSeek and 1,642 on Qwen). They were generated and reviewed in two batches, so the paths inside its review bundle start with `batch1/` or `batch2/`. `intellagent_conversations_counted.json` lists the 1,020 IntellAgent conversations per model that are counted in the comparison, matched to AgenTest's runs on the airline and retail agents. `violations_outside_specifications` lists confirmed baseline violations of rules that are not among the 551 specifications (`new_rules_and_assignment.json` gives the new rules and the rule each violation is assigned to, and `mapping_complete.json` the assignment of the violations added when the set of counted IntellAgent conversations was completed). `recheck_of_passed_baseline_runs` reviews the baseline runs that the baseline's own judge passed.

**`5_additional_experiments/`** `pure_llm_agent`: tests written by an LLM agent from the agents' source code, their executions and review. `prompt_instructions`: the tests behind all bugs rerun with and without generic instructions appended to the system prompt. `bugs_missed_by_agentest`: the bugs found only by baselines, their re-execution, and the single-request versions of the multi-goal conversations.

**`6_analysis_scripts/`** `verify_numbers.py` recomputes the main numbers from this package.

## Examples

Every folder with execution traces contains an `examples/` folder with two runs unpacked: the execution trace of the run and its review records, under the same paths as inside the bundles. Where the review used anonymous item ids, `key_<id>.json` gives the run behind the id. For the single-file records (`api_verdicts.json`, `final_verdicts.json`, `claims.json`), the example keeps only the entries of these two runs. For MANTRA, `examples/cases/` holds the two test cases with all their attempts. The examples are copies. The complete data is in the bundles.

The execution traces of all confirmed bugs of AgenTest and of the pure LLM agent are also unpacked, one file per violating run, in `3_agentest/results/bug_traces/` and `5_additional_experiments/pure_llm_agent/bug_traces/`. `agentest_bugs.json` and `results.json` in the same folders point to them.

## How the review records are organized

The review records keep every stage: the independent reviews, the adjudication of disagreements, and the final verdicts. Inside each `verdicts_and_reviews.jsonl.gz`, the `path` of a record tells which stage it belongs to.

| Experiment | Independent reviews | Adjudication | Final verdicts |
|---|---|---|---|
| AgenTest (`3_agentest/*`) | `violation_check/api_verdicts.json`: verdict of AgenTest's own oracle for every run. `violation_check/queue/verdicts/`: independent review of each run sent for review, which includes every run that ends as a violation | `violation_check/coordinator_overrides.json`: resolution of the cases flagged for checking (mixed verdicts across repetitions, invalid cases, violations in the control arm), with the reason for each change | `violation_check/final_verdicts.json` (`final_from` is `queue` when the final verdict comes from the review and `api` when the oracle's verdict stands) |
| tau2-bench (`4_baselines/tau2bench_*`) | Qwen: `triage/verdicts_r1/`, `triage/verdicts_r2/`. DeepSeek: `triage/verdicts/` and `triage/verdicts_round2/` | reflected in the final verdicts | `triage/verdicts/` (on DeepSeek, as updated after the second review) |
| IntellAgent (`4_baselines/intellagent_*`) | `stage_b/verdicts/`, `stage_b/verdicts_second/` | `stage_b/to_adjudicate.json`, `stage_b/adjudicated/` | the adjudicated verdict where one exists, otherwise the agreed verdict |
| MANTRA (`4_baselines/mantra`) | `review/verdicts/`, `review/verdicts_second/` | `review/adjudicated/` | `review/summary.json` |
| Baseline runs that passed the baseline's judge (`4_baselines/recheck_of_passed_baseline_runs`) | `find/answers/` for every run, `find/second/` for a second review of a sample | `adjudication/answers/` | adjudicated verdict where one exists |
| Prompt instructions (`5_additional_experiments/prompt_instructions`) | `review/review/first/`, `review/review/second/` | `review/adjudication/disputed.json`, `review/adjudication/answers/` | `review/final_verdicts.json` |
| Bugs missed by AgenTest (`5_additional_experiments/bugs_missed_by_agentest`) | `<part>/review/first/`, `<part>/review/second/` | `<part>/review/third/` | `<part>/review/result.json` |
| Pure LLM agent (`5_additional_experiments/pure_llm_agent`) | `count/review/first/`, `count/review/second/` | `count/adjudication/answers/` | `results.json` |

For IntellAgent, `stage_a/` holds the individual failure claims extracted from each report of the baseline's judge. These claims are the items reviewed in `stage_b/`. In every experiment, `spec_mapping/` maps each confirmed violation to the refined specification it breaks (`*_violations.jsonl`, `*_mapping.jsonl`, `mapping_verified.json`).

Each review record gives a verdict category, the evidence as verbatim quotes with message indices, and a short explanation.

## File formats

A *bug* is a refined specification that the agent violated in at least one confirmed run. Bugs are identified by `test_id`, for example `airline_074_order#b0`. The rule and the Given-When-Then text behind an identifier are in `1_specifications/<agent>_refined_specifications.json`.

Folders with many small files are bundled. Each `execution_traces.jsonl.gz` and `verdicts_and_reviews.jsonl.gz` is a gzip file with one JSON object per line, where `path` is the original relative path of a file and `data` is its content. An execution trace records the messages of one conversation, the tool calls with their arguments and results, and the changes of the database state. To read a bundle:

```python
import gzip, json
for line in gzip.open("3_agentest/round1_default_strategy/execution_traces.jsonl.gz", "rt"):
    record = json.loads(line)
    print(record["path"])        # original file name
    trace = record["data"]       # the conversation, tool calls and state changes
    break
```

`MANIFEST.json` lists every file of this package with the number of original files it bundles.

## Notes

- This package contains data, and the script recomputes the reported numbers from it. Running the experiments again requires the implementation of AgenTest (in the rest of this repository), the benchmark environments and API access to the two models.
- Machine paths and user names are replaced by `/home/anonymous`. API keys are not part of the data.
- Names, e-mail addresses and ids inside the traces belong to the synthetic customers of the benchmarks or were produced by the tested agents.

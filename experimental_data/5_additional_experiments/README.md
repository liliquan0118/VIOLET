# Additional experiments

These experiments were run after submission. Each folder contains the test cases, the execution traces (`execution_traces.jsonl.gz`) and the review results (`verdicts_and_reviews.jsonl.gz`). Paired numbers are for DeepSeek-V4-Flash and Qwen-3.8-Flash.

| Folder | Experiment | Result |
|---|---|---|
| `pure_llm_agent/` | An LLM agent receives the source code of each agent and writes 1,512 tests, as many as AgenTest runs. The tests run on both models with the same simulated user. | 26 and 49 bugs, against 89 and 121 for AgenTest. 6 and 9 of them break rules that were not mined. |
| `prompt_instructions/` | Generic instructions are appended to each system prompt, and the tests behind all bugs are run three times with and three times without them. | With the instructions, 73 of 89 and 91 of 121 bugs still occur. Without them, 82 and 105 occur. |
| `bugs_missed_by_agentest/` | The 45 bugs found only by baselines (20 and 25) are run at least three more times in their original tasks. Multi-goal conversations are also reduced to the single request in which the rule was broken and run three times. | 38 bugs occur in multi-goal tasks and 7 in single-goal tasks. 23 recur. Of the 19 recurring multi-goal bugs, 12 disappear with a single request. |

In `pure_llm_agent/`, `results.json` lists the bugs: for each bug, the rule, the violating runs with a description of the violation, the execution trace unpacked in `bug_traces/<model>/` (`trace`), and the location of the same run and of its test inside the bundles. A bug is counted when the violation that a test was written to expose occurs and the review confirms it. Other violations observed in the same run are not counted, and contested specifications are excluded, as for AgenTest. Inside the bundles, `full1512/writer/` holds the tests as the LLM agent wrote them, `full1512/<model>/runs/` their executions, and `full1512/count/` the review.

In `prompt_instructions/`, `appended_instructions.md` is the text appended to each system prompt, `results.json` holds the counts above, `cases_<model>.json` lists the rerun tests, and `case_bugs_<model>.json` maps each test to the bug it exposes. In the bundled paths, `plain` is the original prompt and `hardened` is the prompt with the instructions. `full/` covers the tests from the strategy-driven rounds and `aswritten/` the tests from the first round.

Each folder has an `examples/` folder with two runs unpacked (see the main `README.md`).

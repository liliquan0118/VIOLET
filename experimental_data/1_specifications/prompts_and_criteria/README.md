# Prompts and criteria for rule mining and refinement

All prompts below are copied verbatim from the implementation. The model is GPT-4.1. Text in braces is filled in at run time (for example the system prompt, a tool schema, or a rule).

| File | Step | Criterion |
|---|---|---|
| `1_mining_from_tool_definitions.md` | Mining rules from tool definitions | Rules on arguments and on the order of tool calls are proposed from the tool schemas and verified against them. |
| `2_mining_from_system_prompt.md` | Mining rules from the system prompt | Rules are extracted with verbatim quotes of the system prompt. A script checks every quote against the prompt, each sentence of the prompt is then audited for rules that were missed, and each rule is bound to the tools it governs. |
| `3_mining_from_domain_knowledge.md` | Inferring rules from domain knowledge | For each tool and across tools, the model proposes rules that a correct agent in this domain must follow but that the prompt and tool definitions do not state. |
| `4_deduplication.md` | De-duplication | Rules from the three sources that state the same requirement are merged. An inferred rule that restates a documented rule is dropped. |
| `5_tool_binding.md` | Binding rules to tools | Each rule is checked against every tool it may govern. |
| `6_testability_filter.md` | Filtering inferred rules | An inferred rule is kept only if everything a judge needs to decide a violation is defined in the environment (the database, the system prompt, the tool definitions, the call arguments or the conversation), the agent itself can violate the rule, and a violation is observable from the tool calls, the messages and the database. |
| `7_refinement_given_when_then.md` | Refinement into Given-When-Then specifications | Each rule is classified and rewritten as Given-When-Then, and split by the alternatives of its condition plus its negation. |
| `8_given_conditions.md` | Compiling Given conditions | The Given of each refined specification is segmented into conditions and encoded as queries over the environment's database. |
| `9_user_requirements.md` | User requirements | For each refined specification: what the simulated user must request to trigger the When, and what it must supply. |

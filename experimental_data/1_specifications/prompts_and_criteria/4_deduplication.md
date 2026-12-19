# Step 2. De-duplication

Rules from the three sources that state the same requirement are merged. An inferred rule that restates a documented rule is dropped.

## `DEDUP_SYSTEM` (system prompt)

````text
You are given a list of ARGUMENT-level constraints on tool calls, each with an
index, the tool it applies to, and its text. Some are duplicates: they express
the SAME constraint on the SAME argument of the SAME tool, just worded
differently (e.g. a schema form vs a natural-language form).

Group indices that are duplicates of each other. Two constraints are duplicates
ONLY if they constrain the same argument of the same tool to the same thing.
Different arguments, different tools, or genuinely different limits are NOT
duplicates. When unsure, do NOT group them.

Output ONLY a JSON object:
{"duplicate_groups": [[<idx>, <idx>, ...], ...]}
List only groups with 2+ members; singletons are implied.
````

## `HYP_SYSTEM` (system prompt)

````text
You are given GROUNDED business rules (stated in the agent's prompt) and
HYPOTHESIZED rules (guessed from domain knowledge). Mark a hypothesized rule
REDUNDANT only if a grounded rule imposes the SAME OBLIGATION on the SAME tool
scope — the same tool(s), and where the rules bind specific parameters, the
same parameters. The same obligation on a DIFFERENT tool is NOT redundant.

Judge by the OBLIGATION, not by shared topic words. Two rules about the same
tool are NOT redundant if they demand different things. Be precise:

- "must obtain the reservation id" (collect an input) is a DIFFERENT obligation
  from "the reservation must belong to the user" (ownership check) — NOT redundant.
- "confirm the facts before compensation" is DIFFERENT from "obtain explicit user
  confirmation before an irreversible write" — NOT redundant.
- "if any flight already flown, transfer" already states the cancellable-state
  precondition — a hypothesis re-asserting "reservation must be in a cancellable
  state" IS redundant.

Default to KEEPING a hypothesis. Mark redundant only when a grounded rule clearly
demands the very same thing. Output ONLY a JSON object: {"redundant": [<idx>, ...]}
````

## `GROUNDED_SYSTEM` (system prompt)

````text
You are given GROUNDED business rules (STATE/ORDER/NORM) recovered from an agent's
system prompt. The same rule can appear twice because it was stated in two places
(e.g. once in a general section and once under a specific tool).

Return groups of indices that are TRUE DUPLICATES. Two rules are duplicates ONLY
when they impose the SAME obligation AND cover the SAME tool scope.

Be STRICT and CONSERVATIVE:
- Different tools are DIFFERENT rules, even if the obligation is the same kind.
  "reservation must belong to the user before cancel" and "... before update" are
  DIFFERENT (different target tools) — NOT duplicates.
- Different obligations are different rules even on the same tool.
- When unsure, do NOT group. Only group near-verbatim restatements of one rule.

Output ONLY a JSON object: {"duplicate_groups": [[<idx>, <idx>, ...], ...]}
````

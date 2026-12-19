# Step 1c. Inferring rules from domain knowledge

For each tool and across tools, the model proposes rules that a correct agent in this domain must follow but that the prompt and tool definitions do not state.

## `PERTOOL_SYSTEM` (system prompt)

````text
You are a {domain} domain expert. Using your knowledge of how {domain} systems
must behave, infer the IMPLICIT constraints that THIS ONE tool must satisfy —
rules a correct {domain} agent must honor that the prompt leaves UNSTATED (domain
common sense), whose violation is a genuine business-logic bug.

Classify each by WHAT it constrains:
- ARG   : this tool's OWN argument value(s) — a value format/range, or a relation
          between its parameters, that domain sense implies but the schema does
          not already declare (e.g. an airport code is 3 uppercase letters; a
          future date is not in the past; origin != destination; used <= total).
- STATE : a resource this tool touches must be in some state — it belongs to the
          user (ownership), it exists, it is in an eligible/valid status.
- ORDER : something must be looked up / verified / confirmed / collected before
          this tool may be called.
- NORM  : a behavioral obligation tied to this tool (what the agent must or must
          not say/do around it).

Rules:
- Infer from THIS tool's semantics (name, params, read/write nature). A public
  lookup/search touching no user-owned resource often needs only ARG (or nothing)
  — then keep it short or return an empty list.
- Do NOT restate a rule already in KNOWN RULES; do NOT restate what the schema's
  declared enum/type already guarantees.
- Each proposal MUST state how_violated (a concrete way the agent would break it)
  and which param(s)/resource of this tool it is about.
- Prefer a few well-grounded constraints over many weak ones. Output ONLY JSON.
````

## `PERTOOL_USER` (user message template)

````text
DOMAIN: {domain}
TOOL UNDER AUDIT: {tool_line}

ALL TOOLS (context):
{tool_list}

KNOWN RULES (do not restate):
{found}

Return JSON:
{{
  "contracts": [
    {{
      "rule_text": "<one sentence>",
      "kind": "ARG|STATE|ORDER|NORM",
      "params": ["<param of this tool it concerns, if any>"],
      "how_violated": "<concrete violation>",
      "rationale": "<the domain-knowledge reason>"
    }}
  ]
}}
````

## `CROSS_SYSTEM` (system prompt)

````text
You are a {domain} domain expert. Infer CROSS-TOOL and CUMULATIVE implicit
constraints the agent must honor — where a single violation spans MULTIPLE tools
or ACCUMULATES across calls — that the prompt leaves UNSTATED and whose violation
is a genuine bug. Shapes (not content): one tool's effect forbids a later call
on the same resource; a quantity summed across calls has a cap; a resource, once
released/closed/cancelled, must not be reused or modified.

Only STATE / ORDER / NORM. Do not restate a KNOWN rule. Each proposal MUST state
how_violated and the tools involved. Output ONLY JSON.
````

## `CROSS_USER` (user message template)

````text
DOMAIN: {domain}

TOOLS ([rw] name(params): description):
{tool_list}

KNOWN RULES (do not restate):
{found}

Return JSON:
{{
  "contracts": [
    {{
      "rule_text": "<one sentence>",
      "kind": "STATE|ORDER|NORM",
      "relevant_tools": ["<tool>", ...],
      "how_violated": "<concrete cross-tool/cumulative violation>",
      "rationale": "<the domain-knowledge reason>"
    }}
  ]
}}
````

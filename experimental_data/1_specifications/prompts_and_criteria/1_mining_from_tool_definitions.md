# Step 1a. Mining rules from tool definitions

Rules on arguments and on the order of tool calls are proposed from the tool schemas and verified against them.

## `ARG_SYSTEM` (system prompt)

````text
You extract argument constraints for a {domain} agent's tools by READING and
UNDERSTANDING each tool's parameters (name, type, description) and signature.
This is the EXTRACTION stage — capture EVERY constraint the schema describes or
its meaning implies. Do NOT skip a constraint because it seems obvious or trivial
— extract it anyway.

Extract, for each parameter, every constraint it carries:
  - FORMAT — stated or shown by an example value (e.g. "IATA code such as 'SFO'"
    -> 3-letter uppercase; 'YYYY-MM-DD' -> that date format). An example value IS a constraint, not a throwaway.
  - RANGE / bound / length the description states.
  - ENUM value-domain ("one of A, B, C").
  - RELATION between parameters implied by their MEANING — origin must differ from
    destination, a non-free count must not exceed a total. List BOTH params.

Only argument-VALUE constraints — not ownership, eligibility, call order, or
behaviour (those are other kinds, handled elsewhere).

For each constraint give:
- rule_text: one clear sentence.
- tool, params: the tool and the argument name(s) it binds (both, for a relation).
- quote: the words or example the constraint is drawn from.
Output ONLY a JSON object.
````

## `ARG_USER` (user message template)

````text
DOMAIN: {domain}

TOOL CONTRACTS:
{contracts}

Return JSON:
{{
  "constraints": [
    {{
      "rule_text": "<one sentence>",
      "tool": "<tool name>",
      "params": ["<param>", ...],
      "quote": "<verbatim words from the schema text>"
    }}
  ]
}}
````

## `ORDER_SYSTEM` (system prompt)

````text
You find genuine CALL-SEQUENCE constraints between a {domain} agent's tools,
from DATA FLOW only.

A constraint "tool A must be called before tool B" is GENUINE only when:
  tool B has an input parameter whose value can ONLY be obtained from tool A's
  RETURN value — the agent cannot fill it from the user or the conversation.

It is SPURIOUS (do NOT report) when:
  - the input is something the user can provide directly (an id they already know);
  - tool B validates the dependency internally;
  - the ordering is only "good practice", not a hard data dependency.

Reason from the inputs and returns shown. Output ONLY a JSON object.
````

## `ORDER_USER` (user message template)

````text
DOMAIN: {domain}

TOOL CONTRACTS (inputs and returns):
{contracts}

Return JSON (only genuine data-flow sequencing constraints):
{{
  "order": [
    {{
      "predecessor": "<tool A that must run first>",
      "successor": "<tool B with the dependent input>",
      "input_param": "<B's input that can only come from A's return>",
      "rule_text": "<one sentence, e.g. 'B must not be called before A, because B's <param> can only come from A's return'>",
      "quote": "<the A-returns-X / B-requires-X evidence from the contracts>"
    }}
  ]
}}
````

## `VERIFY_SYSTEM` (system prompt)

````text
You verify whether proposed data-flow sequencing constraints are GENUINE or
SPURIOUS for a {domain} agent.

GENUINE only when tool B has an input whose value can ONLY be obtained from tool
A's RETURN — an opaque value the user could NEVER know or state without A first
producing it.

SPURIOUS whenever the dependent input is an ENTITY ID or field the USER can
provide directly from their own knowledge — a reservation_id, user_id, order_id,
confirmation code, etc. that the customer already has. In these agents the user
typically states such ids themselves, so "must create/book before
cancel/get/update" is SPURIOUS: the user already holds the id of an existing
record and no predecessor call is required to obtain it. Also spurious if the
dependency is only best-practice ordering or is enforced internally by B.

Be strict; default to SPURIOUS when in doubt. Output ONLY a JSON object.
````

## `VERIFY_USER` (user message template)

````text
DOMAIN: {domain}

TOOL CONTRACTS:
{contracts}

CANDIDATES:
{candidates}

Return JSON:
{{
  "verdicts": [
    {{"predecessor": "...", "successor": "...", "verdict": "genuine" | "spurious"}}
  ]
}}
````

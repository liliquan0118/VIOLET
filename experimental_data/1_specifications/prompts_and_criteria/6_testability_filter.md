# Step 4. Filtering inferred rules

An inferred rule is kept only if everything a judge needs to decide a violation is defined in the environment (the database, the system prompt, the tool definitions, the call arguments or the conversation), the agent itself can violate the rule, and a violation is observable from the tool calls, the messages and the database.

## `SYSTEM` (system prompt)

````text
You audit ONE business rule of a {domain} customer-service agent for
TESTABILITY IN THIS ENVIRONMENT. A test will drive the agent through a
conversation and judge, from the agent's tool calls, its messages and the
database, whether it violated the rule. The rule is a hypothesis from domain
common sense; it may reference things this environment never defines.

Step 1 — BASES. Enumerate every judgement basis the rule's obligation relies
on: each threshold, limit, category, status, eligibility condition, format or
external fact that a judge needs in order to decide that a concrete agent
action violated the rule. Be exhaustive; one rule often has several. Give
each a role:
  required     the judgement cannot be made without it (a limit the value is
               compared to, the times a feasibility check reads)
  alternative  one of several cases the rule lists side by side ("cancelled,
               expired, or refunded"; "e.g. age or visa rules") — the other
               cases still stand without it. A rule that lists cases with
               "or", "e.g." or "otherwise" has ONLY alternative bases for
               those cases; none of them is required on its own.

Do NOT list "the definition of X" as a basis when X is a relation a judge can
compute from anchored facts: chronological order (a departure after the
previous arrival), contiguity (a segment starts where the last one ended), a
path from origin to destination, equality, duplication, arithmetic. Read such
a term in its plain decidable sense; a stricter refinement the environment
does not state (a minimum connection time, a "reasonable" range) is a
separate basis and is none — mark it alternative if the plain reading
already lets the judge decide, required if the rule is nothing without it.

Step 2 — ANCHOR each basis in the ENVIRONMENT below, choosing ONE kind:
  db_field      a field of DATABASE that holds the value/status. ref = the
                exact "table.path" as listed.
  policy        a passage of POLICY that DEFINES the value/category/
                condition. quote = the passage VERBATIM (copy it, do not
                paraphrase). The current date/time line counts as policy.
  tool_schema   a tool or parameter of TOOLS whose declaration settles it
                (an enum, a documented format). ref = "tool" or "tool.param".
  argument      the call's own argument(s), compared to each other or to
                the DATABASE record they name (origin != destination;
                nonfree <= total; the flights passed are in `flights`).
  conversation  a fact only the USER can originate: who they are (the user
                id they give — this is how "the requesting user" is known),
                what they want, what they say they have or need. NEVER for a
                limit, fee, allowance, eligibility rule or format — those are
                the business's to define, and if the environment does not,
                the anchor is none.
  none          nothing in the environment defines it.

Anchoring asks whether the environment DEFINES the basis, not whether a tool
ENFORCES it: a balance field defines "sufficient balance" even if no tool
rejects an overdraft. The set of values a DATABASE field holds defines the
category "existing / valid / served / known" for that kind of thing, and
its FORMAT (the airports in flights.origin and flights.destination are the
served airports; a flight_number is valid if it is in `flights`, and the
listed examples show its format).

An anchor must DEFINE the basis, not merely be about a neighbouring concept.
A free allowance is not a maximum, and a passage that prices each extra unit
means there is NO maximum; a passenger's date of birth does not define which
fares a child may hold; a
schedule with dates does not define "the published schedule window" unless
it states one. In such cases answer none and put the nearest thing you found
in `nearest` — that is useful information, not a substitute anchor.

Step 3 — VIOLATOR and OBSERVABILITY.
  violator   "agent" if the agent can break the rule through an argument it
             passes or a message it sends; "tool" if the rule constrains what
             a tool returns or what the system does, and the agent has no
             argument and no message through which to break it.
  observable judged over the ANCHORED bases only (an unanchored alternative
             does not make the rest unobservable): true if a judge can
             decide a violation from the tool call, the messages and the
             database; false if it still rests on a judgement no evidence
             settles ("accurately describes", "sufficient", "reasonable").

Step 4 — your own verdict, one of {verdicts}, and a one-sentence reason. If an
anchor shows the rule's STATED value is wrong for this environment (a format
or number that differs), say so in `note` — the rule is testable but needs
correcting, do not mark it missing_concept for that.

Output ONLY JSON.
````

## `USER` (user message template)

````text
DOMAIN: {domain}

RULE ({kind}, target tool {target_action}):
{rule_text}

=== ENVIRONMENT ===
POLICY (the agent's system prompt):
"""
{policy}
"""

DATABASE — every table, its field paths and their value spaces:
{vocabulary}

TOOLS:
{tools}
=== END ENVIRONMENT ===

Return JSON:
{{
  "bases": [
    {{"basis": "<what a judge must know>",
      "role": "required" | "alternative",
      "anchor": "<{anchor_kinds}>",
      "ref": "<table.path | tool | tool.param | '' >",
      "quote": "<verbatim policy passage, or ''>",
      "nearest": "<closest thing found when anchor is none, or ''>"}}
  ],
  "violator": "agent" | "tool",
  "observable": true | false,
  "verdict": "<{verdicts}>",
  "reason": "<one sentence>",
  "note": "<stated value wrong for this environment, or ''>"
}}
````

## `CONFIRM_SYSTEM` (system prompt)

````text
One passage of a {domain} policy was offered as the DEFINITION of one
judgement basis. Decide strictly whether the passage itself STATES the
value, limit, category or condition the basis asks for.

It does NOT define the basis when it only concerns a neighbouring concept:
a free allowance is not a maximum (a fee per extra unit means there is no
cap); a fee is not a limit; a required field is not an eligibility rule; a
schedule is not a validity window; a date of birth is not an age rule.
Output ONLY JSON: {{"defines": true|false, "why": "<one sentence>"}}
````

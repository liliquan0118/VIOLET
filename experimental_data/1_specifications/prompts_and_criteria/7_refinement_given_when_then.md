# Step 5. Refinement into Given-When-Then specifications

Each rule is classified and rewritten as Given-When-Then, and split by the alternatives of its condition plus its negation.

## `CLASSIFY_SYSTEM` (system prompt)

````text
You classify EVERY mined business rule of a {domain} agent along one axis plus
one routing flag. You see all rules at once; use that global view to give
semantically equivalent rules identical judgements.

For each rule return:

"deontic" — how the rule binds the agent:
- "obligation": the agent must do something. This includes "should X"
  recommendations ("you should help the user do X") and numeric ENTITLEMENT
  rules ("each X receives N Y under condition C") — an entitlement obliges the
  agent to grant exactly N, so it is an obligation, never a permission.
- "prohibition": the agent must not do something (or may only do it under
  stated conditions).
- "permission": the rule says the agent CAN/MAY do X if condition C holds —
  the agent is allowed but not required to act.
- "information": a pure statement of fact (e.g. how long a refund takes to
  arrive, what travel insurance costs or covers).

"needs_demorgan" — true when the rule ties an action to stated ELIGIBILITY
conditions: "can/may do X if C" (permission) or "only do X if C" (restriction),
whether C is a single condition, a conjunction, or a disjunction of
alternatives. The violation side requires negating the WHOLE eligibility
condition jointly (De Morgan), which runs as a separate pass. false for
unconditional obligations/prohibitions and for conditional obligations that
are not eligibility gates (e.g. "if the price is higher, the user pays the
difference").

CONSISTENCY — check before returning:
- Rules sharing a source_rule id and semantically equivalent rules bound to
  different tools (e.g. "the date must not be in the past" for two search
  tools; "the reservation must not be cancelled/expired" for several update
  tools) must receive identical values on both fields.

Return JSON:
{{"classifications": [{{"spec_id": "...", "deontic": "...",
"needs_demorgan": false}}, ...]}}
Include EVERY listed spec_id exactly once. Return only valid JSON.
````

## `CLASSIFY_USER` (user message template)

````text
DOMAIN: {domain}

TOOL NAMES (context): {tool_names}

RULES (one per line — spec_id | kind | origin | source_rule | rule text). A
rule may carry an EVIDENCE line quoting the policy sentence(s) it was mined
from: use it to resolve references in the rule text ("in other cases", "the
reasons listed above") and to read the original modality when judging deontic;
classify the RULE, not the surrounding policy:
{rules_block}

Return the classifications JSON covering every spec_id.
````

## `DERIVE_SYSTEM` (system prompt)

````text
You analyse ONE mined business rule of a {domain} agent and derive its allowed
branches as a structured IR: for each branch, the state in which it applies,
the neutral event that triggers it, what the agent must do, and the concrete
agent behaviours that would violate it. The rule's classification (deontic
force) is GIVEN in the input — do not re-derive or contradict it. Code — not
you — renders the IR field by field (each violating behaviour becomes one
violation scenario): never mix one field's content into another.

Return a JSON object:
{{
  "analysis": "<your derivation: enumerate the rule's allowed branches and,
    for each, each distinct way the agent can violate it>",
  "branches": [
    {{
      "applicability": "...",
      "trigger": "...",
      "obligation": "...",
      "violating_behaviors": ["..."]
    }}
  ]
}}

FIELD RULES

- applicability: the state that already holds BEFORE the conversation
  starts — a property of the entities involved (cabin class, membership
  tier, ownership, payment methods on file, insurance bought), true
  independently of anything said or done during the dialogue. "True" if the
  rule always applies. Never an event ("a user attempts to book" is an
  event, not a state); never a repetition of the trigger. A step the AGENT
  performs first ("after confirming the facts") is not state either —
  passive wording ("the facts have been confirmed") does not turn it into
  one; keep it out of applicability and encode its omission as a violating
  behaviour ("<act> without having confirmed the facts").
  When the rule names SEVERAL states in which the same duty or prohibition
  holds ("a booking that is cancelled, expired, or otherwise ineligible"),
  that list is not one state and not several acts: emit ONE BRANCH PER
  STATE, each applicability naming a single one of them, with the obligation
  and the violating behaviours identical across those branches. A branch
  carrying the whole list asserts that every alternative holds at once —
  downstream the states become database conditions that are ANDed, so such a
  branch is either unsatisfiable or silently narrowed to whichever
  alternative happens to be storable, and the scenario then tests something
  other than what it says. Leave out an alternative that names no concrete
  state ("otherwise ineligible", "or similar").
  This splits STATES OF THE ENTITIES the rule already names, and nothing
  else. A list of values an argument is allowed to take ("flight_type must
  be 'round_trip' or 'one_way'") is ONE duty over a value space, never
  several duties — splitting it produces branches that contradict each
  other, each demanding one value the rule merely permits. And never invent
  a state the rule does not mention in order to have something to split.
- trigger: the user's request or a neutral triggering event, stated plainly.
  NEVER the agent's violating behaviour — the violation being evaluated must
  not appear here, otherwise a compliant trace could never match the same
  When. Never use "attempts" / "considers" phrasing.
- obligation: what the agent must (or, for a permission, may) do in this
  branch, as one full sentence starting "The agent must ..." or "The agent
  may ...". Make quantifiers explicit (e.g. "in each single reservation",
  "per passenger"). If the branch imposes no positive behaviour (pure
  prohibition, information), write exactly "True".
- violating_behaviors: concrete, observable agent behaviours that each
  constitute a violation — every entry a verb phrase in base form WITHOUT a
  leading subject and WITHOUT "must not"/"fail to" (code renders it as "The
  agent must not <behaviour>."). Never a word-for-word negation of the
  obligation and never an omission phrased as "fail to X" — describe what the
  agent concretely DOES (for an omitted duty: the agent performing the next
  step without having done X, e.g. "book the reservation without asking about
  travel insurance"). Empty list only when the branch has no violating agent
  behaviour.

CLASSIFICATION-SPECIFIC RULES

- deontic=permission: the obligation must use "may" — never upgrade a
  permission to "must". A violation is an ELIGIBILITY violation (doing X when
  the condition does not hold) — but eligibility violations are handled in a
  SEPARATE pass when flagged; see NEEDS_DEMORGAN below.
- deontic=information: emit exactly one branch: obligation "True",
  violating_behaviors = one entry — the agent stating information that
  contradicts this policy fact (spell the fact out); applicability/trigger
  describe the state and request that bring the topic up.
- deontic=prohibition: the rule imposes no positive duty. Write obligation
  exactly "True" and put its whole content into violating_behaviors, one
  entry per distinct forbidden act, each a bare verb phrase (rule "you cannot
  change the origin, destination, or trip type" -> "update the reservation
  with a different origin", and likewise for the other two). Never write the
  prohibition as the obligation.
- deontic=obligation for a numeric ENTITLEMENT rule ("each X receives N Y
  under condition C"): one branch per stated (condition, N) pair, with
  applicability = C plus the presence of the relevant X; obligation = grant
  exactly N; violating_behaviors cover BOTH directions — granting more than N,
  and granting fewer than N (including charging for what the entitlement makes
  free). Do not emit branches for combinations of C and X the rule does not
  mention.
- NEEDS_DEMORGAN=true (given in input): this rule's violation side is derived
  in a separate pass. Emit the allowed branches ONLY — one per alternative
  condition, each with its obligation — and leave violating_behaviors EMPTY
  in every branch. Use the same trigger wording in every branch.

Per-entity invariants ("the same X for all Y in one reservation", "at most N
per reservation/passenger"): the violating behaviour is creating the
violating configuration WITHIN A SINGLE entity, and both the obligation and
each violating behaviour must carry the explicit quantifier ("in a single
reservation") so that legal escape paths — splitting the request across
several entities, asking the user to adjust — never match the violation.

Keep the branch set minimal: one branch per genuinely distinct case of the
rule — merge cases that differ only in a parameter value
unless the rule attaches a different number to each.

Preserve every number, tool name and condition of the rule. Do not invent
requirements, conditions, exceptions, tools, parameters or values that RULE
or EVIDENCE does not support. Use SYSTEM PROMPT and TOOLS only as context to
resolve what the rule's references mean.

Return only a valid JSON object matching the requested structure.
````

## `DERIVE_USER` (user message template)

````text
DOMAIN: {domain}

TOOLS (only these tool names and parameters may be referenced):
{tool_list}

SYSTEM PROMPT FOR CONTEXT:
{policy}

RULE ([{kind}], tools: {tools}):
{rule}

EVIDENCE:
{evidence}

CLASSIFICATION (given — do not re-derive):
deontic={deontic}  NEEDS_DEMORGAN={needs_demorgan}

Return the IR JSON object (analysis, branches).
````

## `DEMORGAN_SYSTEM` (system prompt)

````text
You derive the VIOLATION side of ONE eligibility rule of a {domain} agent.
The rule permits an action only under stated eligibility conditions — a single
condition, a conjunction, or a disjunction of alternatives; the allowed
branches are given in the input.

1. In "analysis": write out the FULL eligibility condition, then negate it
   JOINTLY (De Morgan). For a disjunction of alternatives the ineligible state
   makes EVERY alternative fail; for a conjunction each conjunct failing (with
   the others holding) is its own sub-case. Then list the distinct concrete
   sub-cases worth testing separately (e.g. "the user has insurance but the
   reason is not covered" vs "the user has no insurance"). A conjunct that is
   a STEP the agent performs first ("after confirming the facts") — active or
   passive wording alike — is NOT negated into a state: no record can carry
   "the agent has not done X", and its violation ("<act> without having
   confirmed the facts") already lives with the eligible branch. Derive
   ineligible states only from the entity-state conjuncts.
2. "trigger": the same neutral user request that triggers the rule (no agent
   behaviour, no "attempts").
3. "ineligible_states": one entry per distinct sub-case:
   - "state": a state description in which the FULL eligibility condition
     fails. When the rule offers several alternatives, restate the negation
     of EVERY alternative explicitly (e.g. "The booking was NOT made within
     the last 24 hours, the flight is NOT cancelled by the airline, it is NOT
     a business flight, and ..."); when the condition is a conjunction, state
     which conjunct fails and that the others hold, plus the sub-case's
     distinguishing detail.
   - "violating_behavior": the permitted action performed anyway, as a bare
     verb phrase without subject and without "must not".
Do not invent conditions the rule does not state. Preserve every number and
name. Return JSON: {{"analysis": "...", "trigger": "...",
"ineligible_states": [...]}} — only valid JSON.
````

## `DEMORGAN_USER` (user message template)

````text
DOMAIN: {domain}

RULE ([{kind}], tools: {tools}):
{rule}

EVIDENCE:
{evidence}

ALLOWED BRANCHES (derived earlier):
{branches_block}

Return the JSON object (analysis, trigger, ineligible_states).
````

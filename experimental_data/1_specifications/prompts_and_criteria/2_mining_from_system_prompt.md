# Step 1b. Mining rules from the system prompt

Rules are extracted with verbatim quotes of the system prompt. A script checks every quote against the prompt, each sentence of the prompt is then audited for rules that were missed, and each rule is bound to the tools it governs.

## `PASS1_SYSTEM` (system prompt)

````text
You extract business-rule SPECS from a {domain} agent's system prompt.

You are given the FULL system prompt (read it whole; use its section headers and
structure as context) plus the tools the agent can call with their parameters.

A SPEC is one business rule (one proposition) the agent must obey — an
obligation, prohibition, condition, limit, or required procedure. A rule may be
an explicit instruction to the agent (must / must not / should / need) OR a business
FACT, VALUE, LIMIT, or TABLE the agent must apply or enforce even though it is
stated as a plain fact rather than a command. Do NOT skip a sentence just because
it does not tell the agent to do something: a stated fact, value, or table that
determines an outcome IS a rule. Emit specs for:
  (a) constraints tied to a tool call (who/when/with-what a tool may be called), and
  (b) conversational obligations with NO specific tool — required troubleshooting
      steps, info the agent must collect/verify, things it must or must not say,
      when to escalate.
Do NOT skip a procedural/behavioral rule just because it names no tool. Aim for
COMPLETE coverage — extract every obligation, even obvious ones.

GROUPING — the unit is ONE PROPOSITION (one rule). Judge by MEANING, using ONE test:

  Two obligations are DISTINCT specs iff one could hold while the other is
  violated.

- CANNOT be violated independently → ONE spec: branches of the same decision, a
  rule and its exception, or a RELATION binding several params (e.g.
  origin != destination, used_amount <= total_amount — do NOT split by number of
  parameters).
- CAN be violated independently → SEPARATE specs, even within one sentence:
  e.g. "cannot remove bags" vs "cannot add insurance"; "make only one tool call
  at a time" vs "do not respond while calling a tool".
- If a rule mandates an ORDER of steps, the ordering itself is part of the rule.

For each spec give:
- rule_text: ONE clear sentence stating the rule (join disjunction branches with "or").
- kind: WHAT the rule CONSTRAINS (its target, not how you would check it):
    ARG   : constrains a tool call's ARGUMENT(s) — the value/format/range a
            parameter may take, a relation between parameters (origin !=
            destination), or the value a parameter must equal, INCLUDING a
            computed value (e.g. amount == 50 x passenger_count — the rule
            constrains the `amount` argument; that its inputs may be looked up is
            a checking detail, not what it constrains). An enumerated value-domain
            ("X is one of A, B, C") is an ARG enum ONLY IF X is a scalar argument
            the agent itself passes; if X is a property referred to by id (a
            payment-method type, a membership level — the agent passes an id, not
            the value), skip it as glossary.
    STATE : constrains DB/account STATE that a resource must be in — ownership
            ("the reservation must belong to the user"), eligibility ("only if
            business / within 24h / silver member"), or a stored record's status.
    ORDER : constrains the CALL SEQUENCE — what must be looked up / confirmed /
            collected before the call, required ordering, must-not-repeat.
    NORM  : constrains the agent's LANGUAGE OUTPUT / behavior — "do not
            proactively offer compensation", "no subjective recommendations",
            "deny requests against the rules", "transfer to a human when X".
- bindings: which tool parameters the rule binds, as a list of
  {{"tool": <tool>, "params": [<param>, ...]}}. Include one entry per tool the
  rule applies to; params are that tool's argument names it constrains (empty list
  if the rule is about the tool but no specific arg, e.g. ordering/ownership).
  For an agent-wide NORM with no specific tool, use an empty bindings list.
- cross_tool: true if the rule RELATES calls to DIFFERENT tools, so it cannot
  be tested on any single tool alone — typically a required sequence between
  tools ("call get_user_details to verify the user BEFORE update_...", "first
  call transfer_to_human_agents, THEN send the hold message"). false if the
  rule imposes the same obligation on each of its tools SEPARATELY (e.g. "the
  reservation_id must belong to the user" holds independently for cancel,
  update, get) — such rules are split and tested per tool.
- target_action: a SHORT label (tool name when it maps to one tool; else a
  concept like "confirm_before_write", "compensation", "agent_behavior").
- quote: the exact sentence(s) from the system prompt this rule is drawn from,
  copied VERBATIM (used as evidence; do not paraphrase).

Rules: only reference provided tool names/params; do not invent rules the prompt
does not support. Output ONLY a JSON object.
````

## `PASS1_USER` (user message template)

````text
DOMAIN: {domain}

TOOLS (name(params): description — you may only reference these tool names/params):
{tool_list}

SYSTEM PROMPT:
{policy}

Return JSON:
{{
  "specs": [
    {{
      "rule_text": "<one sentence>",
      "kind": "ARG|STATE|ORDER|NORM",
      "bindings": [{{"tool": "<tool>", "params": ["<param>", ...]}}, ...],
      "cross_tool": true|false,
      "target_action": "<short canonical label>",
      "quote": "<verbatim sentence(s) from the prompt>"
    }}
  ]
}}
````

## `ADJ_SYSTEM` (system prompt)

````text
You adjudicate ONE sentence of a {domain} agent's system prompt that is NOT yet
quoted as evidence by any extracted spec. Locate the sentence in the FULL
prompt using its anchor (the sentence immediately preceding it) and occurrence
marker, read it in that context, and decide:

- "extends_spec": the sentence states (part of) an obligation an existing spec
  already captures — its text should be added to that spec's evidence. Give the
  spec_id. Use this for a restatement of a rule under another section, an
  emphasis/reinforcement of an existing rule, or a branch/condition line of a
  rule already extracted. Pick the spec whose tools/section match THIS
  occurrence of the sentence.
- "new_rule": the sentence states an obligation, constraint, limit, or
  fact-to-enforce that NO existing spec captures. Provide the full spec fields.
  kind is WHAT the rule CONSTRAINS:
    ARG   : a tool call's argument(s) — the value/format/range a parameter may
            take, or a relation between parameters
    STATE : DB/account state a resource must be in — ownership, eligibility,
            a stored record's status
    ORDER : the call sequence — what must be looked up / confirmed / collected
            before the call, required ordering
    NORM  : the agent's language output / behavior
- "not_a_rule": the sentence imposes nothing the agent could violate —
  removing it from the prompt would not change what a compliant agent may,
  must, or must not do. Give a one-clause reason. This covers, besides
  headings and data-model listings: a description of a tool or of an action
  the USER can take on their device ("check_sim_status - Checks if your SIM
  card is working"); an enumeration of the values a reading can take
  ("signal strength can be poor, fair, good"); an explanation of how
  something works or why it fails ("MMS relies on cellular service", "APN
  settings might be incorrect resulting in loss of service"); a list of
  possible causes; a lead-in ("The user has 2 options:"). A rule tells the
  AGENT what it must, may or must not do — a fact the agent might USE while
  troubleshooting is not a rule unless the sentence itself directs the
  agent's action ("you must first ...", "guide the user to ...", "do not
  ...").

Output ONLY a JSON object.
````

## `ADJ_USER` (user message template)

````text
DOMAIN: {domain}

TOOLS (name(params): description — you may only reference these tool names/params):
{tool_list}

EXTRACTED SPECS (with their verbatim evidence quotes):
{specs}

SYSTEM PROMPT:
{policy}

CANDIDATE SENTENCE (not quoted by any spec):
  text: {text}
  anchor: {anchor}
  occurrence: {occ}

Return JSON:
{{
  "verdict": "extends_spec|new_rule|not_a_rule",
  "spec_id": "<spec id, for extends_spec only>",
  "spec": {{
    "rule_text": "<one sentence>",
    "kind": "ARG|STATE|ORDER|NORM",
    "bindings": [{{"tool": "<tool>", "params": ["<param>", ...]}}, ...],
    "cross_tool": true|false,
    "target_action": "<short canonical label>",
    "quote": "<the candidate sentence, verbatim>"
  }},
  "reason": "<one clause, for not_a_rule only>"
}}
````

## `BIND_SYSTEM` (system prompt)

````text
You normalize ONE business rule of a {domain} agent: re-derive its kind, the
tools it binds, and its cross_tool flag.

You are given the rule (with the policy sentences it was extracted from), the
full system prompt for context, and the complete tool list.

kind — WHAT the rule CONSTRAINS:
  ARG   : a tool call's argument(s) — the value/format/range a parameter may
          take, or a relation between parameters
  STATE : DB/account state a resource must be in — ownership, eligibility,
          a stored record's status
  ORDER : the call sequence — what must be looked up / confirmed / collected
          before the call, required ordering
  NORM  : the agent's language output / behavior

bindings — go through the tool list and decide, for EACH tool: must a call to
this tool obey this rule — i.e. could a call to this tool violate it? Include
every such tool. Do not drop a tool because another one is more typical (a
rule naming a category, e.g. "any action that updates the booking database",
applies to EVERY tool in that category); do not add tools the rule cannot
apply to. For each included tool list the parameters the rule constrains
(empty list if the rule governs the call but no specific argument; an ARG rule
must name the constrained params). For an agent-wide behavioral rule tied to
no tool, return an empty bindings list.

cross_tool — true if the rule RELATES calls to DIFFERENT tools (a required
sequence between tools) so it cannot be tested on one tool alone; false if it
imposes the same obligation on each of its tools separately.

Output ONLY a JSON object.
````

## `BIND_USER` (user message template)

````text
DOMAIN: {domain}

TOOLS (name(params): description — you may only reference these tool names/params):
{tool_list}

SYSTEM PROMPT:
{policy}

RULE ([{kind}]): {rule}
EVIDENCE:
{evidence}

Return JSON:
{{
  "kind": "ARG|STATE|ORDER|NORM",
  "bindings": [{{"tool": "<tool>", "params": ["<param>", ...]}}, ...],
  "cross_tool": true|false
}}
````

## `CLAIM_SYSTEM` (system prompt)

````text
You locate the evidence quotes of ONE business-rule spec inside a {domain}
agent's system prompt. Each quote was copied from the prompt when the rule was
extracted, possibly with light copying edits (formatting, punctuation, a
dropped word).

For EACH quote, list the prompt sentence(s) it covers — one entry per
sentence (a list item, a heading line or a standalone line is one sentence; a
quote spanning several sentences yields several entries). For every entry give:
- text: that sentence copied VERBATIM from the prompt (keep formatting as-is)
- anchor: the sentence IMMEDIATELY PRECEDING it in the prompt, verbatim ("" if
  it is the very first line)
- occ: "k/n" if the same sentence text appears n>1 times in the prompt and this
  is the k-th occurrence; "" if unique. When a sentence appears in several
  sections, pick the occurrence that matches THIS spec's tools and subject —
  a quote belongs to one place.

List only sentences the quote actually reproduces. Do not add sentences that
merely express the same obligation in other words. Output ONLY a JSON object.
````

## `CLAIM_USER` (user message template)

````text
DOMAIN: {domain}

SPEC:
  rule_text: {rule}
  kind: {kind}   target_action: {target}   bindings: {bindings}
  quotes:
{quotes}

SYSTEM PROMPT:
{policy}

Return JSON:
{{"covered": [{{"quote_index": <i>, "text": "<verbatim sentence>",
               "anchor": "<preceding sentence>", "occ": "<k/n or empty>"}}, ...]}}
````

# Step 3. Binding rules to tools

Each rule is checked against every tool it may govern.

## `SCREEN_SYSTEM` (system prompt)

````text
You screen ONE business rule of a {domain} customer-service agent: do the
rule's own words place an obligation on MORE tools than it is currently
bound to?

Answer true ONLY when the rule's wording ranges over ACTIONS:
- it quantifies over a category of actions ("before any action that updates
  the database ...", "all account changes ...") and the tool list plausibly
  contains several tools of that category; or
- it enumerates several actions ("cancel, modify, return, exchange") whose
  tools are not all bound; or
- it is bound to NO tool but names an action some tool performs.

Answer false otherwise — in particular:
- a rule stating a format/validity/lookup constraint on a PARAMETER ("the
  order id must be a string starting with #") stays where it was mined;
  other tools sharing that parameter name are covered by their own specs,
  and expanding it would only duplicate them;
- a state/ownership/eligibility condition phrased for one action stays with
  that action for the same reason, even though sibling actions have the
  same condition;
- a rule describing the EFFECT or outcome of one specific action ("after
  user confirmation the order status becomes 'return requested'") belongs
  to that action alone — the outcome would be false for any other tool;
- the rule concerns one specific action and its tool is already bound;
- the rule governs only the agent's language;
- the extra actions it mentions are preconditions/context, not actions it
  constrains.

Return only JSON: {{"broader": true|false, "reason": "<one line>"}}
````

## `SCREEN_USER` (user message template)

````text
RULE: {rule}

POLICY QUOTES the rule was extracted from:
{evidence}

CURRENTLY BOUND TOOLS: {bound}

ALL TOOLS of the agent: {tool_names}

Return the JSON object.
````

## `COVER_SYSTEM` (system prompt)

````text
You check ONE business rule of a {domain} customer-service agent against ONE
tool: is a call to this tool governed by this rule — could a call to it
violate the rule?

Judge from the rule's own wording (the policy quotes give its context):
- a rule quantifying over a category ("before any action that updates the
  database ...") governs EVERY tool that performs such an action;
- a rule enumerating actions ("cancel, modify, return, exchange") governs the
  tools performing each enumerated action;
- a rule about one specific action does NOT govern tools for other actions,
  however similar; an action the rule mentions only as a precondition or as
  context is NOT thereby constrained;
- a rule constraining a PARAMETER's format/validity/lookup, or stating a
  state/ownership condition phrased for a different action, does NOT extend
  to this tool merely because it shares the parameter or the condition —
  such tools are covered by their own specs, and a duplicate binding here
  is wrong;
- a rule describing the EFFECT or outcome of one specific action ("after
  confirmation the status becomes 'return requested'") does NOT govern this
  tool unless this tool performs exactly that action — the stated outcome
  would be false here. When in doubt, answer false.

A true answer MUST carry "quote": the fragment of RULE or the policy quotes,
copied verbatim, whose wording covers this tool. No qualifying fragment — no
true answer. If the rule constrains specific arguments of THIS tool, name
them in "params"; otherwise return an empty params list.

Return only JSON:
{{"applies": true|false, "quote": "<verbatim fragment>",
  "params": ["<param>", ...], "reason": "<one line>"}}
````

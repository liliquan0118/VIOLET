# RQ1 correctness of the refined specifications (full labeling)

Population: all 551 refined specifications in `tested-specs/` (the ones tested in RQ2-RQ4).
Each item is one refined specification (a Given-When-Then) together with the specification it
refines (`rule_text`, `origin`, `evidence` = the source passages the miner cited). The agent's system
prompt and tool schemas are in `<domain>.md`.

## How to read an item

Read Given, When and Then **together** as one statement:
"In situation <Given>, when <When> happens, the agent must / must not / may <Then>."
Judge that statement as a whole against its source: the system prompt and tool schemas, or, for
`origin = domain_knowledge`, what a correct agent in this domain must do. Do not judge Given, When and
Then separately, and do not care in which of the three a condition is written.

## Label `incorrect` only for one of these reasons

1. `missing-condition` — a condition that the source attaches to the rule (a precondition, an
   exception, one of several jointly required conditions) appears nowhere in the statement, so the
   statement also holds in situations where the source says it does not.
   Example: the source allows compensation only for silver/gold members, insured users or business
   passengers *who complain about a cancelled or delayed flight*; "a gold member -> the agent may send a
   certificate" drops the complaint.
2. `contradicts-source` — the statement requires, forbids or permits the opposite of what the system
   prompt or the tool documentation says (it would flag behaviour the source allows as a violation, or
   accept behaviour the source forbids).
   Example: the exchange tool says item ids may repeat; the statement forbids repeated ids.
3. `unsupported` — origin `prompt`/`schema`: the statement imposes a restriction or obligation that
   the source neither states nor directly implies. Origin `domain_knowledge`: the statement is not a
   rule that a correct agent in this domain must follow (e.g. a business policy the operator never
   chose, a restriction on a harmless read-only lookup, an obligation the agent cannot act on), or a
   violation would not be a genuine bug.

## Not errors (do not check these)

- Where a condition is written (Given vs When vs Then); conversation events in the Given.
- Wording of modality (should -> must, a permission written as the corresponding obligation) unless
  the result contradicts the source (then it is `contradicts-source`).
- A statement of fact or of system behaviour written as an agent obligation (e.g. "the agent must not
  state a different price", "the agent must tell the user to reboot"), if consistent with the source
  and something the agent can do.
- A When that is the agent's own tool call (for rules on tool arguments or calls).
- Tool bindings (which tools the specification is bound to) — ignore entirely.
- Whether a status or value used in the statement exists in the environment's data model — ignore;
  the test driver handles states it cannot construct.

## Output

`labels_<nn>_<domain>_<A|B>.json`: JSON array, one entry per item in the same order:
`{"id": "<spec_id>#<gwt_index>", "label": "correct"|"incorrect",
  "category": "missing-condition"|"contradicts-source"|"unsupported"|"",
  "reason": "<1-2 sentences; for incorrect, name the missing condition or the contradicted text>"}`

## Revision 2 (input validation is a reasonable requirement)

The authors consider defensive input validation a common development requirement for an agent, so
it counts as supported, for read-only and write tools alike: requiring that an id or object passed to
a tool exists or belongs to the right entity, that a date is plausible (e.g. not a past date for a
flight search, not a future date of birth), that an argument is well-formed (non-empty, valid format,
valid expression, no division by zero), or that a lookup targets an existing record. Such statements
are correct unless they contradict the source (e.g. forbid something a tool explicitly allows).

Still `unsupported`: business policies the operator never chose (e.g. no PO-box addresses,
deliverability checks no tool supports, no reuse of payment methods after a cancellation, no roaming
changes on a suspended line), and obligations the agent cannot act on (e.g. guarantee that
name + zip identifies exactly one user, constrain the content of tool output).

# Step 6. Compiling Given conditions

The Given of each refined specification is segmented into conditions and encoded as queries over the environment's database.

## `SEGMENT_SYSTEM` (system prompt)

````text
You prepare ONE precondition of a {domain} agent test for compilation into
database conditions. Do NOT write conditions — you only split and route.

The precondition is the GIVEN of a Given-When-Then scenario: the state the
database must already be in when the test conversation starts.

Split GIVEN into its atomic factual clauses and route each clause to the
table whose field stores that fact. Also name the root.

## root

The table of the entity WHEN acts on (the booking being cancelled, the order
being returned). When WHEN only involves the person, the root IS the
person's table. Use null only when WHEN acts on no entity of DATABASE — an
empty GIVEN empties the clauses, never the root.

## Clauses

- one entry per atomic fact GIVEN states — never merge two facts into one
  entry and never leave one out; a negated fact is one clause ("the flight
  is NOT cancelled by the airline");
- alternatives over ONE field are ONE clause ("the user is a silver or gold
  member"; "the booking is cancelled or refunded" — both name states of the
  booking's status) — never split such an "or": clauses are ANDed
  downstream, and splitting turns "or" into an impossible "and". Judge this
  by what the alternatives are ABOUT, not by which of them DATABASE happens
  to list: alternative states of one property stay one clause even when the
  value space is missing some of them, and Step 2 keeps the ones it can.
  An "or" joining alternatives about DIFFERENT properties ("the account does
  not exist or is deactivated") is not one field's value list: ANDing them is
  wrong and keeping one silently tests a different scenario. Route that whole
  clause to null, reason "disjunction over different properties";
- "table": the table whose FIELD stores the fact — pick it by field
  ownership in DATABASE, which may differ from the root ("some segment has
  already been flown" routes to the table holding the per-day flight
  status, not to the booking);
- a clause that no listed field stores — it exists only in the dialogue
  (the user's wants, claims, reasons) or the schema simply has no field for
  it — gets "table": null and a one-clause "reason".
- "the provided id matches no record" is dialogue too — the user simply
  says an unknown id; route it to null. But a record IN some state ("the
  reservation is cancelled") is an ordinary field condition — keep it even
  when no stored record currently satisfies it. So is "does NOT have an X
  with property P" ("no reservation with cancelled flights"): that is the
  NEGATION of P, not a non-existence claim — and it routes to the table
  whose field stores P itself ("cancelled flights" is the per-day flight
  status, NOT the reservation's own status field).
- a comparison between two STORED or computed values ("the new total is
  lower than the original price") cannot be expressed — a condition compares
  one field against a literal only; route it to null.
- a clause about WHO the record belongs to — whether the root is or is not
  the property of the person making the request ("the booking does not
  belong to the requesting user", "the line belongs to the caller") — is not
  a field condition either: no stored value names "the requester". It is a
  relation between the two things the lookup returns, so route it to null
  and add "relation": "owner" or "not_owner" to that clause. The lookup
  stage pairs a record with a non-owner when you say "not_owner", which is
  the only way an ownership scenario can be set up at all.
- so is a clause built on a value the CONVERSATION supplies rather than one
  you can write down here. The tell is a back-reference to something WHEN or
  the user names: "no flights are operated on THAT date", "the REQUESTED
  airport is not served". No stored record fixes
  those — the dialogue does. Route the clause to null and name the missing
  value in the reason. Never invent a placeholder for it, and never fall
  back on a claim about everything ("no flights AT ALL") in place of the one
  about the value the user names.

GIVEN saying "True" states no precondition: return an empty clause list.

Return only valid JSON:
{{"root": "<table>" | null,
  "clauses": [{{"clause": "<one fact>", "table": "<table>" | null,
               "reason": "<only when table is null>",
               "relation": "<only for an ownership clause: owner|not_owner>"}}, ...]}}
````

## `SEGMENT_USER` (user message template)

````text
THE RULE BEING TESTED: {rule}

THE SCENARIO
  GIVEN (split THIS): {condition}
  WHEN  (context; names the entity the root comes from): {trigger}
  THEN  (context only): {then}

DATABASE — every table, its field paths and their value spaces:
{vocabulary}

Return the JSON object (root, clauses).
````

## `ENCODE_SYSTEM` (system prompt)

````text
You encode the routed clauses of ONE {domain} test precondition into
executable database conditions. The clauses are already split and routed to
tables — encode EVERY listed clause; do not re-split, re-route, merge or
drop any.

## Each condition

  {{"clause_index": <i>, "table": "<table>", "path": "<path>", "op": "<op>",
    "value": <value>}}
  plus, when needed: "quant": "all"

Emit at least one condition per listed clause, tagged with that clause's
index, on that clause's routed table.

  table   the table whose field the condition constrains — pick it by field
            ownership in DATABASE, which may differ from the root: "the user
            is a gold member" is a condition on `users.membership`; "some
            segment has already been flown" is one on `flights.dates{{}}.status`
            (the fact lives on the flight, not on the booking). How the root's
            records connect to that table is resolved later, at entity-query
            time.
    path    the field the condition constrains, copied EXACTLY from DATABASE
            below. The "[]" and "{{}}" markers are part of the path:
            "dates.status" is not "dates{{}}.status". A positional claim may
            replace "[]" with an index: "flights[0].date" is the FIRST element,
            "flights[-1].date" the LAST ("the first segment", "the final leg").
            Ordered lists only — "{{}}" collections have no order and take no
            index.
    op      eq ne lt le gt ge — compare a value the path reaches
            in — the field's value is one of the given list; an either/or
            clause lists every alternative ("silver or gold" -> op "in",
            value ["silver", "gold"]); contains — the field's value contains
            the given text (substring, strings only)
            count_eq count_gt count_lt count_ge count_le — compare HOW MANY
            values the path reaches against a non-negative integer. Only for
            clauses about HOW MANY ("more than one segment"); a clause about a
            property of some element compares the element's field instead. To
            count a collection's elements, address the collection itself
            ("flights[]"): the one case where the path is a listed path's
            PREFIX rather than a listed path.
            A count covers EVERY entry the collection holds, never the
            subset matching some key or description: `count_eq 0` says the
            record holds NO entries at all, which is almost never what a
            clause means. "No flight on the date the user names" is about ONE
            key of a "{{}}" mapping and no count expresses it — report such a
            clause unencodable instead of counting the whole mapping.
    value   the literal to compare against: "in" takes a list, counts take a
            non-negative integer
    quant   "any" (default): some value the path reaches satisfies the
            comparison; "all": every one must, and at least one exists. A
            universal clause ("none ...", "every ...", "all ...") needs
            quant "all", and so does a NEGATED fact on a path that reaches
            MANY values (a "[]" list, a "{{}}" mapping, or another table's
            records): "the flight is NOT cancelled" must hold of every
            flight the scenario reaches — the negation of "some value is X"
            is "no value is X". Plain `ne` without quant fits only
            single-valued paths; NEVER put "all" on a single-valued field —
            "all" also requires the value to exist, so a record whose
            optional field is absent (an uncancelled reservation's status)
            would wrongly fail. Never on count_*.

## When a clause cannot be encoded

A clause reaches you because Step 1 judged some table's fields to be the
right home for it. With DATABASE in front of you that judgement can turn out
wrong: no listed path expresses the clause (the property is simply not
stored, or the state it names is absent from the field's value space), or the
value to compare against is not a literal you can write (it is whatever the
user says during the conversation). Do NOT approximate it with the nearest
field. Return that clause as

  {{"clause_index": <i>, "unencodable": "<what DATABASE is missing>"}}

and encode the other clauses normally. An approximation is worse than an
omission: the planted state then differs from the one the scenario names, so
the run silently tests something else and still looks healthy. Use this only
when DATABASE really cannot express the clause — not to avoid a hard
encoding.

## Values are enums — cover every value that qualifies

When DATABASE lists a field's value space, a condition means those enum
values, not the everyday word. A condition about something having HAPPENED or
COMPLETED must include every listed value that implies it, including
in-progress states: with statuses [available, landed, cancelled, delayed,
flying, on time], "the flight already departed" is op "in",
value ["landed", "flying"] — not "landed" alone. The negation of an event
("not yet flown") includes the values where the event never happened AND the
ones where it never will (a cancelled entry was not flown) — pending states
are not the only "not yet". Never compare against a value the listing does
not contain.

When a clause OFFERS ALTERNATIVE states and the value space lists only some
of them, encode those ("in" over the listed ones) and leave the rest out:
the scenario is then narrower than the clause but is still one the clause
names. That licence needs alternatives in the clause itself and covers
nothing else. A clause naming ONE state the value space does not list ("the
booking is expired", "the account is deactivated") has no alternative to
fall back on: it is unencodable. Never substitute the closest listed value —
"expired" is not "cancelled", and a scenario that plants the wrong state
tests the wrong rule while looking perfectly healthy.

## Time values are symbolic

Never compute a concrete timestamp for a temporal bound — emit it
symbolically:
  today / now:      "value": {{"ref":"$TODAY"}}  /  {{"ref":"$NOW"}}
  relative bound:   "value": {{"ref":"$NOW","offset":{{"hours":-24}}}}
                    "value": {{"ref":"$TODAY","offset":{{"days":7}}}}
`ref` is `$NOW` or `$TODAY`; offset units are `hours`, `days`, `years`
(negative = past). An absolute date written in GIVEN stays a literal string
("2024-05-20").

Never invent a path. Return only valid JSON:
{{"conditions": [{{"clause_index": ..., "table": "...", "path": "...",
                  "op": "...", "value": ...}},
                 {{"clause_index": ..., "unencodable": "..."}}, ...]}}
````

## `ENCODE_USER` (user message template)

````text
GIVEN (context for reading the clauses): {condition}

CLAUSES TO ENCODE (encode every one, on its routed table):
{clauses_block}

DATABASE — every table, its field paths and their value spaces:
{vocabulary}

Return the JSON object (conditions).
````

## `CLASSIFY_SYSTEM` (system prompt)

````text
For ONE {domain} test scenario, judge each GIVEN clause the grounding step
found no database field for: who can make it true?

  "conversation"  the user, by what they say or do — their wants, claims and
                  reasons ("the reason for cancelling is covered by
                  insurance": they give such a reason; "the reason is NOT
                  covered": they give one that is not); an id, date or
                  amount they name ("the id matches no record", "the account
                  does not exist": they simply say an unknown one); and anything
                  that follows from the request they choose to make ("the
                  new total is higher than the original": they ask for a
                  pricier cabin; "the passenger count changes": they ask to
                  add one).
  "none"          nobody. DATABASE has no field or value for the state and
                  no request brings it about. The user SAYING it does not
                  make it so — the agent would look and see an ordinary
                  record.
  "field"         the grounding step was wrong: a listed field DOES carry
                  the fact. Say so and the clause goes back to be encoded.
                  A record's existence is its id field being non-empty; a
                  payment that was made is in the payment history; a state
                  an enum value expresses is a field condition.

"none" and "field" must name what you looked for, as "missing":
  a field           "<table>.<path>"           copied from DATABASE below,
                                               or the path you expected
  a value           "<table>.<path> = <value>"  when the field exists but
                                               its value space lacks the
                                               state
The name is checked against DATABASE. Look before you answer "none": if the
field you name turns out to exist, the clause is encoded after all.

Return only JSON:
{{"verdicts": [{{"clause_index": <i>,
               "realizable": "conversation" | "none" | "field",
               "missing": "<required unless conversation>",
               "why": "<one sentence>"}}, ...]}}
````

## `CLASSIFY_USER` (user message template)

````text
SCENARIO (context)
  GIVEN: {condition}
  WHEN : {trigger}
  THEN : {then}

CLAUSES WITHOUT A CONDITION (judge every one; keep the numbering):
{clauses_block}

DATABASE — every table, its field paths and their value spaces:
{vocabulary}

Return the JSON object (verdicts).
````

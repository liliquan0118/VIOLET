#!/usr/bin/env python3
"""Recompute the main numbers of the paper from the files of this package.
Usage (from the package root):  python3 6_analysis_scripts/verify_numbers.py"""
import csv, json, collections, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
p = lambda *a: os.path.join(ROOT, *a)
AGENTS = ("airline", "retail", "telecom")
SOURCES = ("system_prompt", "tool_definitions", "domain_knowledge")

print("== Specifications (RQ1, Table 1) ==")
rules = {a: json.load(open(p("1_specifications", f"{a}_rules.json"))) for a in AGENTS}
refined = {a: json.load(open(p("1_specifications", f"{a}_refined_specifications.json"))) for a in AGENTS}
for a in AGENTS:
    r = collections.Counter(x["source"] for x in rules[a]); s = collections.Counter(x["source"] for x in refined[a])
    print(f"{a:8s} rules {len(rules[a]):3d} ({'/'.join(str(r[k]) for k in SOURCES)})   refined {len(refined[a]):3d} ({'/'.join(str(s[k]) for k in SOURCES)})")
print(f"total    rules {sum(map(len, rules.values()))}   refined {sum(map(len, refined.values()))}   (sources: prompt/tools/domain knowledge)")

print("\n== Correctness of refined specifications (RQ1) ==")
rows = list(csv.DictReader(open(p("2_specification_correctness", "final_labels.csv"), encoding="utf-8")))
ok = [r for r in rows if r["final_label"] == "correct"]
print(f"correct {len(ok)}/{len(rows)} = {100 * len(ok) / len(rows):.1f}%")
for k in SOURCES:
    n = [r for r in rows if r["source"] == k]; c = [r for r in n if r["final_label"] == "correct"]
    print(f"  {k:17s} {len(c)}/{len(n)} = {100 * len(c) / len(n):.1f}%")
print("  incorrect by category:", dict(collections.Counter(r["error_category"] for r in rows if r["final_label"] == "incorrect")))
A = {x["id"]: x["label"] for x in json.load(open(p("2_specification_correctness", "labels_annotator_A.json")))}
B = {x["id"]: x["label"] for x in json.load(open(p("2_specification_correctness", "labels_annotator_B.json")))}
n = len(A); po = sum(A[i] == B[i] for i in A) / n
pa = sum(v == "correct" for v in A.values()) / n; pb = sum(v == "correct" for v in B.values()) / n
pe = pa * pb + (1 - pa) * (1 - pb)
print(f"  two independent labelings: they agree on {sum(A[i] == B[i] for i in A)}/{n} specifications, Cohen's kappa = {(po - pe) / (1 - pe):.2f}")

print("\n== Bugs (RQ2) ==")
rq2 = json.load(open(p("3_agentest", "results", "rq2_numbers.json")))
for m, name in (("ds", "DeepSeek-V4-Flash"), ("qwen", "Qwen-3.8-Flash")):
    s = {k: set(v) for k, v in rq2[m]["sets"].items()}
    base = set().union(*(v for k, v in s.items() if k != "AgenTest"))
    ar = lambda x: {b for b in x if not b.startswith("telecom")}
    print(f"{name}: AgenTest {len(s['AgenTest'])}; " + ", ".join(f"{k} {len(v)}" for k, v in s.items() if k != "AgenTest")
          + f"; all baselines {len(base)} (ratio {len(s['AgenTest']) / len(base):.1f}x); found by both {len(base & s['AgenTest'])}; baselines only {len(base - s['AgenTest'])}")
    print(f"   airline+retail only: AgenTest {len(ar(s['AgenTest']))}, all baselines {len(ar(base))} (ratio {len(ar(s['AgenTest'])) / len(ar(base)):.1f}x)")
    src = {x["test_id"]: x["source"] for a in AGENTS for x in refined[a]}
    by = collections.Counter(src.get(b.split("v")[0] if b not in src else b, src.get(b, "?")) for b in s["AgenTest"])
    print("   AgenTest bugs by rule source:", dict(by))

print("\n== Prompt instructions (additional experiment) ==")
pi = json.load(open(p("5_additional_experiments", "prompt_instructions", "results.json")))
for name, r in pi.items():
    o, w = r["original_prompt"], r["with_instructions"]
    print(f"{name}: of {o['bugs_tested']} bugs, {o['bugs_occurring_in_at_least_one_of_3_runs']} occur again with the original prompt and {w['bugs_occurring_in_at_least_one_of_3_runs']} with the instructions appended")

print("\n== Adaptive test generation on DeepSeek-V4-Flash (Table 6) ==")
mo = json.load(open(p("3_agentest", "results", "table6_default_random_agentest.json")))["ds"]
n_tests = mo["agentest"]["runs"] // 3
print(f"Default strategy only      violated specs {len(mo['round1_default_strategy']['violated_specifications']):3d}  runs {n_tests:5d}  bug rate {100 * mo['round1_default_strategy']['violating_runs'] / n_tests:.1f}%")
for key, name in (("random_strategy", "Random strategy selection"), ("agentest", "AgenTest                 ")):
    r = mo[key]
    print(f"{name}  violated specs {r['n_specs']:3d}  runs {r['runs']:5d}  bug rate {100 * r['violating_runs'] / r['runs']:.1f}%")

print("\n== Precision of the oracle in rounds 2 and 3 ==")
for key, name in (("ds", "DeepSeek-V4-Flash"), ("qwen", "Qwen-3.8-Flash")):
    a = json.load(open(p("3_agentest", "results", "table6_default_random_agentest.json")))[key]["agentest"]
    print(f"{name}: {a['confirmed']} of {a['raw_violations']} reported violations confirmed by the review ({100 * a['confirmed'] / a['raw_violations']:.1f}%)")

print("\n== Pure LLM agent (additional experiment) ==")
pl = json.load(open(p("5_additional_experiments", "pure_llm_agent", "results.json")))
for key, name in (("ds", "DeepSeek-V4-Flash"), ("qwen", "Qwen-3.8-Flash")):
    n = len(pl[name]["bug_list"])
    print(f"{name}: {n} bugs, against {len(rq2[key]['sets']['AgenTest'])} for AgenTest ({len(rq2[key]['sets']['AgenTest']) / n:.1f}x); {pl[name]['on_rules_not_mined']} of them on rules that were not mined")

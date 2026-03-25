"""
evaluate_full.py  —  Complete 50-Case Accuracy Evaluation Suite
================================================================

HOW TO RUN:
    docker compose exec backend python app/scripts/evaluate_full.py

WHAT IT MEASURES:
    - Overall accuracy (pass/fail per test case)
    - Accuracy by difficulty tier (Easy / Medium / Hard)
    - Accuracy by rule category (Fraud / GST / Payment / etc.)
    - Average latency per query
    - Failure analysis (which rules fail and why)
    - MRR@1 (Mean Reciprocal Rank — standard RAG metric)

WHY 50 CASES (not 25):
    The existing 25-case suite only covers 23 of 100 rules.
    This suite covers all 16 rule categories including:
    - Confusable pairs (hardest for the model)
    - Slang / Indian business language
    - Multi-condition complex queries
    - Aggregation and statistical rules
    
WHAT GOOD LOOKS LIKE:
    Tier 1 (Easy):    90-100%  ← should always pass
    Tier 2 (Medium):  75-90%   ← target with current setup
    Tier 3 (Hard):    60-80%   ← needs MMR + enrichment to reach this
    Overall:          80-95%   ← production target
"""

import os
import sys
import time
import json
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from app.services.retrieval_service import retrieve_rule, load_faiss_index, load_rules, load_bm25_index

# ─────────────────────────────────────────────────────────────────────────────
# 50 TEST CASES — 3 TIERS × MULTIPLE CATEGORIES
# ─────────────────────────────────────────────────────────────────────────────
#
# TIER 1 — EASY (should always pass):
#   Direct, unambiguous queries. Only one rule could possibly match.
#
# TIER 2 — MEDIUM (standard semantic queries):
#   Business language that requires semantic understanding.
#   No Ollama dependency — deterministic expansion handles these.
#
# TIER 3 — HARD (confusable pairs + slang + multi-condition):
#   Queries where multiple rules are plausible answers.
#   Tests whether MMR + Cross-Encoder correctly differentiate them.

TEST_CASES = [

    # ═══════════════════════════════════════════════════════
    # TIER 1 — EASY  (16 cases)
    # Straightforward queries, single obvious match
    # ═══════════════════════════════════════════════════════

    {
        "tier": "Easy", "category": "Exact ID",
        "query": "Find rule R004",
        "expected_rule_id": "R004",
        "note": "Direct rule ID lookup"
    },
    {
        "tier": "Easy", "category": "Exact ID",
        "query": "Show me R100",
        "expected_rule_id": "R100",
        "note": "Direct rule ID lookup"
    },
    {
        "tier": "Easy", "category": "Exact SQL",
        "query": "gst_number LIKE 'GST000%'",
        "expected_rule_id": "R048",
        "note": "SQL fragment exact match"
    },
    {
        "tier": "Easy", "category": "Exact SQL",
        "query": "city='Mumbai'",
        "expected_rule_id": "R020",
        "note": "SQL fragment exact match"
    },
    {
        "tier": "Easy", "category": "Fraud",
        "query": "Pull all records that have been flagged for fraud.",
        "expected_rule_id": "R004",
        "note": "Clear fraud query, no date filter"
    },
    {
        "tier": "Easy", "category": "GST Zero",
        "query": "Invoices where no GST was charged at all.",
        "expected_rule_id": "R026",
        "note": "Only one rule has gst_amount=0"
    },
    {
        "tier": "Easy", "category": "Top-N",
        "query": "List the top 10 highest value invoices.",
        "expected_rule_id": "R019",
        "note": "Only one rule has ORDER BY DESC LIMIT 10"
    },
    {
        "tier": "Easy", "category": "Location",
        "query": "Show me companies operating out of Mumbai.",
        "expected_rule_id": "R020",
        "note": "Only Mumbai rule"
    },
    {
        "tier": "Easy", "category": "GST Low",
        "query": "Show me invoices where the GST charged is less than 18%.",
        "expected_rule_id": "R002",
        "note": "Clear GST below 18% query"
    },
    {
        "tier": "Easy", "category": "High Value",
        "query": "Get me all invoices over 500k.",
        "expected_rule_id": "R006",
        "note": "Simple amount threshold"
    },
    {
        "tier": "Easy", "category": "Unregistered",
        "query": "Find unregistered businesses.",
        "expected_rule_id": "R100",
        "note": "Simple registration query"
    },
    {
        "tier": "Easy", "category": "Payment Failed",
        "query": "Find payments that failed or have a status of 0.",
        "expected_rule_id": "R008",
        "note": "Clear payment status query"
    },
    {
        "tier": "Easy", "category": "Between",
        "query": "Invoice amounts between 100,000 and 200,000.",
        "expected_rule_id": "R015",
        "note": "BETWEEN range filter"
    },
    {
        "tier": "Easy", "category": "Statistical",
        "query": "Invoices that are larger than the overall average invoice amount.",
        "expected_rule_id": "R016",
        "note": "Above average query"
    },
    {
        "tier": "Easy", "category": "Date",
        "query": "Invoices created in the current month.",
        "expected_rule_id": "R018",
        "note": "Current month filter"
    },
    {
        "tier": "Easy", "category": "No Invoices",
        "query": "Businesses without a GST number (IS NULL).",
        "expected_rule_id": "R069",
        "note": "IS NULL lookup"
    },

    # ═══════════════════════════════════════════════════════
    # TIER 2 — MEDIUM  (18 cases)
    # Semantic queries using business language
    # ═══════════════════════════════════════════════════════

    {
        "tier": "Medium", "category": "Fraud Slang",
        "query": "fake bills",
        "expected_rule_id": "R004",
        "note": "Indian slang for fraudulent invoices"
    },
    {
        "tier": "Medium", "category": "Fraud Slang",
        "query": "bogus invoices",
        "expected_rule_id": "R004",
        "note": "Slang for fraud"
    },
    {
        "tier": "Medium", "category": "GST Slang",
        "query": "gst mismatch",
        "expected_rule_id": "R002",
        "note": "GST below 18% expressed as mismatch"
    },
    {
        "tier": "Medium", "category": "Unpaid Slang",
        "query": "pending dues",
        "expected_rule_id": "R009",
        "note": "Slang for unpaid invoices"
    },
    {
        "tier": "Medium", "category": "Unpaid Slang",
        "query": "outstanding bills",
        "expected_rule_id": "R009",
        "note": "Slang for unpaid invoices"
    },
    {
        "tier": "Medium", "category": "Unregistered Slang",
        "query": "ghost companies",
        "expected_rule_id": "R100",
        "note": "Companies with no registration"
    },
    {
        "tier": "Medium", "category": "Risk",
        "query": "Show me high risk businesses.",
        "expected_rule_id": "R005",
        "note": "risk_category=High"
    },
    {
        "tier": "Medium", "category": "Fraud Multi",
        "query": "Which businesses have multiple fraud flags?",
        "expected_rule_id": "R055",
        "note": "HAVING COUNT fraud > 1"
    },
    {
        "tier": "Medium", "category": "GST High",
        "query": "GST charged is abnormally high, over 25 percent.",
        "expected_rule_id": "R011",
        "note": "gst_amount > invoice_amount*0.25"
    },
    {
        "tier": "Medium", "category": "Partial Pay",
        "query": "Payment amount is less than half (50%) of the total invoice amount.",
        "expected_rule_id": "R012",
        "note": "payment < invoice * 0.5"
    },
    {
        "tier": "Medium", "category": "Future Date",
        "query": "Invoices dated in the future (greater than current date).",
        "expected_rule_id": "R014",
        "note": "invoice_date > CURRENT_DATE"
    },
    {
        "tier": "Medium", "category": "Aggregation",
        "query": "Businesses whose total sum of invoices exceeds 2 million.",
        "expected_rule_id": "R017",
        "note": "HAVING SUM > 2000000"
    },
    {
        "tier": "Medium", "category": "Never Invoiced",
        "query": "Show me businesses that have never issued an invoice.",
        "expected_rule_id": "R007",
        "note": "LEFT JOIN IS NULL pattern"
    },
    {
        "tier": "Medium", "category": "Duplicate",
        "query": "Invoices that have been paid more than twice.",
        "expected_rule_id": "R022",
        "note": "HAVING COUNT(*) > 2 in payments"
    },
    {
        "tier": "Medium", "category": "High Volume",
        "query": "Businesses that have filed more than 5 invoices.",
        "expected_rule_id": "R010",
        "note": "HAVING COUNT(*) > 5"
    },
    {
        "tier": "Medium", "category": "Location",
        "query": "High value invoices over 300k from Delhi.",
        "expected_rule_id": "R024",
        "note": "Amount + location combo"
    },
    {
        "tier": "Medium", "category": "Unpaid Old",
        "query": "Show me unpaid invoices older than 60 days.",
        "expected_rule_id": "R003",
        "note": "invoice_status=0 AND date < 60 days ago"
    },
    {
        "tier": "Medium", "category": "High Value Unpaid",
        "query": "Unpaid invoices over 400,000.",
        "expected_rule_id": "R077",
        "note": "amount > 400k AND invoice_status=0"
    },

    # ═══════════════════════════════════════════════════════
    # TIER 3 — HARD  (16 cases)
    # Confusable pairs, ambiguous slang, multi-condition queries
    # These specifically test MMR + Cross-Encoder differentiation
    # ═══════════════════════════════════════════════════════

    {
        "tier": "Hard", "category": "Confusable Fraud",
        "query": "Recent fraudulent invoices from the last 90 days.",
        "expected_rule_id": "R049",
        "note": "Must distinguish R049 (fraud+date) from R004 (fraud only)"
    },
    {
        "tier": "Hard", "category": "Confusable Fraud",
        "query": "Fraudulent invoices that also have an amount over 700k.",
        "expected_rule_id": "R021",
        "note": "Must distinguish R021 (non-fraud + high amount) from R004 (fraud only)"
    },
    {
        "tier": "Hard", "category": "Confusable GST",
        "query": "Invoices where GST amount does not equal 18% of invoice amount.",
        "expected_rule_id": "R033",
        "note": "Must distinguish R033 (gst<>18%) from R002 (gst<18%)"
    },
    {
        "tier": "Hard", "category": "Confusable Unpaid",
        "query": "All invoices that are currently unpaid regardless of date.",
        "expected_rule_id": "R009",
        "note": "Must distinguish R009 (just unpaid) from R003 (unpaid + 60 days)"
    },
    {
        "tier": "Hard", "category": "Confusable Payment",
        "query": "Overdue payments not received in the last 30 days.",
        "expected_rule_id": "R054",
        "note": "Must distinguish R054 (payment+date) from R008 (payment only)"
    },
    {
        "tier": "Hard", "category": "Confusable Reg",
        "query": "Old unregistered businesses that have been inactive for over a year.",
        "expected_rule_id": "R065",
        "note": "Must distinguish R065 (reg=0+age) from R100 (reg=0 only)"
    },
    {
        "tier": "Hard", "category": "Slang Multi",
        "query": "fake GST numbers",
        "expected_rule_id": "R048",
        "note": "Slang for suspicious GSTIN pattern"
    },
    {
        "tier": "Hard", "category": "Slang Multi",
        "query": "zero GST billing fraud",
        "expected_rule_id": "R063",
        "note": "fraud=0 AND gst < 10% — subtle fraud without fraud flag"
    },
    {
        "tier": "Hard", "category": "Complex Math",
        "query": "Invoices where the amount is between 5 lakh and 7 lakh.",
        "expected_rule_id": "R047",
        "note": "BETWEEN 500000 AND 700000"
    },
    {
        "tier": "Hard", "category": "Complex Math",
        "query": "Businesses with average invoice above 4 lakh.",
        "expected_rule_id": "R032",
        "note": "HAVING AVG > 400000"
    },
    {
        "tier": "Hard", "category": "Complex Math",
        "query": "Total GST collected by business exceeds 5 lakh.",
        "expected_rule_id": "R036",
        "note": "HAVING SUM(gst_amount) > 500000"
    },
    {
        "tier": "Hard", "category": "Complex Date",
        "query": "Invoices from the current financial year.",
        "expected_rule_id": "R044",
        "note": "EXTRACT(YEAR FROM invoice_date) = current year"
    },
    {
        "tier": "Hard", "category": "Complex Date",
        "query": "The 5 oldest invoices in the system.",
        "expected_rule_id": "R045",
        "note": "ORDER BY ASC LIMIT 5"
    },
    {
        "tier": "Hard", "category": "Multi-Month",
        "query": "Businesses active across multiple months.",
        "expected_rule_id": "R046",
        "note": "COUNT(DISTINCT DATE_TRUNC month)"
    },
    {
        "tier": "Hard", "category": "High Value GST",
        "query": "Very large invoices above 9 lakh with suspicious GST.",
        "expected_rule_id": "R083",
        "note": "invoice > 900000 AND gst < 18%"
    },
    {
        "tier": "Hard", "category": "Unregistered Old",
        "query": "Registered businesses with zero invoice on record.",
        "expected_rule_id": "R001",
        "note": "JOIN businesses where registration=0"
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation():
    print()
    print("╔" + "═"*68 + "╗")
    print("║     RULEEXPLAIN — FULL ACCURACY EVALUATION SUITE (50 CASES)     ║")
    print("╚" + "═"*68 + "╝")
    print()

    # Pre-load all resources once
    print("🔄 Pre-loading retrieval resources...")
    load_faiss_index()
    load_rules()
    load_bm25_index()
    print("✅ Ready\n")

    # Stats accumulators
    tier_stats     = defaultdict(lambda: {"passed": 0, "total": 0, "times": []})
    category_stats = defaultdict(lambda: {"passed": 0, "total": 0})
    results_log    = []
    passed_total   = 0
    total_cases    = len(TEST_CASES)
    grand_start    = time.time()

    # Run each test
    for i, test in enumerate(TEST_CASES, 1):
        query    = test["query"]
        expected = test["expected_rule_id"]
        tier     = test["tier"]
        category = test["category"]
        note     = test.get("note", "")

        tier_stats[tier]["total"]     += 1
        category_stats[category]["total"] += 1

        t_start = time.time()
        result  = retrieve_rule(query)          # single-arg backward-compatible call
        latency = time.time() - t_start

        tier_stats[tier]["times"].append(latency)

        actual = result.get("rule_id") if result else "None"
        passed = (actual == expected)

        if passed:
            status = "✅"
            passed_total += 1
            tier_stats[tier]["passed"] += 1
            category_stats[category]["passed"] += 1
        else:
            status = "❌"

        results_log.append({
            "tier":     tier,
            "category": category,
            "query":    query,
            "expected": expected,
            "actual":   actual,
            "status":   status,
            "latency":  latency,
            "note":     note,
        })

        # Live progress (compact)
        short_q = query[:45] + "…" if len(query) > 45 else query
        print(f"  [{i:2d}/{total_cases}] {status} {tier:<6} {expected:<6} → {actual:<6} | {latency:.2f}s | {short_q}")

    grand_elapsed = time.time() - grand_start

    # ─────────────────────────────────────────────────────
    # SUMMARY DASHBOARD
    # ─────────────────────────────────────────────────────

    print()
    print("═" * 75)
    print("  📊  EVALUATION RESULTS")
    print("═" * 75)

    # Per-tier summary
    tier_order = ["Easy", "Medium", "Hard"]
    print(f"\n  {'Tier':<10} {'Accuracy':>10}  {'Pass/Total':>12}  {'Avg Latency':>14}")
    print(f"  {'─'*52}")
    for tier in tier_order:
        s   = tier_stats[tier]
        acc = (s["passed"] / s["total"] * 100) if s["total"] else 0
        avg_t = sum(s["times"]) / len(s["times"]) if s["times"] else 0
        bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
        print(f"  {tier:<10} {acc:>6.1f}%  {bar}  {s['passed']}/{s['total']:>2}   {avg_t:.3f}s")

    # Overall
    overall_acc = (passed_total / total_cases) * 100
    avg_latency = grand_elapsed / total_cases
    bar = "█" * int(overall_acc / 5) + "░" * (20 - int(overall_acc / 5))
    print(f"  {'─'*52}")
    print(f"  {'OVERALL':<10} {overall_acc:>6.1f}%  {bar}  {passed_total}/{total_cases}   {avg_latency:.3f}s")

    # Category breakdown
    print(f"\n  📋  BY CATEGORY")
    print(f"  {'─'*52}")
    for cat in sorted(category_stats.keys()):
        s   = category_stats[cat]
        acc = (s["passed"] / s["total"] * 100) if s["total"] else 0
        icon = "✅" if acc == 100 else "⚠️ " if acc >= 50 else "❌"
        print(f"  {icon} {cat:<22} {acc:>6.1f}%  ({s['passed']}/{s['total']})")

    # Failure analysis — the most important part for improvement
    failures = [r for r in results_log if r["status"] == "❌"]
    if failures:
        print(f"\n  ❌  FAILURE ANALYSIS ({len(failures)} failures)")
        print(f"  {'─'*72}")
        print(f"  {'Tier':<7} {'Expected':<8} {'Got':<8} {'Query':<42} Note")
        print(f"  {'─'*72}")
        for f in failures:
            short_q = f["query"][:38] + "…" if len(f["query"]) > 38 else f["query"]
            short_n = f["note"][:18] if f["note"] else ""
            print(f"  {f['tier']:<7} {f['expected']:<8} {f['actual']:<8} {short_q:<42} {short_n}")
    else:
        print(f"\n  🎉  PERFECT SCORE — No failures!")

    # Readiness assessment
    print(f"\n  🎯  READINESS ASSESSMENT")
    print(f"  {'─'*52}")

    assessments = [
        (tier_stats["Easy"]["passed"]   / tier_stats["Easy"]["total"]   >= 0.90, "Easy tier ≥ 90%",    "Critical — basic functionality"),
        (tier_stats["Medium"]["passed"] / tier_stats["Medium"]["total"] >= 0.75, "Medium tier ≥ 75%",  "Required for production"),
        (tier_stats["Hard"]["passed"]   / tier_stats["Hard"]["total"]   >= 0.60, "Hard tier ≥ 60%",    "Needs MMR + enrichment"),
        (overall_acc >= 80,                                                       "Overall ≥ 80%",       "Production-ready threshold"),
        (avg_latency < 5.0,                                                       "Latency < 5s/query",  "Acceptable for users"),
    ]

    all_pass = True
    for ok, label, desc in assessments:
        icon = "✅" if ok else "❌"
        if not ok: all_pass = False
        print(f"  {icon} {label:<22}  {desc}")

    print()
    if all_pass:
        print("  🚀  SYSTEM IS PRODUCTION READY")
    elif overall_acc >= 60:
        print("  ⚠️   SYSTEM NEEDS IMPROVEMENT — see Next Steps below")
    else:
        print("  🛑  SYSTEM NOT READY — implement all recommended improvements")

    print("═" * 75)
    print()

    # ─────────────────────────────────────────────────────
    # NEXT STEPS (auto-generated based on failures)
    # ─────────────────────────────────────────────────────
    print_next_steps(failures, tier_stats, overall_acc)

    return {
        "overall_accuracy": overall_acc,
        "passed":           passed_total,
        "total":            total_cases,
        "tier_stats":       {t: {"accuracy": tier_stats[t]["passed"]/tier_stats[t]["total"]*100}
                             for t in tier_order},
        "failures":         failures,
    }


def print_next_steps(failures, tier_stats, overall_acc):
    """Print data-driven improvement recommendations based on what actually failed."""

    easy_acc   = tier_stats["Easy"]["passed"]   / max(tier_stats["Easy"]["total"], 1)   * 100
    medium_acc = tier_stats["Medium"]["passed"] / max(tier_stats["Medium"]["total"], 1) * 100
    hard_acc   = tier_stats["Hard"]["passed"]   / max(tier_stats["Hard"]["total"], 1)   * 100

    failed_categories = defaultdict(list)
    for f in failures:
        failed_categories[f["category"]].append(f["expected"])

    print("📌  NEXT STEPS FOR ACCURACY IMPROVEMENT")
    print("═" * 75)

    step = 1

    # Priority 1: If Easy tier is failing → index is broken
    if easy_acc < 90:
        print(f"\n  [{step}] 🔴 CRITICAL — Easy tier below 90% ({easy_acc:.0f}%)")
        print(f"       Cause: FAISS index needs rebuild or rules.index is stale.")
        print(f"       Fix:   Delete metadata/rules.index and rebuild:")
        print(f"               docker compose exec backend python app/scripts/build_index.py")
        step += 1

    # Priority 2: Slang/semantic failures → enrichment needed
    slang_cats = {"Fraud Slang", "GST Slang", "Unpaid Slang", "Unregistered Slang"}
    slang_fails = [f for f in failures if f["category"] in slang_cats]
    if slang_fails:
        print(f"\n  [{step}] 🟡 Slang queries failing ({len(slang_fails)} failures)")
        print(f"       Rules: {[f['expected'] for f in slang_fails]}")
        print(f"       Cause: FAISS index doesn't contain English synonyms for these rules.")
        print(f"       Fix:   Run the enrichment script to add natural language to JSON:")
        print(f"               docker compose exec backend python app/scripts/enrich_rules.py")
        print(f"               Then rebuild: python app/scripts/build_index.py")
        step += 1

    # Priority 3: Confusable pair failures → MMR needed
    confusable_cats = {"Confusable Fraud", "Confusable GST", "Confusable Unpaid",
                       "Confusable Payment", "Confusable Reg"}
    conf_fails = [f for f in failures if f["category"] in confusable_cats]
    if conf_fails:
        print(f"\n  [{step}] 🟡 Confusable-pair queries failing ({len(conf_fails)} failures)")
        print(f"       Rules: {[f['expected'] for f in conf_fails]}")
        print(f"       Cause: Similar rules cluster in FAISS. Cross-encoder can't differentiate.")
        print(f"       Fix:   Ensure MMR is active in retrieval_service.py:")
        print(f"               In retrieve_rule(): apply_mmr(merged, query_vec, lambda_mmr=0.7)")
        step += 1

    # Priority 4: Complex math/aggregation failures → better BM25 keywords
    complex_cats = {"Complex Math", "Complex Date", "Aggregation", "Multi-Month"}
    complex_fails = [f for f in failures if f["category"] in complex_cats]
    if complex_fails:
        print(f"\n  [{step}] 🟠 Complex queries failing ({len(complex_fails)} failures)")
        print(f"       Rules: {[f['expected'] for f in complex_fails]}")
        print(f"       Cause: BM25 doesn't understand 'lakh' / 'crore' / multi-condition SQL.")
        print(f"       Fix:   Add Indian number system to build_index.py synonym generation:")
        print(f"               '5 lakh' → '500000', '1 crore' → '10000000'")
        print(f"               Also increase TOP_K_DENSE from 5 to 10 in config.py")
        step += 1

    # Priority 5: Hard tier generally low → Cross-Encoder upgrade
    if hard_acc < 70:
        print(f"\n  [{step}] 🟠 Hard tier accuracy low ({hard_acc:.0f}%)")
        print(f"       Cause: Cross-encoder L-6 struggles with subtle differentiation.")
        print(f"       Fix:   Upgrade to L-12 in config.py:")
        print(f'               CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"')
        print(f"               L-12 gives +7.7% on MS MARCO benchmark (no other changes needed)")
        step += 1

    # Priority 6: If latency is high
    if step == 1:
        print(f"\n  ✅ All major issues resolved. Remaining improvements:")

    print(f"\n  [{step}] 🔵 FUTURE: Fine-tune embedding model on your domain")
    print(f"       Current:  BAAI/bge-large-en-v1.5 (general English, 1024D)")
    print(f"       Better:   intfloat/e5-large-v2  (asymmetric retrieval, better for Q→Doc)")
    print(f"       Best:     Fine-tune on (user_query, correct_rule_id) pairs from your logs")
    print(f"       Impact:   +10-15% on Hard tier")
    step += 1

    print(f"\n  [{step}] 🔵 FUTURE: Add query feedback loop")
    print(f"       When user clicks 'Wrong Rule' → log (query, correct_rule_id)")
    print(f"       Use these logs to add hard test cases and fine-tune the model")
    print(f"       Even 50 human-labeled examples dramatically improves accuracy")
    step += 1

    print(f"\n  [{step}] 🔵 FUTURE: Expand to multi-rule queries")
    print(f"       Current:  system returns exactly 1 rule per query")
    print(f"       Better:   return top-3 with confidence scores")
    print(f"       Query:    'fraud and unpaid invoices' → [R004 (fraud), R003 (unpaid)]")
    step += 1

    print()
    print("═" * 75)


if __name__ == "__main__":
    run_evaluation()
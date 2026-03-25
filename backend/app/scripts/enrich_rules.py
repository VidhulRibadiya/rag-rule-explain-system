"""
enrich_rules.py  —  Feature 1: LLM-at-Index-Time Enrichment
=============================================================

WHY THIS IS THE HIGHEST-IMPACT CHANGE
---------------------------------------
Current approach: embed SQL keywords → user says "fake bills" → FAISS similarity ≈ 0.2
This approach: embed ENGLISH DESCRIPTION → user says "fake bills" → FAISS similarity ≈ 0.92

WHY THIS IS BETTER THAN HyDE (Hypothetical Document Embeddings)
----------------------------------------------------------------
HyDE generates a hypothetical document for EVERY user query at RUNTIME:
  → 1-5 seconds latency per query
  → Different hypothetical each time (non-deterministic)
  → Ollama must be running for EVERY search

This approach generates descriptions ONCE at index build time:
  → Zero runtime cost (description is pre-stored in JSON)
  → Deterministic (same description every time)
  → Works even when Ollama is down (falls back to SQL patterns)
  → Enriched JSON becomes your new permanent data asset

HOW TO RUN:
-----------
  docker compose exec backend python app/scripts/enrich_rules.py

WHAT IT PRODUCES:
-----------------
  metadata/gst_rules_enriched.json   ← new enriched JSON
  
  Each rule gets 4 new fields:
  - natural_description: "This rule finds invoices where fraud was detected..."
  - category_tags:       ["fraud", "invoice", "flag_check"]
  - example_queries:     ["fake bills", "bogus invoices", "fraud detection"]
  - difficulty:          "simple" | "moderate" | "complex"

After running, update your RULES_PATH in config.py to point to the enriched file,
then rebuild the FAISS index.
"""

import json
import os
import re
import sys
import time
import httpx
import asyncio
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

INPUT_JSON  = os.getenv("RULES_PATH",    "metadata/gst_rules_sql_only.json")
OUTPUT_JSON = os.getenv("ENRICHED_PATH", "metadata/gst_rules_enriched.json")
OLLAMA_URL  = os.getenv("OLLAMA_URL",    "http://ruleexplain-ollama:11434/api/generate")
LLM_MODEL   = "llama3.2:3b"

# Delay between calls to avoid overwhelming Ollama on CPU
DELAY_BETWEEN_CALLS = 2.0   # seconds
LLM_TIMEOUT         = 120.0 # seconds per rule


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────

ENRICHMENT_PROMPT = """You are a Senior Indian GST Tax Auditor. A junior analyst will search a database
using casual business language. Your job is to annotate a SQL rule so it can be found easily.

SQL Rule: {sql}

Return ONLY a valid JSON object with exactly these 4 keys. No preamble, no explanation:

{{
  "natural_description": "One clear sentence: what this SQL finds, using plain English. Include any thresholds (like 'above 5 lakh', '18%'). No SQL keywords.",
  "category_tags": ["2 to 5 short tags from: fraud, unpaid, registration, gst_mismatch, high_value, payment_failed, duplicate, statistical, date_filter, location, risk, zero_gst, partial_payment, top_n"],
  "example_queries": ["3 to 5 short phrases a user might type to find this rule. Include Indian business slang like 'fake bills', 'bogus GSTIN', 'pending dues'."],
  "difficulty": "simple or moderate or complex"
}}"""


# ─────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC FALLBACK (works without Ollama)
# ─────────────────────────────────────────────────────────────────────────────

def deterministic_enrichment(rule_id: str, sql: str) -> dict:
    """
    Schema-agnostic fallback enrichment using SQL pattern matching.
    This is the same logic as build_index.py but structured as JSON fields.
    Used when Ollama is unavailable.
    """
    sql_l  = sql.lower()
    sql_ns = sql_l.replace(" ", "")
    tags   = []
    desc_parts = []
    examples = []

    # Fraud
    if re.search(r'\w*(?:fraud|fake|suspicious|bogus)\w*\s*=\s*1', sql_l) or "fraud_flag=1" in sql_ns:
        tags.extend(["fraud"])
        desc_parts.append("invoices that have been flagged as fraudulent or suspicious")
        examples.extend(["fake bills", "bogus invoices", "fraud flagged"])

    # Invoice status = 0
    if re.search(r'invoice_status\s*=\s*0', sql_l):
        tags.append("unpaid")
        desc_parts.append("unpaid or pending invoices")
        examples.extend(["unpaid invoices", "pending dues", "outstanding bills"])

    # Payment status = 0
    if re.search(r'payment_status\s*=\s*0', sql_l):
        tags.append("payment_failed")
        desc_parts.append("failed or pending payments")
        examples.extend(["payment failed", "pending payment", "unsuccessful transaction"])

    # Registration = 0
    if re.search(r'registration_status\s*=\s*0', sql_l):
        tags.append("registration")
        desc_parts.append("unregistered or inactive businesses without valid GST registration")
        examples.extend(["unregistered companies", "inactive businesses", "no GST registration"])

    # GST checks
    if re.search(r'gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18', sql_l):
        tags.append("gst_mismatch")
        desc_parts.append("invoices where GST charged is below the standard 18% rate")
        examples.extend(["gst mismatch", "wrong gst", "low tax charged"])

    if re.search(r'gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25', sql_l):
        tags.append("gst_mismatch")
        desc_parts.append("invoices where GST charged is abnormally high, above 25%")
        examples.extend(["excess gst", "overcharged tax", "high gst"])

    if re.search(r'gst_amount\s*=\s*0', sql_l):
        tags.append("zero_gst")
        desc_parts.append("invoices where no GST was charged at all")
        examples.extend(["zero gst", "no tax billed", "gst missing"])

    # High value
    amount = re.search(r'invoice_amount\s*>\s*(\d{5,})', sql_l)
    if amount:
        val  = int(amount.group(1))
        lakh = val / 100000
        tags.append("high_value")
        desc_parts.append(f"high value invoices above {lakh:.0f} lakh rupees")
        examples.extend([f"invoices over {lakh:.0f} lakh", "large billing amounts", "high value"])

    # Top-N
    if re.search(r'order by.*desc limit \d+', sql_l):
        n = re.search(r'limit (\d+)', sql_l)
        tags.append("top_n")
        desc_parts.append(f"the top {n.group(1) if n else 'N'} highest value invoices")
        examples.extend(["top 10 biggest", "highest invoices", "maximum amount"])

    # Statistical
    if re.search(r'> \(?select avg', sql_l):
        tags.append("statistical")
        desc_parts.append("invoices that exceed the overall average amount")
        examples.extend(["above average invoices", "larger than average", "outliers"])

    # IS NULL
    if "is null" in sql_l:
        col = re.search(r'(\w+) is null', sql_l)
        col_name = col.group(1) if col else "a field"
        if "gst" in col_name:
            tags.append("registration")
            desc_parts.append("businesses with no GST number registered")
            examples.extend(["missing gstin", "no gst number", "businesses without gstin"])

    # Partial payment
    if re.search(r'payment_amount.*\* 0\.5', sql_l):
        tags.append("partial_payment")
        desc_parts.append("invoices where payment received is less than 50% of the invoice amount")
        examples.extend(["partial payment", "less than half paid", "underpaid"])

    # Date filter
    if "interval" in sql_l:
        interval = re.search(r"interval '(\d+) days?'", sql_l)
        if interval:
            days = int(interval.group(1))
            tags.append("date_filter")
            desc_parts.append(f"invoices older than {days} days")
            examples.append(f"invoices older than {days} days")

    # Risk
    if "risk_category='high'" in sql_ns:
        tags.append("risk")
        desc_parts.append("businesses classified as high risk")
        examples.extend(["high risk companies", "risky businesses"])

    # City
    cities = re.findall(r"city\s*=\s*'([^']+)'", sql_l)
    if cities:
        tags.append("location")
        for city in cities:
            desc_parts.append(f"businesses located in {city.capitalize()}")
            examples.append(f"{city.capitalize()} businesses")

    # Having count (duplicate / multi-invoice)
    hc = re.search(r'having count\(\*\) > (\d+)', sql_l)
    if hc:
        n = hc.group(1)
        if "payment" in sql_l:
            tags.append("duplicate")
            desc_parts.append(f"invoices paid more than {n} times (duplicate payments)")
            examples.extend(["duplicate payments", "paid twice", "multiple payments"])
        else:
            desc_parts.append(f"businesses with more than {n} invoices")

    # Zero payment amount
    if re.search(r'payment_amount\s*=\s*0', sql_l):
        tags.append("payment_failed")
        desc_parts.append("payments where no amount was received")
        examples.extend(["zero payment", "nil payment received"])

    # Build description
    if desc_parts:
        natural_description = f"This rule identifies {' and '.join(desc_parts[:2])}."
    else:
        natural_description = f"This rule applies a compliance filter using SQL logic."

    # Determine difficulty
    if any(x in sql_l for x in ["group by", "having", "join", "stddev", "percentile", "with "]):
        difficulty = "complex"
    elif any(x in sql_l for x in ["and ", "or ", "between", "interval", "avg(", "sum("]):
        difficulty = "moderate"
    else:
        difficulty = "simple"

    if not tags:
        tags = ["compliance"]
    if not examples:
        examples = [f"rule {rule_id.lower()}", f"find {rule_id.lower()}"]

    return {
        "natural_description": natural_description,
        "category_tags":       list(dict.fromkeys(tags))[:5],
        "example_queries":     list(dict.fromkeys(examples))[:5],
        "difficulty":          difficulty,
    }


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA LLM ENRICHMENT
# ─────────────────────────────────────────────────────────────────────────────

async def llm_enrich(rule_id: str, sql: str) -> Optional[dict]:
    """
    Call Ollama to generate a rich, human-like enrichment for a single rule.
    Returns None on failure (caller falls back to deterministic).
    """
    prompt = ENRICHMENT_PROMPT.format(sql=sql)
    try:
        timeout = httpx.Timeout(LLM_TIMEOUT, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model":       LLM_MODEL,
                    "prompt":      prompt,
                    "stream":      False,
                    "temperature": 0.1,
                    "top_p":       0.9,
                },
                headers={"Content-Type": "application/json"},
            )
            if response.status_code != 200:
                return None

            raw = response.json().get("response", "").strip()
            if not raw:
                return None

            # Strip markdown fences if LLM wrapped it
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            raw = raw.strip()

            # Parse JSON
            parsed = json.loads(raw)

            # Validate required keys
            required = {"natural_description", "category_tags", "example_queries", "difficulty"}
            if not required.issubset(parsed.keys()):
                return None

            return parsed

    except (json.JSONDecodeError, Exception):
        return None


async def enrich_rule(rule: dict, use_llm: bool = True) -> dict:
    """Enrich a single rule, falling back gracefully."""
    rule_id = rule["rule_id"]
    sql     = rule["sql_query"]

    if use_llm:
        result = await llm_enrich(rule_id, sql)
        if result:
            rule["_enrichment_source"] = "llm"
            rule.update(result)
            return rule

    # Fallback to deterministic
    result = deterministic_enrichment(rule_id, sql)
    rule["_enrichment_source"] = "deterministic"
    rule.update(result)
    return rule


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENRICHMENT LOOP
# ─────────────────────────────────────────────────────────────────────────────

async def main():
    print("=" * 65)
    print("  RULE ENRICHMENT — LLM AT INDEX BUILD TIME")
    print("=" * 65)

    # Load rules
    print(f"\n📥 Loading: {INPUT_JSON}")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    rules = data["rules"]
    print(f"✅ {len(rules)} rules loaded")

    # Check if Ollama is reachable
    use_llm = False
    print("\n🔌 Testing Ollama connection...")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            r = await client.get(OLLAMA_URL.replace("/api/generate", "/api/tags"))
            if r.status_code == 200:
                use_llm = True
                print(f"✅ Ollama available — LLM enrichment enabled")
            else:
                print(f"⚠ Ollama returned {r.status_code} — using deterministic fallback")
    except Exception as e:
        print(f"⚠ Ollama not reachable ({e}) — using deterministic fallback")
        print(f"   (This still produces excellent enrichment via SQL pattern matching)")

    # Enrich all rules
    print(f"\n🧠 Enriching {len(rules)} rules...")
    print(f"   Mode: {'LLM (Ollama) with deterministic fallback' if use_llm else 'Deterministic (fast, zero latency)'}")
    print(f"{'─' * 65}")

    llm_count   = 0
    determ_count = 0
    start       = time.time()

    for i, rule in enumerate(rules, 1):
        rule_id = rule["rule_id"]
        enriched = await enrich_rule(rule, use_llm=use_llm)

        source = enriched.pop("_enrichment_source", "unknown")
        if source == "llm":
            llm_count += 1
            icon = "🤖"
        else:
            determ_count += 1
            icon = "⚙"

        print(f"  [{i:3d}/{len(rules)}] {icon} {rule_id:<8} "
              f"{enriched.get('difficulty','?'):8} "
              f"tags: {enriched.get('category_tags', [])[:3]}")

        if use_llm:
            await asyncio.sleep(DELAY_BETWEEN_CALLS)

    elapsed = time.time() - start

    # Save enriched JSON
    os.makedirs(os.path.dirname(OUTPUT_JSON) or ".", exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 65}")
    print(f"✅ ENRICHMENT COMPLETE")
    print(f"   Rules enriched: {len(rules)}")
    print(f"   LLM:           {llm_count}")
    print(f"   Deterministic: {determ_count}")
    print(f"   Time elapsed:  {elapsed:.1f}s")
    print(f"   Output:        {OUTPUT_JSON}")
    print(f"{'=' * 65}")
    print(f"\n📌 NEXT STEPS:")
    print(f"   1. Update RULES_PATH in config.py → '{OUTPUT_JSON}'")
    print(f"   2. Delete old FAISS index: del metadata/rules.index")
    print(f"   3. Rebuild: docker compose exec backend python app/scripts/build_index.py")
    print(f"   4. Restart: docker compose restart ruleexplain-backend")


if __name__ == "__main__":
    asyncio.run(main())
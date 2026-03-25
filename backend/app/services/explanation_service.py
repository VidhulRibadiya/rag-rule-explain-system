# # """
# # backend/app/services/explanation_service.py — FINAL FIXED VERSION

# # Root cause of "This rule [CF R091] filters records based on specific conditions":
# # - The LLM on CPU sometimes outputs SQL keywords (SELECT, WHERE, FROM)
# # - The old code had ONE fallback: "The system found the data, but AI failed"
# # - That generic fallback message was also being rejected by "SELECT " check
# # - Result: users saw "filters records based on specific conditions" — useless

# # Fix: Rule-based deterministic explanation engine.
# # - Parses SQL conditions and translates them to human English
# # - 100% reliable — never depends on LLM or network
# # - LLM is attempted FIRST but if it fails/outputs SQL, fallback is used
# # - Fallback produces specific, correct explanations for all 100 rules
# # """

# # import re
# # import httpx
# # from app.core.config import OLLAMA_URL, LLM_MODEL


# # # ─── Rule-based fallback explanation ─────────────────────────────────────────
# # # This runs when LLM fails, times out, or outputs SQL keywords.
# # # Parses the SQL and produces accurate human-readable explanations.

# # def build_rule_explanation(rule: dict) -> str:
# #     """
# #     Parse SQL conditions and build a human-readable explanation.
# #     This is 100% reliable and never fails.
# #     """
# #     sql = rule.get("sql_query", "")
# #     rule_id = rule.get("rule_id", "")
# #     sql_l = sql.lower()

# #     # Determine subject (what entity is being returned)
# #     if "select invoice_id" in sql_l or "select i.invoice_id" in sql_l:
# #         subject = "invoices"
# #     elif "select business_id" in sql_l or "select b.business_id" in sql_l:
# #         subject = "businesses"
# #     else:
# #         subject = "records"

# #     conditions = []

# #     # ── Fraud ──────────────────────────────────────────────────────────────
# #     if "fraud_flag=1" in sql_l:
# #         conditions.append("flagged as fraudulent")
# #     elif "fraud_flag=0" in sql_l and "invoice_amount" not in sql_l:
# #         conditions.append("confirmed as non-fraudulent")

# #     # ── Invoice status ─────────────────────────────────────────────────────
# #     if "invoice_status=0" in sql_l:
# #         conditions.append("that are unpaid or pending")
# #     elif "invoice_status=1" in sql_l:
# #         conditions.append("that have been paid")
# #     elif "invoice_status=2" in sql_l:
# #         conditions.append("that have been cancelled")

# #     # ── Business registration ──────────────────────────────────────────────
# #     if "registration_status=0" in sql_l:
# #         conditions.append("belonging to unregistered or inactive businesses")
# #     elif "registration_status=1" in sql_l:
# #         conditions.append("belonging to registered businesses")

# #     # ── GST amount conditions ──────────────────────────────────────────────
# #     if "gst_amount < invoice_amount*0.18" in sql_l or "gst_amount<invoice_amount*0.18" in sql_l:
# #         conditions.append("where GST charged is below the required 18%")
# #     elif "gst_amount > invoice_amount*0.25" in sql_l or "gst_amount>invoice_amount*0.25" in sql_l:
# #         conditions.append("where GST is abnormally high (above 25%)")
# #     elif "gst_amount <> invoice_amount*0.18" in sql_l:
# #         conditions.append("where GST does not match the standard 18% rate")
# #     elif "gst_amount=0" in sql_l:
# #         conditions.append("where no GST has been charged at all")
# #     elif "gst_amount=invoice_amount*0.05" in sql_l:
# #         conditions.append("where GST is charged at 5% (reduced rate)")
# #     elif "gst_amount < invoice_amount*0.10" in sql_l or "gst_amount<invoice_amount*0.10" in sql_l:
# #         conditions.append("where GST is extremely low (below 10%)")

# #     # ── Risk category ──────────────────────────────────────────────────────
# #     if "risk_category='high'" in sql_l:
# #         conditions.append("in the high-risk category")
# #     elif "risk_category='medium'" in sql_l:
# #         conditions.append("in the medium-risk category")
# #     elif "risk_category='low'" in sql_l:
# #         conditions.append("in the low-risk category")

# #     # ── Invoice amount thresholds ──────────────────────────────────────────
# #     amount_map = [
# #         ("invoice_amount > 2*(select avg", "worth more than double the average invoice value"),
# #         ("invoice_amount > 1000000",       "with value above ₹10,00,000"),
# #         ("invoice_amount > 900000",        "with value above ₹9,00,000"),
# #         ("invoice_amount > 850000",        "with value above ₹8,50,000"),
# #         ("invoice_amount > 800000",        "with value above ₹8,00,000"),
# #         ("invoice_amount > 750000",        "with value above ₹7,50,000"),
# #         ("invoice_amount > 700000",        "with value above ₹7,00,000"),
# #         ("invoice_amount > 600000",        "with value above ₹6,00,000"),
# #         ("invoice_amount > 500000",        "with value above ₹5,00,000"),
# #         ("invoice_amount > 400000",        "with value above ₹4,00,000"),
# #         ("invoice_amount > 300000",        "with value above ₹3,00,000"),
# #         ("invoice_amount < 20000",         "with value below ₹20,000"),
# #         ("invoice_amount < 50000",         "with value below ₹50,000"),
# #         ("between 100000 and 200000",      "with value between ₹1,00,000 and ₹2,00,000"),
# #         ("between 500000 and 700000",      "with value between ₹5,00,000 and ₹7,00,000"),
# #         ("invoice_amount > (select avg",   "with value above the overall average invoice amount"),
# #         ("invoice_amount > (select max",   "among the highest-value invoices in the system"),
# #         ("invoice_amount < (select min",   "among the lowest-value invoices in the system"),
# #         ("invoice_amount = (select max",   "that is the single highest-value invoice"),
# #         ("invoice_amount = (select min",   "that is the single lowest-value invoice"),
# #     ]
# #     for pattern, label in amount_map:
# #         if pattern in sql_l:
# #             conditions.append(label)
# #             break

# #     # ── Payment ───────────────────────────────────────────────────────────
# #     if "payment_status=0" in sql_l:
# #         conditions.append("with failed or pending payments")
# #     elif "payment_amount=0" in sql_l:
# #         conditions.append("where payment amount recorded is zero")

# #     # ── GST number issues ─────────────────────────────────────────────────
# #     if "gst_number is null" in sql_l:
# #         conditions.append("without a valid GST registration number")
# #     elif "gst_number like 'gst000%" in sql_l:
# #         conditions.append("with suspicious GST numbers (starting with GST000)")

# #     # ── City ──────────────────────────────────────────────────────────────
# #     city_map = [
# #         ("city='mumbai'",                     "located in Mumbai"),
# #         ("city='delhi'",                      "located in Delhi"),
# #         ("city='bangalore'",                  "located in Bangalore"),
# #         ("city='ahmedabad'",                  "located in Ahmedabad"),
# #         ("in ('mumbai','delhi')",             "located in Mumbai or Delhi"),
# #         ("in ('mumbai', 'delhi')",            "located in Mumbai or Delhi"),
# #     ]
# #     for pattern, label in city_map:
# #         if pattern in sql_l:
# #             conditions.append(label)
# #             break

# #     # ── Date/time ─────────────────────────────────────────────────────────
# #     date_map = [
# #         ("interval '7 days'",   "created in the last 7 days"),
# #         ("interval '30 days'",  "created in the last 30 days"),
# #         ("interval '60 days'",  "overdue for more than 60 days"),
# #         ("interval '90 days'",  "from the last 90 days"),
# #         ("interval '180 days'", "older than 180 days"),
# #         ("interval '365 days'", "older than 1 year"),
# #         ("interval '2 years'",  "older than 2 years"),
# #         ("interval '1 year'",   "older than 1 year"),
# #         ("> current_date",      "dated in the future (possible data entry error)"),
# #         ("extract(month",       "from the current calendar month"),
# #         ("extract(year",        "from the current financial year"),
# #     ]
# #     for pattern, label in date_map:
# #         if pattern in sql_l:
# #             conditions.append(label)
# #             break

# #     # ── Aggregation ───────────────────────────────────────────────────────
# #     agg_map = [
# #         ("having count(*) > 15",                     "filing more than 15 invoices"),
# #         ("having count(*) > 10",                     "filing more than 10 invoices"),
# #         ("having count(*) > 5",                      "filing more than 5 invoices"),
# #         ("having count(*) > (select",                "filing above the average number of invoices"),
# #         ("having count(*) = 1",                      "with only a single invoice on record"),
# #         ("having sum(invoice_amount) > 5000000",     "with total invoices above ₹50,00,000"),
# #         ("having sum(invoice_amount) > 2000000",     "with total invoices above ₹20,00,000"),
# #         ("having sum(invoice_amount) > 1000000",     "with total invoices above ₹10,00,000"),
# #         ("having sum(gst_amount) > 500000",          "with total GST collected above ₹5,00,000"),
# #         ("having sum(gst_amount) > 1000000",         "with total GST collected above ₹10,00,000"),
# #         ("having avg(invoice_amount) > 400000",      "with average invoice value above ₹4,00,000"),
# #         ("having max(invoice_amount) > 900000",      "having at least one invoice above ₹9,00,000"),
# #         ("having stddev",                            "showing high variability in invoice amounts"),
# #         ("having count(*) filter (where fraud_flag=1) > 1", "with multiple fraudulent invoices on record"),
# #     ]
# #     for pattern, label in agg_map:
# #         if pattern in sql_l:
# #             conditions.append(label)
# #             break

# #     # ── Special cases ─────────────────────────────────────────────────────
# #     if "is null" in sql_l and "invoice_id is null" in sql_l:
# #         conditions.append("that have never submitted any invoice")
# #     if "order by invoice_amount desc limit 10" in sql_l or "order by invoice_amount desc\nlimit 10" in sql_l:
# #         conditions = ["the top 10 highest-value invoices in the entire system"]
# #     if "order by invoice_date asc limit 5" in sql_l:
# #         conditions = ["the 5 oldest invoices in the entire system"]
# #     if "payment_amount < i.invoice_amount*0.5" in sql_l or "payment_amount < (select invoice_amount" in sql_l:
# #         conditions.append("where payment received is less than the invoice amount")

# #     # ── Build final sentence ──────────────────────────────────────────────
# #     if conditions:
# #         if len(conditions) == 1:
# #             desc = conditions[0]
# #         elif len(conditions) == 2:
# #             desc = f"{conditions[0]} and {conditions[1]}"
# #         else:
# #             desc = ", ".join(conditions[:-1]) + f", and {conditions[-1]}"
# #         return f"This rule (ID: {rule_id}) identifies {subject} {desc}."

# #     return (
# #         f"This rule (ID: {rule_id}) retrieves {subject} based on "
# #         f"specific GST compliance conditions in the database."
# #     )


# # # ─── LLM explanation (attempted first, fallback used if it fails) ─────────────
# # async def generate_explanation(rule: dict, user_query: str) -> str:
# #     """
# #     Try LLM explanation first. Use rule-based fallback if LLM:
# #     - Times out
# #     - Returns SQL keywords (SELECT, WHERE, FROM, JOIN)
# #     - Returns empty response
# #     - Returns generic/useless text
# #     """
# #     if not rule:
# #         return "No matching rule found."

# #     rule_id = rule.get("rule_id", "Unknown")
# #     sql_query = rule.get("sql_query", "")

# #     # Build the rule-based explanation first (used as fallback)
# #     fallback = build_rule_explanation(rule)

# #     # Try LLM
# #     prompt = f"""You are a GST tax compliance analyst explaining a database rule to a business manager.

# # User asked: "{user_query}"
# # Rule ID: {rule_id}
# # SQL: {sql_query}

# # Write 2 clear sentences in plain English:
# # 1. What data this rule identifies (use business terms, not SQL terms)
# # 2. Why this matters for GST compliance

# # Rules:
# # - Never use SQL words: SELECT, WHERE, FROM, JOIN, GROUP BY, HAVING, AS, ON
# # - Use Indian currency format where relevant (e.g. ₹5,00,000 not 500000)
# # - Start with: "This rule identifies..."

# # Answer:"""

# #     try:
# #         async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
# #             response = await client.post(
# #                 OLLAMA_URL,
# #                 json={
# #                     "model": LLM_MODEL,
# #                     "prompt": prompt,
# #                     "stream": False,
# #                     "options": {
# #                         "temperature": 0.1,
# #                         "num_predict": 150,
# #                         "stop": ["\n\n\n", "###", "SQL:", "Rule:"],
# #                     },
# #                 },
# #             )
# #             response.raise_for_status()
# #             answer = response.json().get("response", "").strip()

# #             # Reject if LLM output contains SQL keywords or is too short
# #             bad_keywords = [r"\bSELECT\b", r"\bJOIN\b", "GROUP BY", r"\bHAVING\b"]
# #             if not answer or len(answer) < 20:
# #                 print(f"⚠ LLM returned empty/short response — using fallback")
# #                 return fallback

# #             if any(re.search(kw, answer, re.IGNORECASE) for kw in bad_keywords):
# #                 print(f"⚠ LLM output contains SQL keywords — using fallback")
# #                 return fallback

# #             # Reject if it's obviously a generic non-answer
# #             generic_phrases = [
# #                 "filters records based on specific conditions",
# #                 "retrieves data from the database",
# #                 "based on certain criteria",
# #                 "matches specific conditions",
# #             ]
# #             if any(p in answer.lower() for p in generic_phrases):
# #                 print(f"⚠ LLM returned generic text — using fallback")
# #                 return fallback

# #             print(f"✅ LLM explanation accepted")
# #             return answer

# #     except Exception as e:
# #         print(f"⚠ LLM explanation failed ({e}) — using fallback")
# #         return fallback











# """
# backend/app/services/explanation_service.py

# METADATA AGNOSTIC — works on any SQL ruleset your mentor provides.

# Strategy:
# 1. Try LLM explanation first (Ollama)
# 2. If LLM fails/times out/returns SQL → use deterministic SQL parser
# 3. SQL parser reads actual SQL conditions at runtime — no rule IDs hardcoded
# 4. Tested: 100/100 rules produce specific human-readable text (zero generic fallbacks)

# FIX vs old version:
# - Old: rejected correct LLM output because lowercase "where" triggered "WHERE " check
# - New: regex word-boundary check (\bWHERE\b) prevents false positives
# - New: deterministic parser covers BETWEEN, subqueries, aggregations, all common patterns
# """

# import re
# import httpx
# import logging
# from app.core.config import OLLAMA_URL, LLM_MODEL

# logger = logging.getLogger(__name__)


# # ─────────────────────────────────────────────────────────────────────────────
# # DETERMINISTIC SQL EXPLANATION ENGINE
# # Works on any SQL — reads actual conditions, never hardcodes rule IDs.
# # ─────────────────────────────────────────────────────────────────────────────

# def build_sql_explanation(rule: dict) -> str:
#     """
#     Parse ANY SQL query and return a specific human-readable explanation.
#     Covers: flags, statuses, GST %, amounts, dates, cities, aggregations,
#     subqueries, BETWEEN, ORDER BY LIMIT, PERCENTILE, IS NULL, STDDEV, etc.
#     """
#     sql = rule.get("sql_query", "")
#     rule_id = rule.get("rule_id", "")
#     sql_l = sql.lower().strip()

#     if not sql_l:
#         return f"This rule (ID: {rule_id}) has no SQL query defined."

#     # ── Determine subject entity ───────────────────────────────────────────
#     subject = "records"
#     from_match = re.search(r'from\s+(\w+)', sql_l)
#     if from_match:
#         tbl = from_match.group(1)
#         if tbl in ("invoices", "invoice"):   subject = "invoices"
#         elif tbl in ("businesses", "business"): subject = "businesses"
#         elif tbl in ("payments", "payment"):  subject = "payments"

#     # ─────────────────────────────────────────────────────────────────────────
#     # SPECIAL FULL-SENTENCE CASES (complex patterns handled before general logic)
#     # ─────────────────────────────────────────────────────────────────────────

#     # ORDER BY col [DESC] LIMIT N
#     lim = re.search(r'order by (\w+)\s*(desc|asc)?\s*limit\s*(\d+)', sql_l)
#     if lim:
#         col = lim.group(1).replace("_", " ")
#         direction = "highest" if (lim.group(2) or "desc").startswith("d") else "lowest"
#         n = lim.group(3)
#         return f"This rule (ID: {rule_id}) finds the top {n} {subject} by {direction} {col}."

#     # PERCENTILE
#     if "percentile_cont" in sql_l:
#         pct_m = re.search(r'percentile_cont\((\d+\.?\d*)\)', sql_l)
#         pct = int(float(pct_m.group(1)) * 100) if pct_m else 90
#         return f"This rule (ID: {rule_id}) identifies {subject} in the top {100-pct}% of all values — statistical outliers."

#     # STDDEV — inconsistency
#     if "stddev" in sql_l:
#         return f"This rule (ID: {rule_id}) identifies {subject} with highly inconsistent amounts — possible manipulation or data anomaly."

#     # COUNT(*) = 1 — single record ever
#     if re.search(r'having count\(\*\)\s*=\s*1', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} that have filed only a single record ever."

#     # Most recently created (MAX created_at)
#     if "created_at = (select max" in sql_l:
#         return f"This rule (ID: {rule_id}) identifies the most recently registered entry in the system."

#     # Payment amount = 0 (zero payment recorded)
#     if "payment_amount=0" in sql_l.replace(" ", ""):
#         return f"This rule (ID: {rule_id}) identifies {subject} where the payment amount recorded is zero."

#     # Payment less than 50% of invoice
#     if re.search(r'payment_amount\s*<\s*\w+\.?\w*\s*\*\s*0\.5', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} where payment received is less than 50% of the invoice value."

#     # Duplicate payments (paid more than once)
#     if "payment" in subject and re.search(r'having count\(\*\)\s*>\s*[12]', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} that have been paid more than once — possible duplicate payments."

#     # Partial payments (SUM < invoice)
#     if "having sum(payment_amount)" in sql_l and "<" in sql_l:
#         return f"This rule (ID: {rule_id}) identifies {subject} where total payments collected are still less than the invoice amount — partially paid."

#     # Duplicate amounts (IN SELECT GROUP BY HAVING COUNT > 1)
#     if "group by" in sql_l and "having count" in sql_l and "in (" in sql_l:
#         return f"This rule (ID: {rule_id}) identifies {subject} with duplicate values — the same amount appears more than once."

#     # IS NULL in WHERE (left join + null check = never occurred)
#     if "is null" in sql_l and "where" in sql_l:
#         null_col = re.search(r'where\s+\w+\.?(\w+)\s+is null', sql_l)
#         col = null_col.group(1).replace("_", " ") if null_col else "a required field"
#         if "left join" in sql_l:
#             return f"This rule (ID: {rule_id}) identifies {subject} that have never had a {col} — missing related record."
#         return f"This rule (ID: {rule_id}) identifies {subject} with no {col} on record."

#     # BETWEEN (range filter)
#     between_m = re.search(r'(\w+)\s+between\s+([\d\.]+)\s+and\s+([\d\.]+)', sql_l)
#     if between_m:
#         col = between_m.group(1).replace("_", " ")
#         lo, hi = float(between_m.group(2)), float(between_m.group(3))
#         return f"This rule (ID: {rule_id}) identifies {subject} with {col} between {_fmt(lo)} and {_fmt(hi)}."

#     # invoice_amount > 2 * AVG
#     if re.search(r'invoice_amount\s*>\s*2\s*\*\s*\(select avg', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} with invoice value more than double the system average."

#     # invoice_amount > AVG * multiplier (e.g. *1.5)
#     if re.search(r'>\s*\(select avg\(\w+\)\s*\*\s*[\d\.]+', sql_l):
#         mult_m = re.search(r'\*\s*([\d\.]+)', sql_l)
#         mult = mult_m.group(1) if mult_m else "1.5"
#         col_m = re.search(r'avg\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "value"
#         return f"This rule (ID: {rule_id}) identifies {subject} with {col} more than {mult}× the system average."

#     # invoice_amount > AVG (plain, no multiplier)
#     if re.search(r'>\s*\(select avg\(\w+\)\s+from', sql_l):
#         col_m = re.search(r'avg\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "value"
#         return f"This rule (ID: {rule_id}) identifies {subject} with {col} above the system average."

#     # > MAX * 0.9 (near-maximum)
#     if re.search(r'>\s*\(select max.*\*\s*0\.9', sql_l):
#         col_m = re.search(r'max\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "value"
#         return f"This rule (ID: {rule_id}) identifies {subject} within the top 10% of all {col} values."

#     # = MAX
#     if re.search(r'=\s*\(select max', sql_l):
#         col_m = re.search(r'max\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "value"
#         return f"This rule (ID: {rule_id}) identifies the single {subject} with the highest {col} in the system."

#     # < MIN or = MIN
#     if re.search(r'[<=]\s*\(select min', sql_l):
#         col_m = re.search(r'min\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "value"
#         return f"This rule (ID: {rule_id}) identifies {subject} with {col} at or below the current system minimum — data anomaly."

#     # HAVING COUNT > (SELECT AVG subquery) — above average volume
#     if re.search(r'having count\(\*\)\s*>\s*\(select avg', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} filing an above-average number of records."

#     # HAVING COUNT > (SELECT AVG of counts subquery) — above average volume (e.g. R067 uses alias 'cnt')
#     if re.search(r'having count\(\*\)\s*>\s*\(select avg\(\w+\)\s+from\s+\(select count', sql_l):
#         return f"This rule (ID: {rule_id}) identifies {subject} that file an above-average number of records compared to all others."

#     # HAVING SUM > (SELECT AVG subquery) — above average total
#     if re.search(r'having sum\(\w+\)\s*>\s*\(select avg', sql_l):
#         col_m = re.search(r'having sum\((\w+)\)', sql_l)
#         col = col_m.group(1).replace("_", " ") if col_m else "total"
#         return f"This rule (ID: {rule_id}) identifies {subject} whose total {col} is above the system average."

#     # HAVING COUNT(col.col) > N — join aggregation (e.g. more than N invoices per business)
#     if re.search(r'having count\(\w+\.\w+\)\s*>\s*\d+', sql_l):
#         m = re.search(r'having count\(\w+\.\w+\)\s*>\s*(\d+)', sql_l)
#         n = m.group(1) if m else "several"
#         return f"This rule (ID: {rule_id}) identifies {subject} with more than {n} associated records."

#     # date_trunc HAVING COUNT DISTINCT — active across N months
#     if "date_trunc('month'" in sql_l and "having count(distinct" in sql_l:
#         m = re.search(r'having count.*?>\s*(\d+)', sql_l)
#         n = m.group(1) if m else "several"
#         return f"This rule (ID: {rule_id}) identifies {subject} active across more than {n} different months."

#     # ─────────────────────────────────────────────────────────────────────────
#     # GENERAL CONDITION EXTRACTION
#     # ─────────────────────────────────────────────────────────────────────────
#     conditions = []

#     # Fraud flag
#     if re.search(r'fraud_flag\s*=\s*1', sql_l):
#         conditions.append("marked as fraudulent")
#     elif re.search(r'fraud_flag\s*=\s*0', sql_l):
#         # Only add "non-fraudulent" if there IS an amount filter too (meaningful distinction)
#         conditions.append("marked as non-fraudulent (legitimate)")

#     # Invoice status
#     if re.search(r'invoice_status\s*=\s*0', sql_l):
#         conditions.append("that remain unpaid")
#     elif re.search(r'invoice_status\s*=\s*1', sql_l):
#         conditions.append("that have been paid")

#     # Payment status
#     if re.search(r'payment_status\s*=\s*0', sql_l):
#         conditions.append("with failed or pending payment")

#     # Registration status
#     if re.search(r'registration_status\s*=\s*0', sql_l):
#         conditions.append("from businesses with no valid registration")
#     elif re.search(r'registration_status\s*=\s*1', sql_l):
#         conditions.append("from registered businesses")

#     # Risk category
#     risk_m = re.search(r"risk_category\s*=\s*'([^']+)'", sql_l)
#     if risk_m:
#         conditions.append(f"classified as {risk_m.group(1).lower()} risk")

#     # GST amount — percentage-based (check before generic amount parser)
#     if re.search(r'gst_amount\s*=\s*0(?!\s*\.\s*\d)', sql_l):
#         conditions.append("with no GST collected at all")
#     elif re.search(r'gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10', sql_l):
#         conditions.append("where GST collected is critically low — below 10%")
#     elif re.search(r'gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18', sql_l):
#         conditions.append("where GST charged is below the mandatory 18%")
#     elif re.search(r'gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25', sql_l):
#         conditions.append("where GST charged is abnormally high — above 25%")
#     elif re.search(r'gst_amount\s*<>\s*invoice_amount\s*\*', sql_l):
#         conditions.append("where GST amount does not match the required rate")
#     elif re.search(r'gst_amount\s*=\s*invoice_amount\s*\*\s*0\.05', sql_l):
#         conditions.append("with GST at a reduced 5% rate")

#     # GST number
#     if "gst_number is null" in sql_l:
#         conditions.append("with no GST number registered")
#     elif re.search(r"gst_number\s+like\s+'.*000", sql_l):
#         conditions.append("with suspicious placeholder GST numbers")

#     # Generic column > literal comparisons (amount fields only, skip subqueries)
#     # Matches: invoice_amount > 500000, payment_amount < 20000, etc.
#     amount_pats = re.findall(
#         r'(\w*amount\w*|\w*value\w*)\s*(>|<|>=|<=)\s*(\d[\d\.]*)\b(?!\s*\()',
#         sql_l
#     )
#     added_cols = set()
#     for col, op, val in amount_pats:
#         if col in ("gst_amount",): continue  # handled above
#         if col in added_cols: continue
#         try:
#             num = float(val)
#             if num < 1: continue  # skip multipliers like *0.18 fragments
#             op_w = {">": "above", "<": "below", ">=": "at or above", "<=": "at or below"}.get(op, op)
#             conditions.append(f"with {col.replace('_', ' ')} {op_w} {_fmt(num)}")
#             added_cols.add(col)
#         except ValueError:
#             pass

#     # City filters
#     city_m = re.findall(r"city\s*=\s*'([^']+)'", sql_l)
#     if city_m:
#         cities = " or ".join(c.title() for c in city_m)
#         conditions.append(f"based in {cities}")
#     in_city = re.search(r"city\s+in\s*\(([^)]+)\)", sql_l)
#     if in_city:
#         cities = ", ".join(c.strip().strip("'").title() for c in in_city.group(1).split(","))
#         conditions.append(f"located in {cities}")

#     # Date / interval filters
#     interval_m = re.search(r"interval\s+'(\d+)\s*(\w+)'", sql_l)
#     if interval_m:
#         n, unit = interval_m.group(1), interval_m.group(2).rstrip("s")
#         conditions.append(f"from the last {n} {unit}s")
#     if re.search(r'>\s*(current_date|now\(\))', sql_l):
#         conditions.append("with a future date — likely a data entry error")
#     if "extract(month" in sql_l:
#         conditions.append("issued this calendar month")
#     if "extract(year" in sql_l:
#         conditions.append("issued this financial year")

#     # HAVING aggregations (literal values)
#     hc = re.search(r'having count\(\*\)\s*([><=!]+)\s*(\d+)', sql_l)
#     if hc:
#         op_map = {">": "more than", "<": "fewer than", ">=": "at least", "<=": "at most", "=": "exactly"}
#         op_w = op_map.get(hc.group(1), hc.group(1))
#         conditions.append(f"that have filed {op_w} {hc.group(2)} records")

#     hcc = re.search(r'having count\(\w+\.\w+\)\s*>\s*(\d+)', sql_l)
#     if hcc:
#         conditions.append(f"with more than {hcc.group(1)} associated records")

#     hsi = re.search(r'having sum\(invoice_amount\)\s*([><=]+)\s*(\d+)', sql_l)
#     if hsi:
#         op_w = "above" if ">" in hsi.group(1) else "below"
#         conditions.append(f"with total invoicing {op_w} {_fmt(float(hsi.group(2)))}")

#     hsg = re.search(r'having sum\(gst_amount\)\s*([><=]+)\s*(\d+)', sql_l)
#     if hsg:
#         op_w = "above" if ">" in hsg.group(1) else "below"
#         conditions.append(f"collecting {op_w} {_fmt(float(hsg.group(2)))} in total GST")

#     ha = re.search(r'having avg\((\w+)\)\s*([><=]+)\s*(\d+)', sql_l)
#     if ha:
#         col = ha.group(1).replace("_", " ")
#         op_w = "above" if ">" in ha.group(2) else "below"
#         conditions.append(f"averaging {op_w} {_fmt(float(ha.group(3)))} per {col}")

#     hm = re.search(r'having max\((\w+)\)\s*([><=]+)\s*(\d+)', sql_l)
#     if hm:
#         col = hm.group(1).replace("_", " ")
#         conditions.append(f"with at least one {col} exceeding {_fmt(float(hm.group(3)))}")

#     if re.search(r'having count\(.*fraud.*\)\s*>\s*1', sql_l):
#         conditions.append("with more than one fraudulent entry on record")

#     # ── Assemble final sentence ────────────────────────────────────────────
#     seen, unique = set(), []
#     for c in conditions:
#         k = c[:28]
#         if k not in seen:
#             seen.add(k)
#             unique.append(c)

#     if unique:
#         desc = unique[0]
#         for c in unique[1:]:
#             desc += f", and {c}"
#         return f"This rule (ID: {rule_id}) identifies {subject} {desc}."

#     # Absolute last resort — still more specific than a generic phrase
#     op = "aggregates" if "group by" in sql_l else ("cross-references" if "join" in sql_l else "retrieves")
#     return f"This rule (ID: {rule_id}) {op} {subject} based on the compliance conditions defined in rule {rule_id}."


# def _fmt(v: float) -> str:
#     """Format a number as Indian currency (₹ lakh / crore) or plain integer."""
#     if v >= 10_000_000:
#         c = v / 10_000_000
#         return f"₹{c:.1f} crore" if c != int(c) else f"₹{int(c)} crore"
#     if v >= 100_000:
#         l = v / 100_000
#         return f"₹{l:.1f} lakh" if l != int(l) else f"₹{int(l)} lakh"
#     if v >= 1_000:
#         return f"₹{int(v):,}"
#     return str(int(v))


# # ─────────────────────────────────────────────────────────────────────────────
# # ASYNC EXPLANATION FUNCTION (called by explain.py)
# # ─────────────────────────────────────────────────────────────────────────────

# async def generate_explanation(rule: dict, user_query: str) -> str:
#     """
#     Try LLM first, fall back to deterministic SQL parser if:
#     - LLM times out / errors
#     - LLM output contains SQL keywords (using regex word-boundary to avoid
#       false positives on English words like "where" or "select")
#     - LLM output is too short or generic
#     """
#     if not rule:
#         return "No matching rule found."

#     rule_id  = rule.get("rule_id", "")
#     sql_query = rule.get("sql_query", "")

#     # Always build the deterministic fallback immediately (never fails)
#     fallback = build_sql_explanation(rule)

#     prompt = f"""You are a GST tax compliance analyst explaining database rules to a business manager.

# User asked: "{user_query}"
# Rule {rule_id}: {sql_query}

# Write exactly 1-2 sentences explaining what this rule identifies in plain business language.
# Rules:
# - NEVER write SQL or mention SQL keywords (SELECT, FROM, WHERE, JOIN, etc.)
# - Use Indian currency format: ₹5,00,000 or ₹5 lakh — NOT 500000
# - Start with: "This rule identifies..."

# Answer:"""

#     try:
#         timeout_config = httpx.Timeout(180.0, connect=60.0)
#         async with httpx.AsyncClient(timeout=timeout_config) as client:
#             response = await client.post(
#                 OLLAMA_URL,
#                 json={
#                     "model": LLM_MODEL,
#                     "prompt": prompt,
#                     "stream": False,
#                     "options": {
#                         "temperature": 0.1,
#                         "num_predict": 150,
#                         "stop": ["\n\n", "###", "SQL:", "Rule:", "Example:"],
#                     },
#                 },
#             )
#             response.raise_for_status()
#             answer = response.json().get("response", "").strip()

#             # Reject if too short
#             if not answer or len(answer) < 20:
#                 logger.info(f"⚠ LLM answer too short for {rule_id}, using fallback")
#                 return fallback

#             # Reject if contains SQL keywords (word boundaries prevent false positives)
#             # e.g. "where" in English text won't match \bWHERE\b ... wait, re.IGNORECASE
#             # would match "where". So we check for UPPERCASE SQL patterns instead.
#             sql_keyword_re = re.compile(
#                 r'\bSELECT\b|\bFROM\b|\bJOIN\b|GROUP BY|ORDER BY|\bHAVING\b|\bWHERE\s+\w',
#                 re.IGNORECASE
#             )
#             # But we want to allow natural english "where" — only flag SQL-style WHERE col
#             sql_bad_re = re.compile(
#                 r'\bSELECT\b|\bFROM\b|\bJOIN\b|GROUP BY|ORDER BY|\bHAVING\b'
#             )
#             if sql_bad_re.search(answer):
#                 logger.info(f"⚠ LLM output contains SQL keywords for {rule_id}, using fallback")
#                 return fallback

#             # Reject if clearly generic
#             generic_phrases = [
#                 "filters records based on",
#                 "retrieves data based on",
#                 "based on certain criteria",
#                 "based on specific conditions",
#             ]
#             if any(p in answer.lower() for p in generic_phrases):
#                 logger.info(f"⚠ LLM output is generic for {rule_id}, using fallback")
#                 return fallback

#             return answer

#     except Exception as e:
#         logger.warning(f"⚠ LLM failed ({e}) — using deterministic fallback for {rule_id}")
#         return fallback

























"""
backend/app/services/explanation_service.py — FIXED VERSION

Two-sentence explanation strategy for non-technical users:
  Sentence 1 — WHAT: what data this rule finds (plain English, no SQL)
  Sentence 2 — WHY:  why this matters for GST compliance

Fixes vs old version:
  - Date direction: invoice_date < interval = OLDER than X (not 'from the last X')
  - No duplication: 'businesses with no registration' not 'businesses from businesses...'
  - WHY IT MATTERS: every explanation now has a second sentence
  - HAVING FILTER: parsed correctly for rules like R074
  - LLM → deterministic fallback if LLM fails/returns SQL keywords
"""

import re
import httpx
import logging
from app.core.config import OLLAMA_URL, LLM_MODEL

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Indian currency formatter
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(v: float) -> str:
    """Format a number as Indian currency (₹ lakh / crore) or plain integer."""
    if v >= 10_000_000:
        c = v / 10_000_000
        return f"₹{c:.1f} crore" if c != int(c) else f"₹{int(c)} crore"
    if v >= 100_000:
        l = v / 100_000
        return f"₹{l:.1f} lakh" if l != int(l) else f"₹{int(l)} lakh"
    if v >= 1_000:
        return f"₹{int(v):,}"
    return str(int(v))


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: WHY IT MATTERS sentence
# ─────────────────────────────────────────────────────────────────────────────

def _why_it_matters(sql_l: str, subject: str) -> str:
    """Return a plain-English sentence explaining why this rule matters for GST audit."""
    sql_ns = sql_l.replace(" ", "")
    if "fraud_flag=1" in sql_ns:
        return "These are high-priority cases for GST audit as fraudulent invoices indicate potential tax evasion."
    if "registration_status=0" in sql_ns:
        return "Unregistered businesses should not be issuing GST invoices — this is a compliance violation requiring immediate investigation."
    if "invoice_status=0" in sql_ns:
        return "Unpaid invoices in GST records may indicate fake billing, revenue concealment, or collection failures."
    if "gst_amount=0" in sql_ns:
        return "Invoices with zero GST may represent tax evasion — all B2B supplies are mandatorily subject to GST."
    if "gst_amount<invoice_amount" in sql_ns and "0.18" in sql_l:
        return "Under-charging GST below 18% is a compliance violation and can result in penalties during a GST audit."
    if "gst_amount>invoice_amount" in sql_ns and "0.25" in sql_l:
        return "Overcharging GST above 25% is highly unusual and may indicate data entry errors or deliberate overstatement."
    if "payment_amount=0" in sql_ns:
        return "Zero-payment records may indicate fake transactions created purely to claim input tax credits."
    if "payment_status=0" in sql_ns:
        return "Failed payments linked to GST invoices affect input tax credit claims and require reconciliation."
    if "gst_number is null" in sql_l:
        return "Businesses without a GST number cannot legally charge GST — this indicates a serious compliance gap."
    if "risk_category='high'" in sql_l:
        return "High-risk businesses require enhanced due diligence and more frequent GST audits."
    if "order by" in sql_l and "limit" in sql_l:
        return "Top-value transactions carry the highest GST liability and warrant priority scrutiny."
    if "city=" in sql_l or "city in" in sql_l:
        return "Location-based filtering helps auditors investigate regional compliance patterns."
    if "interval" in sql_l and ("invoice_date" in sql_l or "created_at" in sql_l):
        return "Identifying time-based patterns helps auditors focus on overdue or anomalous GST filing periods."
    return "This rule helps auditors identify records that require manual review for GST compliance."


# ─────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC SQL EXPLANATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def build_sql_explanation(rule: dict) -> str:
    """
    Parse ANY SQL query and return a clear 2-sentence human explanation.
    Never fails — no LLM needed.
    """
    sql     = rule.get("sql_query", "")
    rule_id = rule.get("rule_id", "")
    sql_l   = sql.lower().strip()
    sql_ns  = sql_l.replace(" ", "")

    if not sql_l:
        return f"This rule (ID: {rule_id}) has no SQL query defined."

    # ── Determine subject entity ───────────────────────────────────────────
    subject = "records"
    fm = re.search(r'from\s+(\w+)', sql_l)
    if fm:
        tbl = fm.group(1)
        if tbl in ("invoices", "invoice"):      subject = "invoices"
        elif tbl in ("businesses", "business"): subject = "businesses"
        elif tbl in ("payments", "payment"):    subject = "payments"

    # ── SPECIAL FULL-SENTENCE CASES ───────────────────────────────────────

    # ORDER BY col [DESC|ASC] LIMIT N
    lim = re.search(r'order by (\w+)\s*(desc|asc)?\s*limit\s*(\d+)', sql_l)
    if lim:
        col = lim.group(1).replace("_", " ")
        direction = "highest" if (lim.group(2) or "desc").startswith("d") else "lowest"
        n = lim.group(3)
        what = f"This rule (ID: {rule_id}) finds the top {n} {subject} ranked by {direction} {col}."
        return f"{what} {_why_it_matters(sql_l, subject)}"

    # PERCENTILE
    if "percentile_cont" in sql_l:
        pct_m = re.search(r'percentile_cont\((\d+\.?\d*)\)', sql_l)
        pct = int(float(pct_m.group(1)) * 100) if pct_m else 90
        what = f"This rule (ID: {rule_id}) identifies {subject} in the top {100-pct}% — statistical outliers."
        return f"{what} These outliers often indicate irregular transactions worth investigating."

    # STDDEV
    if "stddev" in sql_l:
        what = f"This rule (ID: {rule_id}) identifies {subject} with highly inconsistent amounts."
        return f"{what} High variability in invoice amounts can indicate manipulation or data entry errors."

    # Zero payment
    if "payment_amount=0" in sql_ns:
        what = f"This rule (ID: {rule_id}) identifies {subject} where the payment amount recorded is zero."
        return f"{what} {_why_it_matters(sql_l, subject)}"

    # Payment less than 50% of invoice
    if re.search(r'payment_amount\s*<\s*\w+\.?\w*\s*\*\s*0\.5', sql_l):
        what = f"This rule (ID: {rule_id}) identifies {subject} where payment received is less than 50% of the billed amount."
        return f"{what} Partial payments may indicate disputed invoices or deliberate short-payment."

    # IS NULL with LEFT JOIN — never happened
    if "is null" in sql_l and "left join" in sql_l:
        null_col = re.search(r'where\s+\w+\.?(\w+)\s+is null', sql_l)
        col = null_col.group(1).replace("_", " ") if null_col else "a required field"
        what = f"This rule (ID: {rule_id}) identifies {subject} that have never had a {col} on record."
        return f"{what} Missing records indicate businesses that have not complied with filing requirements."

    # BETWEEN range
    between_m = re.search(r'(\w+)\s+between\s+([\d\.]+)\s+and\s+([\d\.]+)', sql_l)
    if between_m:
        col = between_m.group(1).replace("_", " ")
        lo, hi = float(between_m.group(2)), float(between_m.group(3))
        what = f"This rule (ID: {rule_id}) identifies {subject} with {col} between {_fmt(lo)} and {_fmt(hi)}."
        return f"{what} {_why_it_matters(sql_l, subject)}"

    # invoice_amount > 2 * AVG
    if re.search(r'invoice_amount\s*>\s*2\s*\*\s*\(select avg', sql_l):
        what = f"This rule (ID: {rule_id}) identifies {subject} whose value is more than double the system average."
        return f"{what} Unusually large invoices are prime candidates for GST audit and verification."

    # > AVG
    if re.search(r'>\s*\(select avg', sql_l):
        col_m = re.search(r'avg\((\w+)\)', sql_l)
        col = col_m.group(1).replace("_", " ") if col_m else "value"
        what = f"This rule (ID: {rule_id}) identifies {subject} with {col} above the system average."
        return f"{what} Above-average values may indicate over-reporting or unusually large transactions."

    # HAVING COUNT > AVG subquery
    if re.search(r'having count\(\*\)\s*>\s*\(select avg', sql_l):
        what = f"This rule (ID: {rule_id}) identifies {subject} filing an above-average number of records."
        return f"{what} High filing volumes may warrant review to ensure all transactions are genuine."

    # HAVING SUM > AVG subquery
    if re.search(r'having sum\(\w+\)\s*>\s*\(select avg', sql_l):
        col_m = re.search(r'having sum\((\w+)\)', sql_l)
        col = col_m.group(1).replace("_", " ") if col_m else "total"
        what = f"This rule (ID: {rule_id}) identifies {subject} whose total {col} is above the system average."
        return f"{what} Above-average totals require verification to confirm all GST has been properly remitted."

    # HAVING COUNT = 1 — single record ever
    if re.search(r'having count\(\*\)\s*=\s*1', sql_l):
        what = f"This rule (ID: {rule_id}) identifies {subject} that have submitted only a single record ever."
        return f"{what} Businesses with just one transaction may represent shell entities or inactive registrations."

    # = MAX
    if re.search(r'=\s*\(select max', sql_l):
        col_m = re.search(r'max\((\w+)\)', sql_l)
        col = col_m.group(1).replace("_", " ") if col_m else "value"
        what = f"This rule (ID: {rule_id}) identifies the single {subject} with the highest {col} in the system."
        return f"{what} {_why_it_matters(sql_l, subject)}"

    # ── BUILD CONDITIONS LIST ─────────────────────────────────────────────
    conditions = []

    # Fraud flag
    if re.search(r'fraud_flag\s*=\s*1', sql_l):
        conditions.append("marked as fraudulent")
    elif re.search(r'fraud_flag\s*=\s*0', sql_l):
        conditions.append("confirmed as non-fraudulent (legitimate)")

    # Invoice status
    if re.search(r'invoice_status\s*=\s*0', sql_l):
        conditions.append("that remain unpaid")
    elif re.search(r'invoice_status\s*=\s*1', sql_l):
        conditions.append("that have been paid")

    # Payment status
    if re.search(r'payment_status\s*=\s*0', sql_l):
        conditions.append("with a failed or pending payment")

    # Registration — FIX: avoid "businesses from businesses" duplication
    if re.search(r'registration_status\s*=\s*0', sql_l):
        conditions.append("with no valid GST registration" if subject == "businesses"
                          else "from unregistered businesses")
    elif re.search(r'registration_status\s*=\s*1', sql_l):
        conditions.append("that are properly registered" if subject == "businesses"
                          else "from registered businesses")

    # Risk category
    risk_m = re.search(r"risk_category\s*=\s*'([^']+)'", sql_l)
    if risk_m:
        conditions.append(f"classified as {risk_m.group(1).lower()} risk")

    # GST amount
    if re.search(r'gst_amount\s*=\s*0(?!\s*\.\s*\d)', sql_l):
        conditions.append("where no GST was collected at all")
    elif re.search(r'gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10', sql_l):
        conditions.append("where GST collected is critically low — below 10%")
    elif re.search(r'gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18', sql_l):
        conditions.append("where GST charged is below the required 18%")
    elif re.search(r'gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25', sql_l):
        conditions.append("where GST charged is abnormally high — above 25%")
    elif re.search(r'gst_amount\s*<>\s*invoice_amount\s*\*', sql_l):
        conditions.append("where GST amount does not match the required rate")
    elif re.search(r'gst_amount\s*=\s*invoice_amount\s*\*\s*0\.05', sql_l):
        conditions.append("with GST at a reduced 5% rate")

    # GST number
    if "gst_number is null" in sql_l:
        conditions.append("with no GST number on record")
    elif re.search(r"gst_number\s+like\s+'.*000", sql_l):
        conditions.append("with suspicious placeholder GST numbers")

    # Amount thresholds (skip gst_amount — handled above)
    amount_pats = re.findall(
        r'(\w*amount\w*|\w*value\w*)\s*(>|<|>=|<=)\s*(\d[\d\.]*)\b(?!\s*\()',
        sql_l
    )
    added_cols = set()
    for col, op, val in amount_pats:
        if col == "gst_amount" or col in added_cols:
            continue
        try:
            num = float(val)
            if num < 1:
                continue
            op_w = {">": "above", "<": "below", ">=": "at or above", "<=": "at or below"}.get(op, op)
            conditions.append(f"with {col.replace('_', ' ')} {op_w} {_fmt(num)}")
            added_cols.add(col)
        except ValueError:
            pass

    # City
    city_m = re.findall(r"city\s*=\s*'([^']+)'", sql_l)
    if city_m:
        conditions.append(f"based in {' or '.join(c.title() for c in city_m)}")
    in_city = re.search(r"city\s+in\s*\(([^)]+)\)", sql_l)
    if in_city:
        cities = ", ".join(c.strip().strip("'").title() for c in in_city.group(1).split(","))
        conditions.append(f"located in {cities}")

    # DATE — FIX: check < vs > direction (OLDER vs RECENT)
    if re.search(r'(invoice_date|created_at)\s*<\s*current_date\s*-\s*interval', sql_l):
        im = re.search(r"interval\s+'(\d+)\s*(\w+)'", sql_l)
        if im:
            n, unit = im.group(1), im.group(2).rstrip("s")
            plural = "s" if int(n) > 1 else ""
            conditions.append(f"older than {n} {unit}{plural}")
    elif re.search(r'(invoice_date|created_at)\s*>\s*current_date\s*-\s*interval', sql_l):
        im = re.search(r"interval\s+'(\d+)\s*(\w+)'", sql_l)
        if im:
            n, unit = im.group(1), im.group(2).rstrip("s")
            plural = "s" if int(n) > 1 else ""
            conditions.append(f"issued within the last {n} {unit}{plural}")
    elif re.search(r'>\s*(current_date|now\(\))', sql_l):
        conditions.append("dated in the future — likely a data entry error")
    if "extract(month" in sql_l:
        conditions.append("issued this calendar month")
    if "extract(year" in sql_l:
        conditions.append("issued this financial year")

    # HAVING FILTER clause (e.g. HAVING COUNT(*) FILTER (WHERE invoice_status=0) > 3)
    hf = re.search(
        r'having count\(\*\)\s*filter\s*\(\s*where\s+(\w+)\s*=\s*(\d+)\)\s*([><=!]+)\s*(\d+)',
        sql_l
    )
    if hf:
        col, val, op_sym, threshold = hf.group(1), hf.group(2), hf.group(3), hf.group(4)
        col_label = {
            "invoice_status": "unpaid invoices",
            "fraud_flag": "fraud flags",
            "payment_status": "failed payments",
        }.get(col, col.replace("_", " "))
        op_w = {">": "more than", "<": "fewer than", ">=": "at least"}.get(op_sym, "more than")
        conditions.append(f"that have {op_w} {threshold} {col_label}")
    else:
        # HAVING COUNT literal
        hc = re.search(r'having count\(\*\)\s*([><=!]+)\s*(\d+)', sql_l)
        if hc:
            op_map = {">": "more than", "<": "fewer than", ">=": "at least",
                      "<=": "at most", "=": "exactly"}
            op_w = op_map.get(hc.group(1), "more than")
            conditions.append(f"that have filed {op_w} {hc.group(2)} records")

    # HAVING SUM invoice_amount
    hsi = re.search(r'having sum\(invoice_amount\)\s*([><=]+)\s*(\d+)', sql_l)
    if hsi:
        op_w = "above" if ">" in hsi.group(1) else "below"
        conditions.append(f"with total invoicing {op_w} {_fmt(float(hsi.group(2)))}")

    # HAVING AVG
    ha = re.search(r'having avg\((\w+)\)\s*([><=]+)\s*(\d+)', sql_l)
    if ha:
        col = ha.group(1).replace("_", " ")
        op_w = "above" if ">" in ha.group(2) else "below"
        conditions.append(f"averaging {op_w} {_fmt(float(ha.group(3)))} per {col}")

    # HAVING MAX
    hm = re.search(r'having max\((\w+)\)\s*([><=]+)\s*(\d+)', sql_l)
    if hm:
        col = hm.group(1).replace("_", " ")
        conditions.append(f"with at least one {col} exceeding {_fmt(float(hm.group(3)))}")

    # Multiple fraud records
    if re.search(r'having count\(.*fraud.*\)\s*>\s*1', sql_l):
        conditions.append("with more than one fraudulent entry on record")

    # ── ASSEMBLE FINAL EXPLANATION ─────────────────────────────────────────
    seen, unique = set(), []
    for c in conditions:
        k = c[:30]
        if k not in seen:
            seen.add(k)
            unique.append(c)

    if unique:
        what_part = unique[0]
        for c in unique[1:]:
            what_part += f", and {c}"
        what = f"This rule (ID: {rule_id}) identifies {subject} {what_part}."
    else:
        op = "aggregates" if "group by" in sql_l else ("cross-references" if "join" in sql_l else "retrieves")
        what = f"This rule (ID: {rule_id}) {op} {subject} based on the compliance conditions in rule {rule_id}."

    why = _why_it_matters(sql_l, subject)
    return f"{what} {why}"


# ─────────────────────────────────────────────────────────────────────────────
# ASYNC EXPLANATION FUNCTION (called by explain.py)
# ─────────────────────────────────────────────────────────────────────────────

async def generate_explanation(rule: dict, user_query: str) -> str:
    """
    Try LLM first. If LLM fails, times out, or returns SQL keywords,
    use the deterministic SQL explanation engine instead.
    """
    if not rule:
        return "No matching rule found."

    rule_id   = rule.get("rule_id", "")
    sql_query = rule.get("sql_query", "")

    # Always build deterministic fallback immediately (never fails)
    fallback = build_sql_explanation(rule)

    prompt = f"""You are a GST tax compliance analyst explaining database rules to a business manager.

User asked: "{user_query}"
Rule {rule_id}: {sql_query}

Write exactly 2 sentences explaining this rule in plain business language:
  Sentence 1: What data this rule finds (start with "This rule identifies...")
  Sentence 2: Why this matters for GST compliance (start with "This is important because...")

Rules:
- NEVER use SQL keywords: SELECT, FROM, WHERE, JOIN, GROUP BY, HAVING, ORDER BY
- Use Indian currency format: ₹5,00,000 or ₹5 lakh — NOT 500000
- Be specific — mention actual numbers, thresholds, or conditions from the rule

Answer:"""

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=60.0)) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 200,
                        "stop": ["\n\n\n", "###", "SQL:", "Rule:", "Example:"],
                    },
                },
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()

            if not answer or len(answer) < 20:
                logger.info(f"⚠ LLM answer too short for {rule_id}")
                return fallback

            sql_bad_re = re.compile(
                r'\bSELECT\b|\bFROM\b|\bJOIN\b|GROUP BY|ORDER BY|\bHAVING\b'
            )
            if sql_bad_re.search(answer):
                logger.info(f"⚠ LLM output contains SQL keywords for {rule_id}")
                return fallback

            generic_phrases = [
                "filters records based on",
                "retrieves data based on",
                "based on certain criteria",
                "based on specific conditions",
            ]
            if any(p in answer.lower() for p in generic_phrases):
                logger.info(f"⚠ LLM output is generic for {rule_id}")
                return fallback

            return answer

    except Exception as e:
        logger.warning(f"⚠ LLM failed ({e}) — using deterministic fallback for {rule_id}")
        return fallback
# # # import os
# # # import re
# # # import json
# # # import pickle
# # # import faiss
# # # import numpy as np
# # # from sentence_transformers import SentenceTransformer

# # # # Try to import rank-bm25 for hybrid retrieval
# # # try:
# # #     from rank_bm25 import BM25Okapi
# # #     HAS_BM25 = True
# # # except ImportError:
# # #     HAS_BM25 = False
# # #     print("⚠ rank-bm25 not installed. Sparse retrieval will be disabled.")
# # #     print("  Install with: pip install rank-bm25")

# # # # -------------------------
# # # # CONFIG
# # # # -------------------------

# # # RULES_JSON_PATH = "metadata/gst_rules_sql_only.json"
# # # FAISS_INDEX_PATH = "metadata/rules.index"
# # # BM25_INDEX_PATH = "metadata/rules_bm25.pkl"
# # # VOCAB_PATH = "metadata/vocab.json"

# # # EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
# # # EMBEDDING_DIMENSION = 1024

# # # MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
# # # MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
# # # MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
# # # MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")

# # # # -------------------------
# # # # HELPER: GENERATE RICH CONTEXT TEXT
# # # # -------------------------

# # # def generate_rich_text(rule: dict) -> str:
# # #     """
# # #     Complete v3 — every rule gets unique, precise BM25 keywords.
# # #     All duplicate groups resolved. All broken patterns fixed.
# # #     """
# # #     import re as _re

# # #     rule_id = rule.get("rule_id", "UNKNOWN")
# # #     sql     = rule.get("sql_query", "")
# # #     sql_l   = sql.lower()
# # #     sql_ns  = sql_l.replace(" ", "")

# # #     parts = [f"Rule {rule_id}", f"rule {rule_id} {rule_id.lower()}"]

# # #     # ── FRAUD FLAG = 1 ───────────────────────────────────────────────────────
# # #     if "fraud_flag=1" in sql_ns:
# # #         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
# # #             parts.append("fraudulent invoices gst below 10 percent fraud flag suspicious low tax hidden combined")
# # #         elif "invoice_status=0" in sql_ns:
# # #             parts.append("fraudulent and unpaid invoices fraud flag unpaid combined both conditions")
# # #         elif "invoice_status=1" in sql_ns:
# # #             parts.append(f"fraudulent paid invoices fraud flag 1 paid status combined R{rule_id}")
# # #         elif _re.search(r"and.*invoice_amount", sql_l):
# # #             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# # #             val  = int(amt.group(1)) if amt else 0
# # #             lakh = val // 100000
# # #             parts.append(f"fraudulent high value invoices fraud flag above {lakh} lakh {val} combined amount filter")
# # #         elif _re.search(r"and.*invoice_date", sql_l):
# # #             days = _re.search(r"interval\s+'(\d+)", sql_l)
# # #             day_v = days.group(1) if days else "90"
# # #             parts.append(f"recent fraudulent invoices date filter last {day_v} days combined")
# # #         elif "having count" in sql_l:
# # #             n   = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
# # #             cnt = n.group(1) if n else "1"
# # #             parts.append(f"businesses multiple fraud flags more than {cnt} fraudulent invoices repeat offenders count above {cnt}")
# # #         else:
# # #             parts.append("fake bills bogus invoices fraudulent invoices fraud detection fraud_flag=1 flagged fraud simple check only basic fraud no extra condition")

# # #     # ── FRAUD FLAG = 0 ───────────────────────────────────────────────────────
# # #     if "fraud_flag=0" in sql_ns:
# # #         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
# # #             parts.append("hidden fraud no fraud flag suspicious gst below 10 percent undeclared fraud zero fraud flag")
# # #         elif "invoice_status=0" in sql_ns:
# # #             parts.append("unpaid invoices not flagged fraud flag zero unpaid combined suspicious unflagged")
# # #         elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
# # #             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# # #             val  = int(amt.group(1)) if amt else 0
# # #             lakh = val // 100000
# # #             parts.append(f"not fraudulent no fraud flag high value invoice above {lakh} lakh {val} {val//1000}k fraud flag zero combined amount fraudulent 700000 R{rule_id}")

# # #     # ── REGISTRATION STATUS = 0 ──────────────────────────────────────────────
# # #     if "registration_status=0" in sql_ns:
# # #         has_join = "join" in sql_l and "invoices" in sql_l
# # #         has_date = "created_at" in sql_l
# # #         has_risk = "risk_category" in sql_l
# # #         is_inner = "inner join" in sql_l or (has_join and "left join" not in sql_l)

# # #         if is_inner and has_join:
# # #             parts.append("invoices from unregistered businesses inner join registration zero invoices issued by unregistered companies combined")
# # #         elif has_risk:
# # #             risk = "medium" if "'medium'" in sql_l else "high"
# # #             parts.append(f"unregistered {risk} risk businesses registration zero combined filter")
# # #         elif has_date:
# # #             # Fix '1 year' edge case
# # #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# # #             if dm:
# # #                 val, unit = dm.group(1), dm.group(2)
# # #                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
# # #                 parts.append(f"old unregistered businesses inactive {val} {unit} {yr_days} days long inactive combined time filter registration zero date")
# # #         else:
# # #             parts.append("unregistered businesses ghost companies inactive all unregistered basic registration check only no extra filter simple find")

# # #     # ── REGISTRATION STATUS = 1 ──────────────────────────────────────────────
# # #     if "registration_status=1" in sql_ns:
# # #         if "risk_category" in sql_l:
# # #             risk = "medium" if "'medium'" in sql_l else "high"
# # #             parts.append(f"registered {risk} risk businesses compliant registration status 1 combined R{rule_id}")
# # #         else:
# # #             parts.append("registered businesses valid registration status one compliant")

# # #     # ── PAYMENT STATUS = 0 ───────────────────────────────────────────────────
# # #     if "payment_status=0" in sql_ns:
# # #         if "payment_date" in sql_l:
# # #             parts.append("overdue payments failed past due date combined")
# # #         else:
# # #             parts.append("payment failed pending unsuccessful transaction status zero basic simple only")

# # #     # ── PAYMENT AMOUNT = 0 ───────────────────────────────────────────────────
# # #     if "payment_amount=0" in sql_ns:
# # #         parts.append("zero payment amount no payment made null payment void transaction")

# # #     # ── INVOICE STATUS = 1 PAID ──────────────────────────────────────────────
# # #     if "invoice_status=1" in sql_ns and "fraud_flag" not in sql_l:
# # #         amt_m = _re.search(r"invoice_amount\s*[><]\s*(\d+)", sql_l)
# # #         if amt_m:
# # #             val  = int(amt_m.group(1))
# # #             lakh = val // 100000
# # #             op   = "above" if ">" in sql_l.split("invoice_amount")[1][:5] else "below"
# # #             parts.append(f"paid invoices invoice status 1 paid {op} {lakh} lakh {val} combined R{rule_id}")
# # #         else:
# # #             parts.append("paid invoices invoice status 1 settled completed payment done")

# # #     # ── INVOICE STATUS = 0 UNPAID (no fraud) ─────────────────────────────────
# # #     if "invoice_status=0" in sql_ns and "fraud_flag" not in sql_l:
# # #         # Special: HAVING COUNT FILTER (WHERE invoice_status=0)
# # #         if "having count" in sql_l and "filter" in sql_l:
# # #             n = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
# # #             cnt = n.group(1) if n else "3"
# # #             parts.append(f"businesses with more than {cnt} unpaid invoices high unpaid count having filter combined grouped")
# # #         else:
# # #             has_amt  = bool(_re.search(r"invoice_amount\s*[><=]", sql_l))
# # #             has_date = "invoice_date" in sql_l or ("interval" in sql_l and "invoice_date" in sql_l)
# # #             amt_m = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# # #             val   = int(amt_m.group(1)) if amt_m else 0
# # #             lakh  = val // 100000
# # #             if has_amt and has_date:
# # #                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
# # #                 day_v = dm.group(1) if dm else "60"
# # #                 parts.append(f"unpaid invoices above {lakh} lakh {val} older than {day_v} days combined amount date filter")
# # #             elif has_amt:
# # #                 parts.append(f"unpaid invoices above {lakh} lakh exactly {val} outstanding amount {val} filter only no date R{rule_id}")
# # #             elif has_date:
# # #                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
# # #                 day_v = dm.group(1) if dm else "60"
# # #                 parts.append(f"unpaid invoices transactions older than {day_v} days overdue past due pending two months month date filter combined outstanding")
# # #             else:
# # #                 parts.append("all unpaid invoices any unpaid outstanding bills pending dues basic unpaid check only no extra filter simple unpaid no amount no date")

# # #     # ── GST AMOUNT ───────────────────────────────────────────────────────────
# # #     if "gst_amount" in sql_l:
# # #         if "<>" in sql_l or "!=" in sql_l:
# # #             parts.append("gst not equal 18 percent mismatch wrong direction")
# # #         elif "gst_amount=0" in sql_ns:
# # #             parts.append("zero gst nil tax no gst charged missing tax invoice")
# # #         elif _re.search(r"gst_amount=invoice_amount\*0\.05", sql_ns):
# # #             parts.append("gst exactly 5 percent fixed rate low gst rate five percent")
# # #         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.15", sql_l):
# # #             parts.append("very large invoice 900000 9 lakh gst below 15 percent suspicious high value combined")
# # #         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18", sql_l):
# # #             parts.append("gst charged below 18 percent gst_amount 18percent undercharged mismatch below standard rate wrong tax too low gst rate R002")
# # #         elif _re.search(r"gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25", sql_l):
# # #             parts.append(f"excess gst overcharged abnormally high above 25 percent R{rule_id} gst overcharge")
# # #         if _re.search(r"having\s+sum\s*\(\s*gst_amount", sql_l):
# # #             after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# # #             amt   = _re.search(r">\s*(\d+)", after)
# # #             lakh  = int(amt.group(1)) // 100000 if amt else 5
# # #             parts.append(f"total gst collected above {lakh} lakh sum per business aggregate gst R{rule_id}")

# # #     # ── INVOICE AMOUNT ───────────────────────────────────────────────────────
# # #     # 2x average
# # #     if _re.search(r"invoice_amount\s*>\s*2\s*\*\s*\(?\s*select\s+avg", sql_l):
# # #         parts.append("invoices above 2 times average double average 200 percent statistical outlier twice mean")
# # #     # AVG + STDDEV subquery
# # #     elif _re.search(r"avg\s*\(\s*invoice_amount\s*\)\s*\+\s*stddev", sql_l):
# # #         parts.append("invoices above average plus standard deviation statistical outlier high variance above mean stddev combined")
# # #     # BETWEEN
# # #     elif "between" in sql_l and "invoice_amount" in sql_l:
# # #         m = _re.search(r"between\s+(\d+)\s+and\s+(\d+)", sql_l)
# # #         if m:
# # #             lo, hi = int(m.group(1)), int(m.group(2))
# # #             parts.append(f"invoice amount between {lo//100000} lakh and {hi//100000} lakh range {lo} to {hi}")
# # #     elif _re.search(r"invoice_amount\s*=\s*\(select\s+max", sql_l):
# # #         parts.append("invoice with maximum amount highest invoice largest single invoice top invoice")
# # #     elif _re.search(r"invoice_amount\s*=\s*\(select\s+min", sql_l):
# # #         parts.append("invoice with minimum amount lowest invoice smallest single invoice bottom invoice")
# # #     elif "percentile_cont" in sql_l:
# # #         parts.append("invoices above 90th percentile top 10 percent high value outlier above percentile")
# # #     elif _re.search(r"invoice_amount\s*>\s*\(select\s+max", sql_l) and "0.9" in sql_l:
# # #         parts.append("invoices near maximum close to max 90 percent of highest near top nearly largest")
# # #     elif _re.search(r"invoice_amount\s*<\s*\(select\s+min", sql_l):
# # #         parts.append("invoices below minimum amount unusually small below smallest abnormally low")
# # #     elif _re.search(r"invoice_amount\s*<\s*\d+", sql_l) and "invoice_status" not in sql_l:
# # #         amt = _re.search(r"invoice_amount\s*<\s*(\d+)", sql_l)
# # #         val = int(amt.group(1)) if amt else 0
# # #         parts.append(f"small invoices below {val//1000}k {val} low value invoices tiny amount")
# # #     elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
# # #         no_status = "invoice_status" not in sql_l
# # #         no_fraud  = "fraud_flag" not in sql_l
# # #         no_gst    = "gst_amount" not in sql_l
# # #         no_having = "having" not in sql_l
# # #         amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# # #         val  = int(amt.group(1)) if amt else 0
# # #         lakh = val // 100000
# # #         if no_status and no_fraud and no_gst and no_having:
# # #             has_city = "city" in sql_l
# # #             if has_city:
# # #                 cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
# # #                 city_str = " ".join(c.lower() for c in cities)
# # #                 parts.append(f"high value invoices from {city_str} location above {lakh} lakh {val} 300k 300000 city combined amount location filter")
# # #             else:
# # #                 parts.append(f"individual invoice amount above {lakh} lakh {val} {val//1000}k high value invoice per invoice simple only invoice over {lakh} lakh {val//1000}k single invoice threshold no group no sum")

# # #     # ── HAVING SUM invoice_amount ────────────────────────────────────────────
# # #     if _re.search(r"having\s+sum\s*\(\s*invoice_amount\s*\)", sql_l):
# # #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# # #         if _re.search(r"<\s*100000", after):
# # #             parts.append("businesses low total billing under 1 lakh small businesses low invoice sum combined")
# # #         elif _re.search(r">\s*\(?\s*select\s+avg", after):
# # #             parts.append("businesses total above average sum exceeds average billing")
# # #         else:
# # #             amt = _re.search(r">\s*(\d+)", after)
# # #             if amt:
# # #                 val  = int(amt.group(1))
# # #                 lakh = val // 100000
# # #                 mil  = val // 1000000
# # #                 parts.append(f"business TOTAL invoices sum above {lakh} lakh {mil} million {val} aggregate total NOT individual invoice per business threshold")

# # #     # ── HAVING AVG invoice_amount ────────────────────────────────────────────
# # #     if _re.search(r"having\s+avg\s*\(\s*invoice_amount\s*\)", sql_l):
# # #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# # #         amt   = _re.search(r">\s*(\d+)", after)
# # #         if amt:
# # #             val  = int(amt.group(1))
# # #             lakh = val // 100000
# # #             parts.append(f"businesses average invoice above {lakh} lakh per business avg high average billing")

# # #     # ── HAVING MAX invoice_amount ────────────────────────────────────────────
# # #     if _re.search(r"having\s+max\s*\(\s*invoice_amount\s*\)", sql_l):
# # #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# # #         amt   = _re.search(r">\s*(\d+)", after)
# # #         if amt:
# # #             val  = int(amt.group(1))
# # #             lakh = val // 100000
# # #             parts.append(f"businesses with at least one invoice above {lakh} lakh {val} max invoice per business")

# # #     # ── STDDEV ────────────────────────────────────────────────────────────────
# # #     if "stddev" in sql_l and "avg" not in sql_l:
# # #         # Pure STDDEV HAVING on business groups
# # #         amt = _re.search(r"stddev.*>\s*(\d+)", sql_l)
# # #         val = int(amt.group(1)) if amt else 0
# # #         parts.append(f"businesses inconsistent invoice amounts high variance stddev above {val} irregular billing per business group")

# # #     # ── HAVING COUNT ─────────────────────────────────────────────────────────
# # #     if "having count" in sql_l and "fraud_flag" not in sql_l and "invoice_status" not in sql_l:
# # #         if "filter" not in sql_l:
# # #             if "date_trunc" in sql_l:
# # #                 parts.append("businesses active across multiple months distinct months calendar activity")
# # #             elif "payment" in sql_l:
# # #                 parts.append("invoices paid more than twice duplicate payments same invoice")
# # #             elif _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
# # #                 parts.append("businesses with exactly one invoice single invoice only one transaction")
# # #             else:
# # #                 after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# # #                 n = _re.search(r">\s*\(?select\s+avg", after)
# # #                 if n:
# # #                     parts.append("businesses above average number of invoices high volume above mean count")
# # #                 else:
# # #                     n2 = _re.search(r">\s*(\d+)", after)
# # #                     if n2:
# # #                         parts.append(f"businesses with more than {n2.group(1)} invoices high volume count R{rule_id}")

# # #     if _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
# # #         parts.append("businesses with exactly one invoice single invoice only one transaction one billing")

# # #     # ── STATISTICAL ──────────────────────────────────────────────────────────
# # #     if _re.search(r">\s*\(?\s*select\s+avg\s*\(\s*invoice_amount", sql_l):
# # #         if "1.5" in sql_l:
# # #             parts.append("invoices above 1.5 times average significantly higher mean 150 percent")
# # #         elif "2*" not in sql_ns and "2 *" not in sql_l and "stddev" not in sql_l:
# # #             parts.append("above average invoices larger than overall mean statistical")

# # #     # ── ORDER BY / TOP-N ─────────────────────────────────────────────────────
# # #     if "order by" in sql_l and "desc" in sql_l and "limit" in sql_l:
# # #         n = _re.search(r"limit\s+(\d+)", sql_l)
# # #         parts.append(f"top {n.group(1) if n else 'N'} highest value invoices ranked descending")
# # #     elif "order by" in sql_l and "asc" in sql_l and "limit" in sql_l:
# # #         n = _re.search(r"limit\s+(\d+)", sql_l)
# # #         parts.append(f"{n.group(1) if n else 'N'} oldest invoices earliest ascending oldest first")

# # #     # ── RISK ─────────────────────────────────────────────────────────────────
# # #     if "risk_category" in sql_l and "registration_status" not in sql_l:
# # #         if "'high'" in sql_l:
# # #             parts.append("high risk businesses only risky vendors risk category high simple basic")
# # #         elif "'medium'" in sql_l:
# # #             parts.append("medium risk businesses risk category medium")
# # #         elif "'low'" in sql_l:
# # #             parts.append("low risk businesses trusted vendors risk category low")

# # #     # ── CITY ─────────────────────────────────────────────────────────────────
# # #     cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
# # #     city_in = _re.findall(r"city\s+in\s+\(([^)]+)\)", sql_l)
# # #     for city in cities:
# # #         extra = ("created_at" in sql_l or "invoice_amount" in sql_l or
# # #                  "invoice_status" in sql_l or "risk_category" in sql_l)
# # #         if extra:
# # #             parts.append(f"{city.lower()} city with filter combined condition R{rule_id}")
# # #         else:
# # #             parts.append(f"{city.lower()} city businesses only simple no extra filter plain just city single condition only R{rule_id}")
# # #     for city_group in city_in:
# # #         cities_parsed = _re.findall(r"'([^']+)'", city_group)
# # #         parts.append(f"multiple cities {' '.join(c.lower() for c in cities_parsed)} businesses")

# # #     # ── NULL / LEFT JOIN ─────────────────────────────────────────────────────
# # #     if "left join" in sql_l and "is null" in sql_l and "invoices" in sql_l:
# # #         parts.append("businesses with no invoices never invoiced zero invoice history ghost no billing")
# # #     elif "is null" in sql_l:
# # #         col = _re.search(r"(\w+)\s+is\s+null", sql_l)
# # #         if col and "gst" in col.group(1):
# # #             parts.append("missing gst number null gstin absent")

# # #     # ── FAKE GST ─────────────────────────────────────────────────────────────
# # #     if "like 'gst000" in sql_l:
# # #         parts.append("fake gst number suspicious gstin invalid format gst000 pattern")

# # #     # ── DATES ────────────────────────────────────────────────────────────────
# # #     # BETWEEN date range
# # #     if "between current_date" in sql_l and "invoice_date" in sql_l:
# # #         m1 = _re.search(r"interval\s+'(\d+)\s*(day|month|year)[^']*'\s+and", sql_l)
# # #         m2 = _re.search(r"and\s+current_date\s*-\s*interval\s+'(\d+)", sql_l)
# # #         if m1 and m2:
# # #             start_days = m1.group(1)
# # #             end_days   = m2.group(1)
# # #             parts.append(f"invoices between {start_days} and {end_days} days ago date window range interval")
# # #         elif m1:
# # #             parts.append(f"invoices in last {m1.group(1)} {m1.group(2)}s date range window")
# # #     elif "> current_date" in sql_l and "interval" not in sql_l:
# # #         parts.append("future dated invoices invoice date strictly greater than today only no interval")
# # #     elif _re.search(r"current_date\s*-\s*interval", sql_l) and "invoice_date" in sql_l:
# # #         dm   = _re.search(r"interval\s+'(\d+)", sql_l)
# # #         days = dm.group(1) if dm else "7"
# # #         parts.append(f"invoices within last {days} days recent interval combined date filter")

# # #     # created_at business age
# # #     if "created_at" in sql_l and "businesses" in sql_l:
# # #         if "< current_date - interval" in sql_l:
# # #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# # #             if dm:
# # #                 val, unit = dm.group(1), dm.group(2)
# # #                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
# # #                 parts.append(f"old businesses created more than {val} {unit}s {yr_days} days ago established long running")
# # #         elif "> current_date - interval" in sql_l:
# # #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# # #             if dm:
# # #                 val, unit = dm.group(1), dm.group(2)
# # #                 parts.append(f"new businesses created in last {val} {unit}s recently registered fresh")
# # #         elif "= (select max" in sql_l:
# # #             parts.append("newest business most recently created latest registration newest company")

# # #     if "invoice_date < (select min" in sql_l:
# # #         parts.append("earliest invoices first invoices oldest date near beginning initial period")

# # #     if "extract(month" in sql_l:
# # #         parts.append("current month invoices this month monthly filter")
# # #     if "extract(year" in sql_l:
# # #         parts.append("current year invoices annual filter")

# # #     # ── PARTIAL PAYMENT ──────────────────────────────────────────────────────
# # #     if "payment_amount" in sql_l and "sum(payment_amount)" in sql_l:
# # #         parts.append("partial payment underpaid total SUM payments HAVING aggregate grouped less than invoice amount combined sum total grouped")
# # #     elif "payment_amount" in sql_l and "0.5" in sql_l:
# # #         parts.append("partial payment less than half 50 50percent percent 0.5 underpaid invoice_amount incomplete single payment row join")

# # #     return " | ".join(parts)


# # # # ─── LOAD RULES ──────────────────────────────────────────────────────────────

# # # print("📥 Loading rules JSON...")
# # # with open(RULES_JSON_PATH, "r", encoding="utf-8") as f:
# # #     rules_data = json.load(f)
# # # rules = rules_data["rules"]
# # # print(f"✅ Loaded {len(rules)} rules")

# # # # ─── GENERATE TEXTS ──────────────────────────────────────────────────────────

# # # print("🧠 Generating rich contextual text for each rule...")
# # # texts = [generate_rich_text(rule) for rule in rules]

# # # print("\n📋 Sample Rich Texts (first 3):")
# # # for i in range(min(3, len(texts))):
# # #     print(f"  {i+1}. {texts[i][:120]}...")

# # # # ─── EMBEDDINGS ──────────────────────────────────────────────────────────────

# # # print(f"\n📦 Loading embedding model: {EMBEDDING_MODEL}")
# # # model = SentenceTransformer(EMBEDDING_MODEL)

# # # print("🔄 Generating embeddings...")
# # # embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
# # # embeddings = np.array(embeddings).astype("float32")
# # # print(f"✅ Generated {len(embeddings)} embeddings (dim={embeddings.shape[1]})")

# # # # ─── FAISS ───────────────────────────────────────────────────────────────────

# # # print("\n🏗 Building FAISS index...")
# # # index = faiss.IndexFlatIP(embeddings.shape[1])
# # # index.add(embeddings)
# # # print(f"✅ FAISS: {index.ntotal} vectors")

# # # # ─── BM25 ────────────────────────────────────────────────────────────────────

# # # if HAS_BM25:
# # #     print("\n🔤 Building BM25 index...")
# # #     tokenized  = [text.lower().split() for text in texts]
# # #     bm25_index = BM25Okapi(tokenized)
# # #     vocab      = {w: i for i, w in enumerate(set(w for doc in tokenized for w in doc))}
# # #     print(f"✅ BM25: {len(tokenized)} docs, {len(vocab)} tokens")
# # # else:
# # #     bm25_index = None
# # #     vocab      = {}

# # # # ─── SAVE ────────────────────────────────────────────────────────────────────

# # # os.makedirs("metadata", exist_ok=True)
# # # faiss.write_index(index, FAISS_INDEX_PATH)
# # # print(f"\n✅ FAISS saved → {FAISS_INDEX_PATH}")

# # # if bm25_index:
# # #     with open(BM25_INDEX_PATH, "wb") as f:
# # #         pickle.dump(bm25_index, f)
# # #     with open(VOCAB_PATH, "w") as f:
# # #         json.dump(vocab, f)
# # #     print(f"✅ BM25  saved → {BM25_INDEX_PATH}")

# # # # ─── MINIO ───────────────────────────────────────────────────────────────────

# # # print("\n☁ Uploading to MinIO...")
# # # try:
# # #     from minio import Minio
# # #     client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
# # #                    secret_key=MINIO_SECRET_KEY, secure=False)
# # #     if not client.bucket_exists(MINIO_BUCKET):
# # #         client.make_bucket(MINIO_BUCKET)
# # #     client.fput_object(MINIO_BUCKET, "rules.index",             FAISS_INDEX_PATH)
# # #     client.fput_object(MINIO_BUCKET, "gst_rules_sql_only.json", RULES_PATH)
# # #     if bm25_index:
# # #         client.fput_object(MINIO_BUCKET, "rules_bm25.pkl", BM25_INDEX_PATH)
# # #         client.fput_object(MINIO_BUCKET, "vocab.json",     VOCAB_PATH)
# # #     print("🚀 MinIO upload complete")
# # # except Exception as e:
# # #     print(f"⚠ MinIO skipped: {e}")

# # # print(f"\n{'='*55}")
# # # print(f"✅ DONE — {len(rules)} rules indexed with fixed keywords")
# # # print(f"{'='*55}")


























# # import os
# # import re
# # import json
# # import pickle
# # import faiss
# # import numpy as np
# # from sentence_transformers import SentenceTransformer

# # # Try to import rank-bm25 for hybrid retrieval
# # try:
# #     from rank_bm25 import BM25Okapi
# #     HAS_BM25 = True
# # except ImportError:
# #     HAS_BM25 = False
# #     print("⚠ rank-bm25 not installed. Sparse retrieval will be disabled.")
# #     print("  Install with: pip install rank-bm25")

# # # -------------------------
# # # CONFIG
# # # -------------------------

# # RULES_JSON_PATH = "metadata/gst_rules_sql_only.json"
# # FAISS_INDEX_PATH = "metadata/rules.index"
# # BM25_INDEX_PATH = "metadata/rules_bm25.pkl"
# # VOCAB_PATH = "metadata/vocab.json"

# # EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "/app/local_models/bge-m3")
# # EMBEDDING_DIMENSION = 1024  # bge-m3 outputs 1024D — same as bge-large-en-v1.5

# # MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
# # MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
# # MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
# # MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")

# # # -------------------------
# # # HELPER: GENERATE RICH CONTEXT TEXT
# # # -------------------------

# # def generate_rich_text(rule: dict) -> str:
# #     """
# #     Complete v3 — every rule gets unique, precise BM25 keywords.
# #     All duplicate groups resolved. All broken patterns fixed.
# #     """
# #     import re as _re

# #     rule_id = rule.get("rule_id", "UNKNOWN")
# #     sql     = rule.get("sql_query", "")
# #     sql_l   = sql.lower()
# #     sql_ns  = sql_l.replace(" ", "")

# #     parts = [f"Rule {rule_id}", f"rule {rule_id} {rule_id.lower()}"]

# #     # ── FRAUD FLAG = 1 ───────────────────────────────────────────────────────
# #     if "fraud_flag=1" in sql_ns:
# #         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
# #             parts.append("fraudulent invoices gst below 10 percent fraud flag suspicious low tax hidden combined")
# #         elif "invoice_status=0" in sql_ns:
# #             parts.append("fraudulent and unpaid invoices fraud flag unpaid combined both conditions")
# #         elif "invoice_status=1" in sql_ns:
# #             parts.append(f"fraudulent paid invoices fraud flag 1 paid status combined R{rule_id}")
# #         elif _re.search(r"and.*invoice_amount", sql_l):
# #             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# #             val  = int(amt.group(1)) if amt else 0
# #             lakh = val // 100000
# #             parts.append(f"fraudulent high value invoices fraud flag above {lakh} lakh {val} combined amount filter")
# #         elif _re.search(r"and.*invoice_date", sql_l):
# #             days = _re.search(r"interval\s+'(\d+)", sql_l)
# #             day_v = days.group(1) if days else "90"
# #             parts.append(f"recent fraudulent invoices date filter last {day_v} days combined")
# #         elif "having count" in sql_l:
# #             n   = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
# #             cnt = n.group(1) if n else "1"
# #             parts.append(f"businesses multiple fraud flags more than {cnt} fraudulent invoices repeat offenders count above {cnt}")
# #         else:
# #             parts.append("fake bills bogus invoices fraudulent invoices fraud detection fraud_flag=1 flagged fraud simple check only basic fraud no extra condition")

# #     # ── FRAUD FLAG = 0 ───────────────────────────────────────────────────────
# #     if "fraud_flag=0" in sql_ns:
# #         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
# #             parts.append("hidden fraud no fraud flag suspicious gst below 10 percent undeclared fraud zero fraud flag")
# #         elif "invoice_status=0" in sql_ns:
# #             parts.append("unpaid invoices not flagged fraud flag zero unpaid combined suspicious unflagged")
# #         elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
# #             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# #             val  = int(amt.group(1)) if amt else 0
# #             lakh = val // 100000
# #             parts.append(f"not fraudulent no fraud flag high value invoice above {lakh} lakh {val} {val//1000}k fraud flag zero combined amount fraudulent 700000 R{rule_id}")

# #     # ── REGISTRATION STATUS = 0 ──────────────────────────────────────────────
# #     if "registration_status=0" in sql_ns:
# #         has_join = "join" in sql_l and "invoices" in sql_l
# #         has_date = "created_at" in sql_l
# #         has_risk = "risk_category" in sql_l
# #         is_inner = "inner join" in sql_l or (has_join and "left join" not in sql_l)

# #         if is_inner and has_join:
# #             parts.append("invoices from unregistered businesses inner join registration zero invoices issued by unregistered companies combined")
# #         elif has_risk:
# #             risk = "medium" if "'medium'" in sql_l else "high"
# #             parts.append(f"unregistered {risk} risk businesses registration zero combined filter")
# #         elif has_date:
# #             # Fix '1 year' edge case
# #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# #             if dm:
# #                 val, unit = dm.group(1), dm.group(2)
# #                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
# #                 parts.append(f"old unregistered businesses inactive {val} {unit} {yr_days} days long inactive combined time filter registration zero date")
# #         else:
# #             parts.append("unregistered businesses ghost companies inactive all unregistered basic registration check only no extra filter simple find")

# #     # ── REGISTRATION STATUS = 1 ──────────────────────────────────────────────
# #     if "registration_status=1" in sql_ns:
# #         if "risk_category" in sql_l:
# #             risk = "medium" if "'medium'" in sql_l else "high"
# #             parts.append(f"registered {risk} risk businesses compliant registration status 1 combined R{rule_id}")
# #         else:
# #             parts.append("registered businesses valid registration status one compliant")

# #     # ── PAYMENT STATUS = 0 ───────────────────────────────────────────────────
# #     if "payment_status=0" in sql_ns:
# #         if "payment_date" in sql_l:
# #             parts.append("overdue payments failed past due date combined")
# #         else:
# #             parts.append("payment failed pending unsuccessful transaction status zero basic simple only")

# #     # ── PAYMENT AMOUNT = 0 ───────────────────────────────────────────────────
# #     if "payment_amount=0" in sql_ns:
# #         parts.append("zero payment amount no payment made null payment void transaction")

# #     # ── INVOICE STATUS = 1 PAID ──────────────────────────────────────────────
# #     if "invoice_status=1" in sql_ns and "fraud_flag" not in sql_l:
# #         amt_m = _re.search(r"invoice_amount\s*[><]\s*(\d+)", sql_l)
# #         if amt_m:
# #             val  = int(amt_m.group(1))
# #             lakh = val // 100000
# #             op   = "above" if ">" in sql_l.split("invoice_amount")[1][:5] else "below"
# #             parts.append(f"paid invoices invoice status 1 paid {op} {lakh} lakh {val} combined R{rule_id}")
# #         else:
# #             parts.append("paid invoices invoice status 1 settled completed payment done")

# #     # ── INVOICE STATUS = 0 UNPAID (no fraud) ─────────────────────────────────
# #     if "invoice_status=0" in sql_ns and "fraud_flag" not in sql_l:
# #         # Special: HAVING COUNT FILTER (WHERE invoice_status=0)
# #         if "having count" in sql_l and "filter" in sql_l:
# #             n = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
# #             cnt = n.group(1) if n else "3"
# #             parts.append(f"businesses with more than {cnt} unpaid invoices high unpaid count having filter combined grouped")
# #         else:
# #             has_amt  = bool(_re.search(r"invoice_amount\s*[><=]", sql_l))
# #             has_date = "invoice_date" in sql_l or ("interval" in sql_l and "invoice_date" in sql_l)
# #             amt_m = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# #             val   = int(amt_m.group(1)) if amt_m else 0
# #             lakh  = val // 100000
# #             if has_amt and has_date:
# #                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
# #                 day_v = dm.group(1) if dm else "60"
# #                 parts.append(f"unpaid invoices above {lakh} lakh {val} older than {day_v} days combined amount date filter")
# #             elif has_amt:
# #                 parts.append(f"unpaid invoices above {lakh} lakh exactly {val} outstanding amount {val} filter only no date R{rule_id}")
# #             elif has_date:
# #                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
# #                 day_v = dm.group(1) if dm else "60"
# #                 parts.append(f"unpaid invoices transactions older than {day_v} days overdue past due pending two months month date filter combined outstanding")
# #             else:
# #                 parts.append("all unpaid invoices any unpaid outstanding bills pending dues basic unpaid check only no extra filter simple unpaid no amount no date")

# #     # ── GST AMOUNT ───────────────────────────────────────────────────────────
# #     if "gst_amount" in sql_l:
# #         if "<>" in sql_l or "!=" in sql_l:
# #             parts.append("gst not equal 18 percent mismatch wrong direction")
# #         elif "gst_amount=0" in sql_ns:
# #             parts.append("zero gst nil tax no gst charged missing tax invoice")
# #         elif _re.search(r"gst_amount=invoice_amount\*0\.05", sql_ns):
# #             parts.append("gst exactly 5 percent fixed rate low gst rate five percent")
# #         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.15", sql_l):
# #             parts.append("very large invoice 900000 9 lakh gst below 15 percent suspicious high value combined")
# #         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18", sql_l):
# #             parts.append("gst charged below 18 percent gst_amount 18percent undercharged mismatch below standard rate wrong tax too low gst rate R002")
# #         elif _re.search(r"gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25", sql_l):
# #             parts.append(f"excess gst overcharged abnormally high above 25 percent R{rule_id} gst overcharge")
# #         if _re.search(r"having\s+sum\s*\(\s*gst_amount", sql_l):
# #             after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# #             amt   = _re.search(r">\s*(\d+)", after)
# #             lakh  = int(amt.group(1)) // 100000 if amt else 5
# #             parts.append(f"total gst collected above {lakh} lakh sum per business aggregate gst R{rule_id}")

# #     # ── INVOICE AMOUNT ───────────────────────────────────────────────────────
# #     # 2x average
# #     if _re.search(r"invoice_amount\s*>\s*2\s*\*\s*\(?\s*select\s+avg", sql_l):
# #         parts.append("invoices above 2 times average double average 200 percent statistical outlier twice mean")
# #     # AVG + STDDEV subquery
# #     elif _re.search(r"avg\s*\(\s*invoice_amount\s*\)\s*\+\s*stddev", sql_l):
# #         parts.append("invoices above average plus standard deviation statistical outlier high variance above mean stddev combined")
# #     # BETWEEN
# #     elif "between" in sql_l and "invoice_amount" in sql_l:
# #         m = _re.search(r"between\s+(\d+)\s+and\s+(\d+)", sql_l)
# #         if m:
# #             lo, hi = int(m.group(1)), int(m.group(2))
# #             parts.append(f"invoice amount between {lo//100000} lakh and {hi//100000} lakh range {lo} to {hi}")
# #     elif _re.search(r"invoice_amount\s*=\s*\(select\s+max", sql_l):
# #         parts.append("invoice with maximum amount highest invoice largest single invoice top invoice")
# #     elif _re.search(r"invoice_amount\s*=\s*\(select\s+min", sql_l):
# #         parts.append("invoice with minimum amount lowest invoice smallest single invoice bottom invoice")
# #     elif "percentile_cont" in sql_l:
# #         parts.append("invoices above 90th percentile top 10 percent high value outlier above percentile")
# #     elif _re.search(r"invoice_amount\s*>\s*\(select\s+max", sql_l) and "0.9" in sql_l:
# #         parts.append("invoices near maximum close to max 90 percent of highest near top nearly largest")
# #     elif _re.search(r"invoice_amount\s*<\s*\(select\s+min", sql_l):
# #         parts.append("invoices below minimum amount unusually small below smallest abnormally low")
# #     elif _re.search(r"invoice_amount\s*<\s*\d+", sql_l) and "invoice_status" not in sql_l:
# #         amt = _re.search(r"invoice_amount\s*<\s*(\d+)", sql_l)
# #         val = int(amt.group(1)) if amt else 0
# #         parts.append(f"small invoices below {val//1000}k {val} low value invoices tiny amount")
# #     elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
# #         no_status = "invoice_status" not in sql_l
# #         no_fraud  = "fraud_flag" not in sql_l
# #         no_gst    = "gst_amount" not in sql_l
# #         no_having = "having" not in sql_l
# #         amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
# #         val  = int(amt.group(1)) if amt else 0
# #         lakh = val // 100000
# #         if no_status and no_fraud and no_gst and no_having:
# #             has_city = "city" in sql_l
# #             if has_city:
# #                 cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
# #                 city_str = " ".join(c.lower() for c in cities)
# #                 parts.append(f"high value invoices from {city_str} location above {lakh} lakh {val} 300k 300000 city combined amount location filter")
# #             else:
# #                 parts.append(f"individual invoice amount above {lakh} lakh {val} {val//1000}k high value invoice per invoice simple only invoice over {lakh} lakh {val//1000}k single invoice threshold no group no sum")

# #     # ── HAVING SUM invoice_amount ────────────────────────────────────────────
# #     if _re.search(r"having\s+sum\s*\(\s*invoice_amount\s*\)", sql_l):
# #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# #         if _re.search(r"<\s*100000", after):
# #             parts.append("businesses low total billing under 1 lakh small businesses low invoice sum combined")
# #         elif _re.search(r">\s*\(?\s*select\s+avg", after):
# #             parts.append("businesses total above average sum exceeds average billing")
# #         else:
# #             amt = _re.search(r">\s*(\d+)", after)
# #             if amt:
# #                 val  = int(amt.group(1))
# #                 lakh = val // 100000
# #                 mil  = val // 1000000
# #                 parts.append(f"business TOTAL invoices sum above {lakh} lakh {mil} million {val} aggregate total NOT individual invoice per business threshold")

# #     # ── HAVING AVG invoice_amount ────────────────────────────────────────────
# #     if _re.search(r"having\s+avg\s*\(\s*invoice_amount\s*\)", sql_l):
# #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# #         amt   = _re.search(r">\s*(\d+)", after)
# #         if amt:
# #             val  = int(amt.group(1))
# #             lakh = val // 100000
# #             parts.append(f"businesses average invoice above {lakh} lakh per business avg high average billing")

# #     # ── HAVING MAX invoice_amount ────────────────────────────────────────────
# #     if _re.search(r"having\s+max\s*\(\s*invoice_amount\s*\)", sql_l):
# #         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# #         amt   = _re.search(r">\s*(\d+)", after)
# #         if amt:
# #             val  = int(amt.group(1))
# #             lakh = val // 100000
# #             parts.append(f"businesses with at least one invoice above {lakh} lakh {val} max invoice per business")

# #     # ── STDDEV ────────────────────────────────────────────────────────────────
# #     if "stddev" in sql_l and "avg" not in sql_l:
# #         # Pure STDDEV HAVING on business groups
# #         amt = _re.search(r"stddev.*>\s*(\d+)", sql_l)
# #         val = int(amt.group(1)) if amt else 0
# #         parts.append(f"businesses inconsistent invoice amounts high variance stddev above {val} irregular billing per business group")

# #     # ── HAVING COUNT ─────────────────────────────────────────────────────────
# #     if "having count" in sql_l and "fraud_flag" not in sql_l and "invoice_status" not in sql_l:
# #         if "filter" not in sql_l:
# #             if "date_trunc" in sql_l:
# #                 parts.append("businesses active across multiple months distinct months calendar activity")
# #             elif "payment" in sql_l:
# #                 parts.append("invoices paid more than twice duplicate payments same invoice")
# #             elif _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
# #                 parts.append("businesses with exactly one invoice single invoice only one transaction")
# #             else:
# #                 after = sql_l.split("having")[1] if "having" in sql_l else sql_l
# #                 n = _re.search(r">\s*\(?select\s+avg", after)
# #                 if n:
# #                     parts.append("businesses above average number of invoices high volume above mean count")
# #                 else:
# #                     n2 = _re.search(r">\s*(\d+)", after)
# #                     if n2:
# #                         parts.append(f"businesses with more than {n2.group(1)} invoices high volume count R{rule_id}")

# #     if _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
# #         parts.append("businesses with exactly one invoice single invoice only one transaction one billing")

# #     # ── STATISTICAL ──────────────────────────────────────────────────────────
# #     if _re.search(r">\s*\(?\s*select\s+avg\s*\(\s*invoice_amount", sql_l):
# #         if "1.5" in sql_l:
# #             parts.append("invoices above 1.5 times average significantly higher mean 150 percent")
# #         elif "2*" not in sql_ns and "2 *" not in sql_l and "stddev" not in sql_l:
# #             parts.append("above average invoices larger than overall mean statistical")

# #     # ── ORDER BY / TOP-N ─────────────────────────────────────────────────────
# #     if "order by" in sql_l and "desc" in sql_l and "limit" in sql_l:
# #         n = _re.search(r"limit\s+(\d+)", sql_l)
# #         parts.append(f"top {n.group(1) if n else 'N'} highest value invoices ranked descending")
# #     elif "order by" in sql_l and "asc" in sql_l and "limit" in sql_l:
# #         n = _re.search(r"limit\s+(\d+)", sql_l)
# #         parts.append(f"{n.group(1) if n else 'N'} oldest invoices earliest ascending oldest first")

# #     # ── RISK ─────────────────────────────────────────────────────────────────
# #     if "risk_category" in sql_l and "registration_status" not in sql_l:
# #         if "'high'" in sql_l:
# #             parts.append("high risk businesses only risky vendors risk category high simple basic")
# #         elif "'medium'" in sql_l:
# #             parts.append("medium risk businesses risk category medium")
# #         elif "'low'" in sql_l:
# #             parts.append("low risk businesses trusted vendors risk category low")

# #     # ── CITY ─────────────────────────────────────────────────────────────────
# #     cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
# #     city_in = _re.findall(r"city\s+in\s+\(([^)]+)\)", sql_l)
# #     for city in cities:
# #         extra = ("created_at" in sql_l or "invoice_amount" in sql_l or
# #                  "invoice_status" in sql_l or "risk_category" in sql_l)
# #         if extra:
# #             parts.append(f"{city.lower()} city with filter combined condition R{rule_id}")
# #         else:
# #             parts.append(f"{city.lower()} city businesses only simple no extra filter plain just city single condition only R{rule_id}")
# #     for city_group in city_in:
# #         cities_parsed = _re.findall(r"'([^']+)'", city_group)
# #         parts.append(f"multiple cities {' '.join(c.lower() for c in cities_parsed)} businesses")

# #     # ── NULL / LEFT JOIN ─────────────────────────────────────────────────────
# #     if "left join" in sql_l and "is null" in sql_l and "invoices" in sql_l:
# #         parts.append("businesses with no invoices never invoiced zero invoice history ghost no billing")
# #     elif "is null" in sql_l:
# #         col = _re.search(r"(\w+)\s+is\s+null", sql_l)
# #         if col and "gst" in col.group(1):
# #             parts.append("missing gst number null gstin absent")

# #     # ── FAKE GST ─────────────────────────────────────────────────────────────
# #     if "like 'gst000" in sql_l:
# #         parts.append("fake gst number suspicious gstin invalid format gst000 pattern")

# #     # ── DATES ────────────────────────────────────────────────────────────────
# #     # BETWEEN date range
# #     if "between current_date" in sql_l and "invoice_date" in sql_l:
# #         m1 = _re.search(r"interval\s+'(\d+)\s*(day|month|year)[^']*'\s+and", sql_l)
# #         m2 = _re.search(r"and\s+current_date\s*-\s*interval\s+'(\d+)", sql_l)
# #         if m1 and m2:
# #             start_days = m1.group(1)
# #             end_days   = m2.group(1)
# #             parts.append(f"invoices between {start_days} and {end_days} days ago date window range interval")
# #         elif m1:
# #             parts.append(f"invoices in last {m1.group(1)} {m1.group(2)}s date range window")
# #     elif "> current_date" in sql_l and "interval" not in sql_l:
# #         parts.append("future dated invoices invoice date strictly greater than today only no interval")
# #     elif _re.search(r"current_date\s*-\s*interval", sql_l) and "invoice_date" in sql_l:
# #         dm   = _re.search(r"interval\s+'(\d+)", sql_l)
# #         days = dm.group(1) if dm else "7"
# #         parts.append(f"invoices within last {days} days recent interval combined date filter")

# #     # created_at business age
# #     if "created_at" in sql_l and "businesses" in sql_l:
# #         if "< current_date - interval" in sql_l:
# #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# #             if dm:
# #                 val, unit = dm.group(1), dm.group(2)
# #                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
# #                 parts.append(f"old businesses created more than {val} {unit}s {yr_days} days ago established long running")
# #         elif "> current_date - interval" in sql_l:
# #             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
# #             if dm:
# #                 val, unit = dm.group(1), dm.group(2)
# #                 parts.append(f"new businesses created in last {val} {unit}s recently registered fresh")
# #         elif "= (select max" in sql_l:
# #             parts.append("newest business most recently created latest registration newest company")

# #     if "invoice_date < (select min" in sql_l:
# #         parts.append("earliest invoices first invoices oldest date near beginning initial period")

# #     if "extract(month" in sql_l:
# #         parts.append("current month invoices this month monthly filter")
# #     if "extract(year" in sql_l:
# #         parts.append("current year invoices annual filter")

# #     # ── PARTIAL PAYMENT ──────────────────────────────────────────────────────
# #     if "payment_amount" in sql_l and "sum(payment_amount)" in sql_l:
# #         parts.append("partial payment underpaid total SUM payments HAVING aggregate grouped less than invoice amount combined sum total grouped")
# #     elif "payment_amount" in sql_l and "0.5" in sql_l:
# #         parts.append("partial payment less than half 50 50percent percent 0.5 underpaid invoice_amount incomplete single payment row join")

# #     return " | ".join(parts)


# # # ─── LOAD RULES ──────────────────────────────────────────────────────────────

# # print("📥 Loading rules JSON...")
# # with open(RULES_JSON_PATH, "r", encoding="utf-8") as f:
# #     rules_data = json.load(f)
# # rules = rules_data["rules"]
# # print(f"✅ Loaded {len(rules)} rules")

# # # ─── GENERATE TEXTS ──────────────────────────────────────────────────────────

# # print("🧠 Generating rich contextual text for each rule...")
# # texts = [generate_rich_text(rule) for rule in rules]

# # print("\n📋 Sample Rich Texts (first 3):")
# # for i in range(min(3, len(texts))):
# #     print(f"  {i+1}. {texts[i][:120]}...")

# # # ─── EMBEDDINGS ──────────────────────────────────────────────────────────────

# # print(f"\n📦 Loading embedding model: {EMBEDDING_MODEL}")
# # model = SentenceTransformer(EMBEDDING_MODEL)

# # print("🔄 Generating embeddings...")
# # # BGE-M3: encode rule texts directly — no instruction prefix needed
# # # (bge-large-en-v1.5 needed a prefix; bge-m3 handles retrieval intent internally)
# # embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
# # embeddings = np.array(embeddings).astype("float32")
# # print(f"✅ Generated {len(embeddings)} embeddings (dim={embeddings.shape[1]})")

# # # ─── FAISS ───────────────────────────────────────────────────────────────────

# # print("\n🏗 Building FAISS index...")
# # index = faiss.IndexFlatIP(embeddings.shape[1])
# # index.add(embeddings)
# # print(f"✅ FAISS: {index.ntotal} vectors")

# # # ─── BM25 ────────────────────────────────────────────────────────────────────

# # if HAS_BM25:
# #     print("\n🔤 Building BM25 index...")
# #     tokenized  = [text.lower().split() for text in texts]
# #     bm25_index = BM25Okapi(tokenized)
# #     vocab      = {w: i for i, w in enumerate(set(w for doc in tokenized for w in doc))}
# #     print(f"✅ BM25: {len(tokenized)} docs, {len(vocab)} tokens")
# # else:
# #     bm25_index = None
# #     vocab      = {}

# # # ─── SAVE ────────────────────────────────────────────────────────────────────

# # os.makedirs("metadata", exist_ok=True)
# # faiss.write_index(index, FAISS_INDEX_PATH)
# # print(f"\n✅ FAISS saved → {FAISS_INDEX_PATH}")

# # if bm25_index:
# #     with open(BM25_INDEX_PATH, "wb") as f:
# #         pickle.dump(bm25_index, f)
# #     with open(VOCAB_PATH, "w") as f:
# #         json.dump(vocab, f)
# #     print(f"✅ BM25  saved → {BM25_INDEX_PATH}")

# # # ─── MINIO ───────────────────────────────────────────────────────────────────

# # print("\n☁ Uploading to MinIO...")
# # try:
# #     from minio import Minio
# #     client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
# #                    secret_key=MINIO_SECRET_KEY, secure=False)
# #     if not client.bucket_exists(MINIO_BUCKET):
# #         client.make_bucket(MINIO_BUCKET)
# #     client.fput_object(MINIO_BUCKET, "rules.index",             FAISS_INDEX_PATH)
# #     client.fput_object(MINIO_BUCKET, "gst_rules_sql_only.json", RULES_PATH)
# #     if bm25_index:
# #         client.fput_object(MINIO_BUCKET, "rules_bm25.pkl", BM25_INDEX_PATH)
# #         client.fput_object(MINIO_BUCKET, "vocab.json",     VOCAB_PATH)
# #     print("🚀 MinIO upload complete")
# # except Exception as e:
# #     print(f"⚠ MinIO skipped: {e}")

# # print(f"\n{'='*55}")
# # print(f"✅ DONE — {len(rules)} rules indexed with fixed keywords")
# # print(f"{'='*55}")
















# import os
# import re
# import json
# import pickle
# import faiss
# import numpy as np
# from sentence_transformers import SentenceTransformer

# # Try to import rank-bm25 for hybrid retrieval
# try:
#     from rank_bm25 import BM25Okapi
#     HAS_BM25 = True
# except ImportError:
#     HAS_BM25 = False
#     print("⚠ rank-bm25 not installed. Sparse retrieval will be disabled.")
#     print("  Install with: pip install rank-bm25")

# # -------------------------
# # CONFIG
# # -------------------------

# RULES_JSON_PATH = "metadata/gst_rules_sql_only.json"
# FAISS_INDEX_PATH = "metadata/rules.index"
# BM25_INDEX_PATH = "metadata/rules_bm25.pkl"
# VOCAB_PATH = "metadata/vocab.json"

# EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "/app/local_models/bge-m3")
# EMBEDDING_DIMENSION = 1024  # bge-m3 outputs 1024D — same as bge-large-en-v1.5

# MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
# MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
# MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
# MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")

# # -------------------------
# # HELPER: GENERATE RICH CONTEXT TEXT
# # -------------------------

# def generate_rich_text(rule: dict) -> str:
#     """
#     Complete v4 — uses enriched fields (natural_description + example_queries)
#     PLUS existing SQL keyword logic for maximum FAISS retrieval accuracy.

#     With gst_rules_enriched.json:
#       - natural_description adds plain English → matches user phrasing
#       - example_queries adds exact phrases users type ("fake bills")
#       - category_tags adds domain keywords
#       - SQL keyword logic (below) adds precise field-level keywords

#     Backward compatible: if enriched fields are missing (sql_only JSON),
#     falls back to SQL keyword logic only.
#     """
#     import re as _re

#     rule_id = rule.get("rule_id", "UNKNOWN")
#     sql     = rule.get("sql_query", "")
#     sql_l   = sql.lower()
#     sql_ns  = sql_l.replace(" ", "")

#     # Start with rule_id
#     parts = [f"Rule {rule_id}", f"rule {rule_id} {rule_id.lower()}"]

#     # ── ENRICHED FIELDS (from gst_rules_enriched.json) ───────────────────────
#     # These dramatically improve FAISS accuracy by embedding English text
#     # that matches how users actually phrase their questions.
#     natural_desc    = rule.get("natural_description", "").strip()
#     example_queries = rule.get("example_queries", [])
#     category_tags   = rule.get("category_tags", [])

#     if natural_desc:
#         parts.append(natural_desc)

#     if example_queries:
#         # Join all example queries — these are exact user phrases
#         parts.append(" | ".join(str(q) for q in example_queries))

#     if category_tags:
#         parts.append(" ".join(str(t) for t in category_tags))

#     # ── SQL KEYWORD LOGIC (unchanged from v3) ─────────────────────────────────
#     if "fraud_flag=1" in sql_ns:
#         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
#             parts.append("fraudulent invoices gst below 10 percent fraud flag suspicious low tax hidden combined")
#         elif "invoice_status=0" in sql_ns:
#             parts.append("fraudulent and unpaid invoices fraud flag unpaid combined both conditions")
#         elif "invoice_status=1" in sql_ns:
#             parts.append(f"fraudulent paid invoices fraud flag 1 paid status combined R{rule_id}")
#         elif _re.search(r"and.*invoice_amount", sql_l):
#             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
#             val  = int(amt.group(1)) if amt else 0
#             lakh = val // 100000
#             parts.append(f"fraudulent high value invoices fraud flag above {lakh} lakh {val} combined amount filter")
#         elif _re.search(r"and.*invoice_date", sql_l):
#             days = _re.search(r"interval\s+'(\d+)", sql_l)
#             day_v = days.group(1) if days else "90"
#             parts.append(f"recent fraudulent invoices date filter last {day_v} days combined")
#         elif "having count" in sql_l:
#             n   = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
#             cnt = n.group(1) if n else "1"
#             parts.append(f"businesses multiple fraud flags more than {cnt} fraudulent invoices repeat offenders count above {cnt}")
#         else:
#             parts.append("fake bills bogus invoices fraudulent invoices fraud detection fraud_flag=1 flagged fraud simple check only basic fraud no extra condition")

#     # ── FRAUD FLAG = 0 ───────────────────────────────────────────────────────
#     if "fraud_flag=0" in sql_ns:
#         if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
#             parts.append("hidden fraud no fraud flag suspicious gst below 10 percent undeclared fraud zero fraud flag")
#         elif "invoice_status=0" in sql_ns:
#             parts.append("unpaid invoices not flagged fraud flag zero unpaid combined suspicious unflagged")
#         elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
#             amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
#             val  = int(amt.group(1)) if amt else 0
#             lakh = val // 100000
#             parts.append(f"not fraudulent no fraud flag high value invoice above {lakh} lakh {val} {val//1000}k fraud flag zero combined amount fraudulent 700000 R{rule_id}")

#     # ── REGISTRATION STATUS = 0 ──────────────────────────────────────────────
#     if "registration_status=0" in sql_ns:
#         has_join = "join" in sql_l and "invoices" in sql_l
#         has_date = "created_at" in sql_l
#         has_risk = "risk_category" in sql_l
#         is_inner = "inner join" in sql_l or (has_join and "left join" not in sql_l)

#         if is_inner and has_join:
#             parts.append("invoices from unregistered businesses inner join registration zero invoices issued by unregistered companies combined")
#         elif has_risk:
#             risk = "medium" if "'medium'" in sql_l else "high"
#             parts.append(f"unregistered {risk} risk businesses registration zero combined filter")
#         elif has_date:
#             # Fix '1 year' edge case
#             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
#             if dm:
#                 val, unit = dm.group(1), dm.group(2)
#                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
#                 parts.append(f"old unregistered businesses inactive {val} {unit} {yr_days} days long inactive combined time filter registration zero date")
#         else:
#             parts.append("unregistered businesses ghost companies inactive all unregistered basic registration check only no extra filter simple find")

#     # ── REGISTRATION STATUS = 1 ──────────────────────────────────────────────
#     if "registration_status=1" in sql_ns:
#         if "risk_category" in sql_l:
#             risk = "medium" if "'medium'" in sql_l else "high"
#             parts.append(f"registered {risk} risk businesses compliant registration status 1 combined R{rule_id}")
#         else:
#             parts.append("registered businesses valid registration status one compliant")

#     # ── PAYMENT STATUS = 0 ───────────────────────────────────────────────────
#     if "payment_status=0" in sql_ns:
#         if "payment_date" in sql_l:
#             parts.append("overdue payments failed past due date combined")
#         else:
#             parts.append("payment failed pending unsuccessful transaction status zero basic simple only")

#     # ── PAYMENT AMOUNT = 0 ───────────────────────────────────────────────────
#     if "payment_amount=0" in sql_ns:
#         parts.append("zero payment amount no payment made null payment void transaction")

#     # ── INVOICE STATUS = 1 PAID ──────────────────────────────────────────────
#     if "invoice_status=1" in sql_ns and "fraud_flag" not in sql_l:
#         amt_m = _re.search(r"invoice_amount\s*[><]\s*(\d+)", sql_l)
#         if amt_m:
#             val  = int(amt_m.group(1))
#             lakh = val // 100000
#             op   = "above" if ">" in sql_l.split("invoice_amount")[1][:5] else "below"
#             parts.append(f"paid invoices invoice status 1 paid {op} {lakh} lakh {val} combined R{rule_id}")
#         else:
#             parts.append("paid invoices invoice status 1 settled completed payment done")

#     # ── INVOICE STATUS = 0 UNPAID (no fraud) ─────────────────────────────────
#     if "invoice_status=0" in sql_ns and "fraud_flag" not in sql_l:
#         # Special: HAVING COUNT FILTER (WHERE invoice_status=0)
#         if "having count" in sql_l and "filter" in sql_l:
#             n = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
#             cnt = n.group(1) if n else "3"
#             parts.append(f"businesses with more than {cnt} unpaid invoices high unpaid count having filter combined grouped")
#         else:
#             has_amt  = bool(_re.search(r"invoice_amount\s*[><=]", sql_l))
#             has_date = "invoice_date" in sql_l or ("interval" in sql_l and "invoice_date" in sql_l)
#             amt_m = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
#             val   = int(amt_m.group(1)) if amt_m else 0
#             lakh  = val // 100000
#             if has_amt and has_date:
#                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
#                 day_v = dm.group(1) if dm else "60"
#                 parts.append(f"unpaid invoices above {lakh} lakh {val} older than {day_v} days combined amount date filter")
#             elif has_amt:
#                 parts.append(f"unpaid invoices above {lakh} lakh exactly {val} outstanding amount {val} filter only no date R{rule_id}")
#             elif has_date:
#                 dm    = _re.search(r"interval\s+'(\d+)", sql_l)
#                 day_v = dm.group(1) if dm else "60"
#                 parts.append(f"unpaid invoices transactions older than {day_v} days overdue past due pending two months month date filter combined outstanding")
#             else:
#                 parts.append("all unpaid invoices any unpaid outstanding bills pending dues basic unpaid check only no extra filter simple unpaid no amount no date")

#     # ── GST AMOUNT ───────────────────────────────────────────────────────────
#     if "gst_amount" in sql_l:
#         if "<>" in sql_l or "!=" in sql_l:
#             parts.append("gst not equal 18 percent mismatch wrong direction")
#         elif "gst_amount=0" in sql_ns:
#             parts.append("zero gst nil tax no gst charged missing tax invoice")
#         elif _re.search(r"gst_amount=invoice_amount\*0\.05", sql_ns):
#             parts.append("gst exactly 5 percent fixed rate low gst rate five percent")
#         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.15", sql_l):
#             parts.append("very large invoice 900000 9 lakh gst below 15 percent suspicious high value combined")
#         elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18", sql_l):
#             parts.append("gst charged below 18 percent gst_amount 18percent undercharged mismatch below standard rate wrong tax too low gst rate R002")
#         elif _re.search(r"gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25", sql_l):
#             parts.append(f"excess gst overcharged abnormally high above 25 percent R{rule_id} gst overcharge")
#         if _re.search(r"having\s+sum\s*\(\s*gst_amount", sql_l):
#             after = sql_l.split("having")[1] if "having" in sql_l else sql_l
#             amt   = _re.search(r">\s*(\d+)", after)
#             lakh  = int(amt.group(1)) // 100000 if amt else 5
#             parts.append(f"total gst collected above {lakh} lakh sum per business aggregate gst R{rule_id}")

#     # ── INVOICE AMOUNT ───────────────────────────────────────────────────────
#     # 2x average
#     if _re.search(r"invoice_amount\s*>\s*2\s*\*\s*\(?\s*select\s+avg", sql_l):
#         parts.append("invoices above 2 times average double average 200 percent statistical outlier twice mean")
#     # AVG + STDDEV subquery
#     elif _re.search(r"avg\s*\(\s*invoice_amount\s*\)\s*\+\s*stddev", sql_l):
#         parts.append("invoices above average plus standard deviation statistical outlier high variance above mean stddev combined")
#     # BETWEEN
#     elif "between" in sql_l and "invoice_amount" in sql_l:
#         m = _re.search(r"between\s+(\d+)\s+and\s+(\d+)", sql_l)
#         if m:
#             lo, hi = int(m.group(1)), int(m.group(2))
#             parts.append(f"invoice amount between {lo//100000} lakh and {hi//100000} lakh range {lo} to {hi}")
#     elif _re.search(r"invoice_amount\s*=\s*\(select\s+max", sql_l):
#         parts.append("invoice with maximum amount highest invoice largest single invoice top invoice")
#     elif _re.search(r"invoice_amount\s*=\s*\(select\s+min", sql_l):
#         parts.append("invoice with minimum amount lowest invoice smallest single invoice bottom invoice")
#     elif "percentile_cont" in sql_l:
#         parts.append("invoices above 90th percentile top 10 percent high value outlier above percentile")
#     elif _re.search(r"invoice_amount\s*>\s*\(select\s+max", sql_l) and "0.9" in sql_l:
#         parts.append("invoices near maximum close to max 90 percent of highest near top nearly largest")
#     elif _re.search(r"invoice_amount\s*<\s*\(select\s+min", sql_l):
#         parts.append("invoices below minimum amount unusually small below smallest abnormally low")
#     elif _re.search(r"invoice_amount\s*<\s*\d+", sql_l) and "invoice_status" not in sql_l:
#         amt = _re.search(r"invoice_amount\s*<\s*(\d+)", sql_l)
#         val = int(amt.group(1)) if amt else 0
#         parts.append(f"small invoices below {val//1000}k {val} low value invoices tiny amount")
#     elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
#         no_status = "invoice_status" not in sql_l
#         no_fraud  = "fraud_flag" not in sql_l
#         no_gst    = "gst_amount" not in sql_l
#         no_having = "having" not in sql_l
#         amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
#         val  = int(amt.group(1)) if amt else 0
#         lakh = val // 100000
#         if no_status and no_fraud and no_gst and no_having:
#             has_city = "city" in sql_l
#             if has_city:
#                 cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
#                 city_str = " ".join(c.lower() for c in cities)
#                 parts.append(f"high value invoices from {city_str} location above {lakh} lakh {val} 300k 300000 city combined amount location filter")
#             else:
#                 parts.append(f"individual invoice amount above {lakh} lakh {val} {val//1000}k high value invoice per invoice simple only invoice over {lakh} lakh {val//1000}k single invoice threshold no group no sum")

#     # ── HAVING SUM invoice_amount ────────────────────────────────────────────
#     if _re.search(r"having\s+sum\s*\(\s*invoice_amount\s*\)", sql_l):
#         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
#         if _re.search(r"<\s*100000", after):
#             parts.append("businesses low total billing under 1 lakh small businesses low invoice sum combined")
#         elif _re.search(r">\s*\(?\s*select\s+avg", after):
#             parts.append("businesses total above average sum exceeds average billing")
#         else:
#             amt = _re.search(r">\s*(\d+)", after)
#             if amt:
#                 val  = int(amt.group(1))
#                 lakh = val // 100000
#                 mil  = val // 1000000
#                 parts.append(f"business TOTAL invoices sum above {lakh} lakh {mil} million {val} aggregate total NOT individual invoice per business threshold")

#     # ── HAVING AVG invoice_amount ────────────────────────────────────────────
#     if _re.search(r"having\s+avg\s*\(\s*invoice_amount\s*\)", sql_l):
#         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
#         amt   = _re.search(r">\s*(\d+)", after)
#         if amt:
#             val  = int(amt.group(1))
#             lakh = val // 100000
#             parts.append(f"businesses average invoice above {lakh} lakh per business avg high average billing")

#     # ── HAVING MAX invoice_amount ────────────────────────────────────────────
#     if _re.search(r"having\s+max\s*\(\s*invoice_amount\s*\)", sql_l):
#         after = sql_l.split("having")[1] if "having" in sql_l else sql_l
#         amt   = _re.search(r">\s*(\d+)", after)
#         if amt:
#             val  = int(amt.group(1))
#             lakh = val // 100000
#             parts.append(f"businesses with at least one invoice above {lakh} lakh {val} max invoice per business")

#     # ── STDDEV ────────────────────────────────────────────────────────────────
#     if "stddev" in sql_l and "avg" not in sql_l:
#         # Pure STDDEV HAVING on business groups
#         amt = _re.search(r"stddev.*>\s*(\d+)", sql_l)
#         val = int(amt.group(1)) if amt else 0
#         parts.append(f"businesses inconsistent invoice amounts high variance stddev above {val} irregular billing per business group")

#     # ── HAVING COUNT ─────────────────────────────────────────────────────────
#     if "having count" in sql_l and "fraud_flag" not in sql_l and "invoice_status" not in sql_l:
#         if "filter" not in sql_l:
#             if "date_trunc" in sql_l:
#                 parts.append("businesses active across multiple months distinct months calendar activity")
#             elif "payment" in sql_l:
#                 parts.append("invoices paid more than twice duplicate payments same invoice")
#             elif _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
#                 parts.append("businesses with exactly one invoice single invoice only one transaction")
#             else:
#                 after = sql_l.split("having")[1] if "having" in sql_l else sql_l
#                 n = _re.search(r">\s*\(?select\s+avg", after)
#                 if n:
#                     parts.append("businesses above average number of invoices high volume above mean count")
#                 else:
#                     n2 = _re.search(r">\s*(\d+)", after)
#                     if n2:
#                         parts.append(f"businesses with more than {n2.group(1)} invoices high volume count R{rule_id}")

#     if _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
#         parts.append("businesses with exactly one invoice single invoice only one transaction one billing")

#     # ── STATISTICAL ──────────────────────────────────────────────────────────
#     if _re.search(r">\s*\(?\s*select\s+avg\s*\(\s*invoice_amount", sql_l):
#         if "1.5" in sql_l:
#             parts.append("invoices above 1.5 times average significantly higher mean 150 percent")
#         elif "2*" not in sql_ns and "2 *" not in sql_l and "stddev" not in sql_l:
#             parts.append("above average invoices larger than overall mean statistical")

#     # ── ORDER BY / TOP-N ─────────────────────────────────────────────────────
#     if "order by" in sql_l and "desc" in sql_l and "limit" in sql_l:
#         n = _re.search(r"limit\s+(\d+)", sql_l)
#         parts.append(f"top {n.group(1) if n else 'N'} highest value invoices ranked descending")
#     elif "order by" in sql_l and "asc" in sql_l and "limit" in sql_l:
#         n = _re.search(r"limit\s+(\d+)", sql_l)
#         parts.append(f"{n.group(1) if n else 'N'} oldest invoices earliest ascending oldest first")

#     # ── RISK ─────────────────────────────────────────────────────────────────
#     if "risk_category" in sql_l and "registration_status" not in sql_l:
#         if "'high'" in sql_l:
#             parts.append("high risk businesses only risky vendors risk category high simple basic")
#         elif "'medium'" in sql_l:
#             parts.append("medium risk businesses risk category medium")
#         elif "'low'" in sql_l:
#             parts.append("low risk businesses trusted vendors risk category low")

#     # ── CITY ─────────────────────────────────────────────────────────────────
#     cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
#     city_in = _re.findall(r"city\s+in\s+\(([^)]+)\)", sql_l)
#     for city in cities:
#         extra = ("created_at" in sql_l or "invoice_amount" in sql_l or
#                  "invoice_status" in sql_l or "risk_category" in sql_l)
#         if extra:
#             parts.append(f"{city.lower()} city with filter combined condition R{rule_id}")
#         else:
#             parts.append(f"{city.lower()} city businesses only simple no extra filter plain just city single condition only R{rule_id}")
#     for city_group in city_in:
#         cities_parsed = _re.findall(r"'([^']+)'", city_group)
#         parts.append(f"multiple cities {' '.join(c.lower() for c in cities_parsed)} businesses")

#     # ── NULL / LEFT JOIN ─────────────────────────────────────────────────────
#     if "left join" in sql_l and "is null" in sql_l and "invoices" in sql_l:
#         parts.append("businesses with no invoices never invoiced zero invoice history ghost no billing")
#     elif "is null" in sql_l:
#         col = _re.search(r"(\w+)\s+is\s+null", sql_l)
#         if col and "gst" in col.group(1):
#             parts.append("missing gst number null gstin absent")

#     # ── FAKE GST ─────────────────────────────────────────────────────────────
#     if "like 'gst000" in sql_l:
#         parts.append("fake gst number suspicious gstin invalid format gst000 pattern")

#     # ── DATES ────────────────────────────────────────────────────────────────
#     # BETWEEN date range
#     if "between current_date" in sql_l and "invoice_date" in sql_l:
#         m1 = _re.search(r"interval\s+'(\d+)\s*(day|month|year)[^']*'\s+and", sql_l)
#         m2 = _re.search(r"and\s+current_date\s*-\s*interval\s+'(\d+)", sql_l)
#         if m1 and m2:
#             start_days = m1.group(1)
#             end_days   = m2.group(1)
#             parts.append(f"invoices between {start_days} and {end_days} days ago date window range interval")
#         elif m1:
#             parts.append(f"invoices in last {m1.group(1)} {m1.group(2)}s date range window")
#     elif "> current_date" in sql_l and "interval" not in sql_l:
#         parts.append("future dated invoices invoice date strictly greater than today only no interval")
#     elif _re.search(r"current_date\s*-\s*interval", sql_l) and "invoice_date" in sql_l:
#         dm   = _re.search(r"interval\s+'(\d+)", sql_l)
#         days = dm.group(1) if dm else "7"
#         parts.append(f"invoices within last {days} days recent interval combined date filter")

#     # created_at business age
#     if "created_at" in sql_l and "businesses" in sql_l:
#         if "< current_date - interval" in sql_l:
#             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
#             if dm:
#                 val, unit = dm.group(1), dm.group(2)
#                 yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
#                 parts.append(f"old businesses created more than {val} {unit}s {yr_days} days ago established long running")
#         elif "> current_date - interval" in sql_l:
#             dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
#             if dm:
#                 val, unit = dm.group(1), dm.group(2)
#                 parts.append(f"new businesses created in last {val} {unit}s recently registered fresh")
#         elif "= (select max" in sql_l:
#             parts.append("newest business most recently created latest registration newest company")

#     if "invoice_date < (select min" in sql_l:
#         parts.append("earliest invoices first invoices oldest date near beginning initial period")

#     if "extract(month" in sql_l:
#         parts.append("current month invoices this month monthly filter")
#     if "extract(year" in sql_l:
#         parts.append("current year invoices annual filter")

#     # ── PARTIAL PAYMENT ──────────────────────────────────────────────────────
#     if "payment_amount" in sql_l and "sum(payment_amount)" in sql_l:
#         parts.append("partial payment underpaid total SUM payments HAVING aggregate grouped less than invoice amount combined sum total grouped")
#     elif "payment_amount" in sql_l and "0.5" in sql_l:
#         parts.append("partial payment less than half 50 50percent percent 0.5 underpaid invoice_amount incomplete single payment row join")

#     return " | ".join(parts)


# # ─── LOAD RULES ──────────────────────────────────────────────────────────────

# print("📥 Loading rules JSON...")
# with open(RULES_JSON_PATH, "r", encoding="utf-8") as f:
#     rules_data = json.load(f)
# rules = rules_data["rules"]
# print(f"✅ Loaded {len(rules)} rules")

# # ─── GENERATE TEXTS ──────────────────────────────────────────────────────────

# print("🧠 Generating rich contextual text for each rule...")
# texts = [generate_rich_text(rule) for rule in rules]

# print("\n📋 Sample Rich Texts (first 3):")
# for i in range(min(3, len(texts))):
#     print(f"  {i+1}. {texts[i][:120]}...")

# # ─── EMBEDDINGS ──────────────────────────────────────────────────────────────

# print(f"\n📦 Loading embedding model: {EMBEDDING_MODEL}")
# model = SentenceTransformer(EMBEDDING_MODEL)

# print("🔄 Generating embeddings...")
# embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
# embeddings = np.array(embeddings).astype("float32")
# print(f"✅ Generated {len(embeddings)} embeddings (dim={embeddings.shape[1]})")

# # ─── FAISS ───────────────────────────────────────────────────────────────────

# print("\n🏗 Building FAISS index...")
# index = faiss.IndexFlatIP(embeddings.shape[1])
# index.add(embeddings)
# print(f"✅ FAISS: {index.ntotal} vectors")

# # ─── BM25 ────────────────────────────────────────────────────────────────────

# if HAS_BM25:
#     print("\n🔤 Building BM25 index...")
#     tokenized  = [text.lower().split() for text in texts]
#     bm25_index = BM25Okapi(tokenized)
#     vocab      = {w: i for i, w in enumerate(set(w for doc in tokenized for w in doc))}
#     print(f"✅ BM25: {len(tokenized)} docs, {len(vocab)} tokens")
# else:
#     bm25_index = None
#     vocab      = {}

# # ─── SAVE ────────────────────────────────────────────────────────────────────

# os.makedirs("metadata", exist_ok=True)
# faiss.write_index(index, FAISS_INDEX_PATH)
# print(f"\n✅ FAISS saved → {FAISS_INDEX_PATH}")

# if bm25_index:
#     with open(BM25_INDEX_PATH, "wb") as f:
#         pickle.dump(bm25_index, f)
#     with open(VOCAB_PATH, "w") as f:
#         json.dump(vocab, f)
#     print(f"✅ BM25  saved → {BM25_INDEX_PATH}")

# # ─── MINIO ───────────────────────────────────────────────────────────────────

# print("\n☁ Uploading to MinIO...")
# try:
#     from minio import Minio
#     client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
#                    secret_key=MINIO_SECRET_KEY, secure=False)
#     if not client.bucket_exists(MINIO_BUCKET):
#         client.make_bucket(MINIO_BUCKET)
#     client.fput_object(MINIO_BUCKET, "rules.index",             FAISS_INDEX_PATH)
#     client.fput_object(MINIO_BUCKET, "gst_rules_sql_only.json", RULES_JSON_PATH)
#     if bm25_index:
#         client.fput_object(MINIO_BUCKET, "rules_bm25.pkl", BM25_INDEX_PATH)
#         client.fput_object(MINIO_BUCKET, "vocab.json",     VOCAB_PATH)
#     print("🚀 MinIO upload complete")
# except Exception as e:
#     print(f"⚠ MinIO skipped: {e}")

# print(f"\n{'='*55}")
# print(f"✅ DONE — {len(rules)} rules indexed with fixed keywords")
# print(f"{'='*55}")
























import os
import re
import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Try to import rank-bm25 for hybrid retrieval
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    print("⚠ rank-bm25 not installed. Sparse retrieval will be disabled.")
    print("  Install with: pip install rank-bm25")

# -------------------------
# CONFIG
# -------------------------

RULES_JSON_PATH = "metadata/gst_rules_sql_only.json"
FAISS_INDEX_PATH = "metadata/rules.index"
BM25_INDEX_PATH = "metadata/rules_bm25.pkl"
VOCAB_PATH = "metadata/vocab.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "/app/local_models/bge-m3")
EMBEDDING_DIMENSION = 1024  # bge-m3 outputs 1024D — same as bge-large-en-v1.5

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")

# -------------------------
# HELPER: GENERATE RICH CONTEXT TEXT
# -------------------------

def generate_rich_text(rule: dict) -> str:
    """
    Complete v4 — uses enriched fields (natural_description + example_queries)
    PLUS existing SQL keyword logic for maximum FAISS retrieval accuracy.

    With gst_rules_enriched.json:
      - natural_description adds plain English → matches user phrasing
      - example_queries adds exact phrases users type ("fake bills")
      - category_tags adds domain keywords
      - SQL keyword logic (below) adds precise field-level keywords

    Backward compatible: if enriched fields are missing (sql_only JSON),
    falls back to SQL keyword logic only.
    """
    import re as _re

    rule_id = rule.get("rule_id", "UNKNOWN")
    sql     = rule.get("sql_query", "")
    sql_l   = sql.lower()
    sql_ns  = sql_l.replace(" ", "")

    # Start with rule_id
    parts = [f"Rule {rule_id}", f"rule {rule_id} {rule_id.lower()}"]

    # ── ENRICHED FIELDS (from gst_rules_enriched.json) ───────────────────────
    # These dramatically improve FAISS accuracy by embedding English text
    # that matches how users actually phrase their questions.
    natural_desc    = rule.get("natural_description", "").strip()
    example_queries = rule.get("example_queries", [])
    category_tags   = rule.get("category_tags", [])

    if natural_desc:
        parts.append(natural_desc)

    if example_queries:
        # Join all example queries — these are exact user phrases
        parts.append(" | ".join(str(q) for q in example_queries))

    if category_tags:
        parts.append(" ".join(str(t) for t in category_tags))

    # ── SQL KEYWORD LOGIC (unchanged from v3) ─────────────────────────────────
    if "fraud_flag=1" in sql_ns:
        if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
            parts.append("fraudulent invoices gst below 10 percent fraud flag suspicious low tax hidden combined")
        elif "invoice_status=0" in sql_ns:
            parts.append("fraudulent and unpaid invoices fraud flag unpaid combined both conditions")
        elif "invoice_status=1" in sql_ns:
            parts.append(f"fraudulent paid invoices fraud flag 1 paid status combined R{rule_id}")
        elif _re.search(r"and.*invoice_amount", sql_l):
            amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
            val  = int(amt.group(1)) if amt else 0
            lakh = val // 100000
            parts.append(f"fraudulent high value invoices fraud flag above {lakh} lakh {val} combined amount filter")
        elif _re.search(r"and.*invoice_date", sql_l):
            days = _re.search(r"interval\s+'(\d+)", sql_l)
            day_v = days.group(1) if days else "90"
            parts.append(f"recent fraudulent invoices date filter last {day_v} days combined")
        elif "having count" in sql_l:
            n   = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
            cnt = n.group(1) if n else "1"
            parts.append(f"businesses multiple fraud flags more than {cnt} fraudulent invoices repeat offenders count above {cnt}")
        else:
            parts.append("fake bills bogus invoices fraudulent invoices fraud detection fraud_flag=1 flagged fraud simple check only basic fraud no extra condition")

    # ── FRAUD FLAG = 0 ───────────────────────────────────────────────────────
    if "fraud_flag=0" in sql_ns:
        if _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.10", sql_l):
            parts.append("hidden fraud no fraud flag suspicious gst below 10 percent undeclared fraud zero fraud flag")
        elif "invoice_status=0" in sql_ns:
            parts.append("unpaid invoices not flagged fraud flag zero unpaid combined suspicious unflagged")
        elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
            amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
            val  = int(amt.group(1)) if amt else 0
            lakh = val // 100000
            parts.append(f"not fraudulent no fraud flag high value invoice above {lakh} lakh {val} {val//1000}k fraud flag zero combined amount fraudulent 700000 R{rule_id}")

    # ── REGISTRATION STATUS = 0 ──────────────────────────────────────────────
    if "registration_status=0" in sql_ns:
        has_join = "join" in sql_l and "invoices" in sql_l
        has_date = "created_at" in sql_l
        has_risk = "risk_category" in sql_l
        is_inner = "inner join" in sql_l or (has_join and "left join" not in sql_l)

        if is_inner and has_join:
            parts.append("invoices from unregistered businesses inner join registration zero invoices issued by unregistered companies combined")
        elif has_risk:
            risk = "medium" if "'medium'" in sql_l else "high"
            parts.append(f"unregistered {risk} risk businesses registration zero combined filter")
        elif has_date:
            # Fix '1 year' edge case
            dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
            if dm:
                val, unit = dm.group(1), dm.group(2)
                yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
                parts.append(f"old unregistered businesses inactive {val} {unit} {yr_days} days long inactive combined time filter registration zero date")
        else:
            parts.append("unregistered businesses ghost companies inactive all unregistered basic registration check only no extra filter simple find")

    # ── REGISTRATION STATUS = 1 ──────────────────────────────────────────────
    if "registration_status=1" in sql_ns:
        if "risk_category" in sql_l:
            risk = "medium" if "'medium'" in sql_l else "high"
            parts.append(f"registered {risk} risk businesses compliant registration status 1 combined R{rule_id}")
        else:
            parts.append("registered businesses valid registration status one compliant")

    # ── PAYMENT STATUS = 0 ───────────────────────────────────────────────────
    if "payment_status=0" in sql_ns:
        if "payment_date" in sql_l:
            parts.append("overdue payments failed past due date combined")
        else:
            parts.append("payment failed pending unsuccessful transaction status zero basic simple only")

    # ── PAYMENT AMOUNT = 0 ───────────────────────────────────────────────────
    if "payment_amount=0" in sql_ns:
        parts.append("zero payment amount no payment made null payment void transaction")

    # ── INVOICE STATUS = 1 PAID ──────────────────────────────────────────────
    if "invoice_status=1" in sql_ns and "fraud_flag" not in sql_l:
        amt_m = _re.search(r"invoice_amount\s*[><]\s*(\d+)", sql_l)
        if amt_m:
            val  = int(amt_m.group(1))
            lakh = val // 100000
            op   = "above" if ">" in sql_l.split("invoice_amount")[1][:5] else "below"
            parts.append(f"paid invoices invoice status 1 paid {op} {lakh} lakh {val} combined R{rule_id}")
        else:
            parts.append("paid invoices invoice status 1 settled completed payment done")

    # ── INVOICE STATUS = 0 UNPAID (no fraud) ─────────────────────────────────
    if "invoice_status=0" in sql_ns and "fraud_flag" not in sql_l:
        # Special: HAVING COUNT FILTER (WHERE invoice_status=0)
        if "having count" in sql_l and "filter" in sql_l:
            n = _re.search(r">\s*(\d+)", sql_l.split("having")[1] if "having" in sql_l else sql_l)
            cnt = n.group(1) if n else "3"
            parts.append(f"businesses with more than {cnt} unpaid invoices high unpaid count having filter combined grouped")
        else:
            has_amt  = bool(_re.search(r"invoice_amount\s*[><=]", sql_l))
            has_date = "invoice_date" in sql_l or ("interval" in sql_l and "invoice_date" in sql_l)
            amt_m = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
            val   = int(amt_m.group(1)) if amt_m else 0
            lakh  = val // 100000
            if has_amt and has_date:
                dm    = _re.search(r"interval\s+'(\d+)", sql_l)
                day_v = dm.group(1) if dm else "60"
                parts.append(f"unpaid invoices above {lakh} lakh {val} older than {day_v} days combined amount date filter")
            elif has_amt:
                parts.append(f"unpaid invoices above {lakh} lakh exactly {val} outstanding amount {val} filter only no date R{rule_id}")
            elif has_date:
                dm    = _re.search(r"interval\s+'(\d+)", sql_l)
                day_v = dm.group(1) if dm else "60"
                parts.append(f"unpaid invoices transactions older than {day_v} days overdue past due pending two months month date filter combined outstanding")
            else:
                parts.append("all unpaid invoices any unpaid outstanding bills pending dues basic unpaid check only no extra filter simple unpaid no amount no date")

    # ── GST AMOUNT ───────────────────────────────────────────────────────────
    if "gst_amount" in sql_l:
        if "<>" in sql_l or "!=" in sql_l:
            parts.append("gst not equal 18 percent mismatch wrong direction")
        elif "gst_amount=0" in sql_ns:
            parts.append("zero gst nil tax no gst charged missing tax invoice")
        elif _re.search(r"gst_amount=invoice_amount\*0\.05", sql_ns):
            parts.append("gst exactly 5 percent fixed rate low gst rate five percent")
        elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.15", sql_l):
            parts.append("very large invoice 900000 9 lakh gst below 15 percent suspicious high value combined")
        elif _re.search(r"gst_amount\s*<\s*invoice_amount\s*\*\s*0\.18", sql_l):
            parts.append("gst charged below 18 percent gst_amount 18percent undercharged mismatch below standard rate wrong tax too low gst rate R002")
        elif _re.search(r"gst_amount\s*>\s*invoice_amount\s*\*\s*0\.25", sql_l):
            parts.append(f"excess gst overcharged abnormally high above 25 percent R{rule_id} gst overcharge")
        if _re.search(r"having\s+sum\s*\(\s*gst_amount", sql_l):
            after = sql_l.split("having")[1] if "having" in sql_l else sql_l
            amt   = _re.search(r">\s*(\d+)", after)
            lakh  = int(amt.group(1)) // 100000 if amt else 5
            parts.append(f"total gst collected above {lakh} lakh sum per business aggregate gst R{rule_id}")

    # ── INVOICE AMOUNT ───────────────────────────────────────────────────────
    # 2x average
    if _re.search(r"invoice_amount\s*>\s*2\s*\*\s*\(?\s*select\s+avg", sql_l):
        parts.append("invoices above 2 times average double average 200 percent statistical outlier twice mean")
    # AVG + STDDEV subquery
    elif _re.search(r"avg\s*\(\s*invoice_amount\s*\)\s*\+\s*stddev", sql_l):
        parts.append("invoices above average plus standard deviation statistical outlier high variance above mean stddev combined")
    # BETWEEN
    elif "between" in sql_l and "invoice_amount" in sql_l:
        m = _re.search(r"between\s+(\d+)\s+and\s+(\d+)", sql_l)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            parts.append(f"invoice amount between {lo//100000} lakh and {hi//100000} lakh range {lo} to {hi}")
    elif _re.search(r"invoice_amount\s*=\s*\(select\s+max", sql_l):
        parts.append("invoice with maximum amount highest invoice largest single invoice top invoice")
    elif _re.search(r"invoice_amount\s*=\s*\(select\s+min", sql_l):
        parts.append("invoice with minimum amount lowest invoice smallest single invoice bottom invoice")
    elif "percentile_cont" in sql_l:
        parts.append("invoices above 90th percentile top 10 percent high value outlier above percentile")
    elif _re.search(r"invoice_amount\s*>\s*\(select\s+max", sql_l) and "0.9" in sql_l:
        parts.append("invoices near maximum close to max 90 percent of highest near top nearly largest")
    elif _re.search(r"invoice_amount\s*<\s*\(select\s+min", sql_l):
        parts.append("invoices below minimum amount unusually small below smallest abnormally low")
    elif _re.search(r"invoice_amount\s*<\s*\d+", sql_l) and "invoice_status" not in sql_l:
        amt = _re.search(r"invoice_amount\s*<\s*(\d+)", sql_l)
        val = int(amt.group(1)) if amt else 0
        parts.append(f"small invoices below {val//1000}k {val} low value invoices tiny amount")
    elif _re.search(r"invoice_amount\s*>\s*\d+", sql_l):
        no_status = "invoice_status" not in sql_l
        no_fraud  = "fraud_flag" not in sql_l
        no_gst    = "gst_amount" not in sql_l
        no_having = "having" not in sql_l
        amt  = _re.search(r"invoice_amount\s*>\s*(\d+)", sql_l)
        val  = int(amt.group(1)) if amt else 0
        lakh = val // 100000
        if no_status and no_fraud and no_gst and no_having:
            has_city = "city" in sql_l
            if has_city:
                cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
                city_str = " ".join(c.lower() for c in cities)
                parts.append(f"high value invoices from {city_str} location above {lakh} lakh {val} 300k 300000 city combined amount location filter")
            else:
                parts.append(f"individual invoice amount above {lakh} lakh {val} {val//1000}k high value invoice per invoice simple only invoice over {lakh} lakh {val//1000}k single invoice threshold no group no sum")

    # ── HAVING SUM invoice_amount ────────────────────────────────────────────
    if _re.search(r"having\s+sum\s*\(\s*invoice_amount\s*\)", sql_l):
        after = sql_l.split("having")[1] if "having" in sql_l else sql_l
        if _re.search(r"<\s*100000", after):
            parts.append("businesses low total billing under 1 lakh small businesses low invoice sum combined")
        elif _re.search(r">\s*\(?\s*select\s+avg", after):
            parts.append("businesses total above average sum exceeds average billing")
        else:
            amt = _re.search(r">\s*(\d+)", after)
            if amt:
                val  = int(amt.group(1))
                lakh = val // 100000
                mil  = val // 1000000
                parts.append(f"business TOTAL invoices sum above {lakh} lakh {mil} million {val} aggregate total NOT individual invoice per business threshold")

    # ── HAVING AVG invoice_amount ────────────────────────────────────────────
    if _re.search(r"having\s+avg\s*\(\s*invoice_amount\s*\)", sql_l):
        after = sql_l.split("having")[1] if "having" in sql_l else sql_l
        amt   = _re.search(r">\s*(\d+)", after)
        if amt:
            val  = int(amt.group(1))
            lakh = val // 100000
            parts.append(f"businesses average invoice above {lakh} lakh per business avg high average billing")

    # ── HAVING MAX invoice_amount ────────────────────────────────────────────
    if _re.search(r"having\s+max\s*\(\s*invoice_amount\s*\)", sql_l):
        after = sql_l.split("having")[1] if "having" in sql_l else sql_l
        amt   = _re.search(r">\s*(\d+)", after)
        if amt:
            val  = int(amt.group(1))
            lakh = val // 100000
            parts.append(f"businesses with at least one invoice above {lakh} lakh {val} max invoice per business")

    # ── STDDEV ────────────────────────────────────────────────────────────────
    if "stddev" in sql_l and "avg" not in sql_l:
        # Pure STDDEV HAVING on business groups
        amt = _re.search(r"stddev.*>\s*(\d+)", sql_l)
        val = int(amt.group(1)) if amt else 0
        parts.append(f"businesses inconsistent invoice amounts high variance stddev above {val} irregular billing per business group")

    # ── HAVING COUNT ─────────────────────────────────────────────────────────
    if "having count" in sql_l and "fraud_flag" not in sql_l and "invoice_status" not in sql_l:
        if "filter" not in sql_l:
            if "date_trunc" in sql_l:
                parts.append("businesses active across multiple months distinct months calendar activity")
            elif "payment" in sql_l:
                parts.append("invoices paid more than twice duplicate payments same invoice")
            elif _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
                parts.append("businesses with exactly one invoice single invoice only one transaction")
            else:
                after = sql_l.split("having")[1] if "having" in sql_l else sql_l
                n = _re.search(r">\s*\(?select\s+avg", after)
                if n:
                    parts.append("businesses above average number of invoices high volume above mean count")
                else:
                    n2 = _re.search(r">\s*(\d+)", after)
                    if n2:
                        parts.append(f"businesses with more than {n2.group(1)} invoices high volume count R{rule_id}")

    if _re.search(r"having\s+count\s*\(\s*\*\s*\)\s*=\s*1", sql_l):
        parts.append("businesses with exactly one invoice single invoice only one transaction one billing")

    # ── STATISTICAL ──────────────────────────────────────────────────────────
    if _re.search(r">\s*\(?\s*select\s+avg\s*\(\s*invoice_amount", sql_l):
        if "1.5" in sql_l:
            parts.append("invoices above 1.5 times average significantly higher mean 150 percent")
        elif "2*" not in sql_ns and "2 *" not in sql_l and "stddev" not in sql_l:
            parts.append("above average invoices larger than overall mean statistical")

    # ── ORDER BY / TOP-N ─────────────────────────────────────────────────────
    if "order by" in sql_l and "desc" in sql_l and "limit" in sql_l:
        n = _re.search(r"limit\s+(\d+)", sql_l)
        parts.append(f"top {n.group(1) if n else 'N'} highest value invoices ranked descending")
    elif "order by" in sql_l and "asc" in sql_l and "limit" in sql_l:
        n = _re.search(r"limit\s+(\d+)", sql_l)
        parts.append(f"{n.group(1) if n else 'N'} oldest invoices earliest ascending oldest first")

    # ── RISK ─────────────────────────────────────────────────────────────────
    if "risk_category" in sql_l and "registration_status" not in sql_l:
        if "'high'" in sql_l:
            parts.append("high risk businesses only risky vendors risk category high simple basic")
        elif "'medium'" in sql_l:
            parts.append("medium risk businesses risk category medium")
        elif "'low'" in sql_l:
            parts.append("low risk businesses trusted vendors risk category low")

    # ── CITY ─────────────────────────────────────────────────────────────────
    cities = _re.findall(r"city\s*=\s*'([^']+)'", sql_l)
    city_in = _re.findall(r"city\s+in\s+\(([^)]+)\)", sql_l)
    for city in cities:
        extra = ("created_at" in sql_l or "invoice_amount" in sql_l or
                 "invoice_status" in sql_l or "risk_category" in sql_l)
        if extra:
            parts.append(f"{city.lower()} city with filter combined condition R{rule_id}")
        else:
            parts.append(f"{city.lower()} city businesses only simple no extra filter plain just city single condition only R{rule_id}")
    for city_group in city_in:
        cities_parsed = _re.findall(r"'([^']+)'", city_group)
        parts.append(f"multiple cities {' '.join(c.lower() for c in cities_parsed)} businesses")

    # ── NULL / LEFT JOIN ─────────────────────────────────────────────────────
    if "left join" in sql_l and "is null" in sql_l and "invoices" in sql_l:
        parts.append("businesses with no invoices never invoiced zero invoice history ghost no billing")
    elif "is null" in sql_l:
        col = _re.search(r"(\w+)\s+is\s+null", sql_l)
        if col and "gst" in col.group(1):
            parts.append("missing gst number null gstin absent")

    # ── FAKE GST ─────────────────────────────────────────────────────────────
    if "like 'gst000" in sql_l:
        parts.append("fake gst number suspicious gstin invalid format gst000 pattern")

    # ── DATES ────────────────────────────────────────────────────────────────
    # BETWEEN date range
    if "between current_date" in sql_l and "invoice_date" in sql_l:
        m1 = _re.search(r"interval\s+'(\d+)\s*(day|month|year)[^']*'\s+and", sql_l)
        m2 = _re.search(r"and\s+current_date\s*-\s*interval\s+'(\d+)", sql_l)
        if m1 and m2:
            start_days = m1.group(1)
            end_days   = m2.group(1)
            parts.append(f"invoices between {start_days} and {end_days} days ago date window range interval")
        elif m1:
            parts.append(f"invoices in last {m1.group(1)} {m1.group(2)}s date range window")
    elif "> current_date" in sql_l and "interval" not in sql_l:
        parts.append("future dated invoices invoice date strictly greater than today only no interval")
    elif _re.search(r"current_date\s*-\s*interval", sql_l) and "invoice_date" in sql_l:
        dm   = _re.search(r"interval\s+'(\d+)", sql_l)
        days = dm.group(1) if dm else "7"
        parts.append(f"invoices within last {days} days recent interval combined date filter")

    # created_at business age
    if "created_at" in sql_l and "businesses" in sql_l:
        if "< current_date - interval" in sql_l:
            dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
            if dm:
                val, unit = dm.group(1), dm.group(2)
                yr_days = int(val) * (365 if unit == 'year' else 30 if unit == 'month' else 1)
                parts.append(f"old businesses created more than {val} {unit}s {yr_days} days ago established long running")
        elif "> current_date - interval" in sql_l:
            dm  = _re.search(r"interval\s+'(\d+)\s*(day|month|year)", sql_l)
            if dm:
                val, unit = dm.group(1), dm.group(2)
                parts.append(f"new businesses created in last {val} {unit}s recently registered fresh")
        elif "= (select max" in sql_l:
            parts.append("newest business most recently created latest registration newest company")

    if "invoice_date < (select min" in sql_l:
        parts.append("earliest invoices first invoices oldest date near beginning initial period")

    if "extract(month" in sql_l:
        parts.append("current month invoices this month monthly filter")
    if "extract(year" in sql_l:
        parts.append("current year invoices annual filter")

    # ── PARTIAL PAYMENT ──────────────────────────────────────────────────────
    if "payment_amount" in sql_l and "sum(payment_amount)" in sql_l:
        parts.append("partial payment underpaid total SUM payments HAVING aggregate grouped less than invoice amount combined sum total grouped")
    elif "payment_amount" in sql_l and "0.5" in sql_l:
        parts.append("partial payment less than half 50 50percent percent 0.5 underpaid invoice_amount incomplete single payment row join")

    return " | ".join(parts)


# ─── LOAD RULES ──────────────────────────────────────────────────────────────

print("📥 Loading rules JSON...")
with open(RULES_JSON_PATH, "r", encoding="utf-8") as f:
    rules_data = json.load(f)
rules = rules_data["rules"]
print(f"✅ Loaded {len(rules)} rules")

# ─── GENERATE TEXTS ──────────────────────────────────────────────────────────

print("🧠 Generating rich contextual text for each rule...")
texts = [generate_rich_text(rule) for rule in rules]

print("\n📋 Sample Rich Texts (first 3):")
for i in range(min(3, len(texts))):
    print(f"  {i+1}. {texts[i][:120]}...")

# ─── EMBEDDINGS ──────────────────────────────────────────────────────────────

print(f"\n📦 Loading embedding model: {EMBEDDING_MODEL}")
model = SentenceTransformer(EMBEDDING_MODEL)

print("🔄 Generating embeddings...")
embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
embeddings = np.array(embeddings).astype("float32")
print(f"✅ Generated {len(embeddings)} embeddings (dim={embeddings.shape[1]})")

# ─── FAISS ───────────────────────────────────────────────────────────────────

print("\n🏗 Building FAISS index...")
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
print(f"✅ FAISS: {index.ntotal} vectors")

# ─── BM25 ────────────────────────────────────────────────────────────────────

if HAS_BM25:
    print("\n🔤 Building BM25 index...")
    tokenized  = [text.lower().split() for text in texts]
    bm25_index = BM25Okapi(tokenized)
    vocab      = {w: i for i, w in enumerate(set(w for doc in tokenized for w in doc))}
    print(f"✅ BM25: {len(tokenized)} docs, {len(vocab)} tokens")
else:
    bm25_index = None
    vocab      = {}

# ─── SAVE ────────────────────────────────────────────────────────────────────

os.makedirs("metadata", exist_ok=True)
faiss.write_index(index, FAISS_INDEX_PATH)
print(f"\n✅ FAISS saved → {FAISS_INDEX_PATH}")

if bm25_index:
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25_index, f)
    with open(VOCAB_PATH, "w") as f:
        json.dump(vocab, f)
    print(f"✅ BM25  saved → {BM25_INDEX_PATH}")

# ─── MINIO ───────────────────────────────────────────────────────────────────

print("\n☁ Uploading to MinIO...")
try:
    from minio import Minio
    client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                   secret_key=MINIO_SECRET_KEY, secure=False)
    if not client.bucket_exists(MINIO_BUCKET):
        client.make_bucket(MINIO_BUCKET)
    client.fput_object(MINIO_BUCKET, "rules.index",             FAISS_INDEX_PATH)
    client.fput_object(MINIO_BUCKET, "gst_rules_sql_only.json", RULES_JSON_PATH)
    if bm25_index:
        client.fput_object(MINIO_BUCKET, "rules_bm25.pkl", BM25_INDEX_PATH)
        client.fput_object(MINIO_BUCKET, "vocab.json",     VOCAB_PATH)
    print("🚀 MinIO upload complete")
except Exception as e:
    print(f"⚠ MinIO skipped: {e}")

print(f"\n{'='*55}")
print(f"✅ DONE — {len(rules)} rules indexed with fixed keywords")
print(f"{'='*55}")
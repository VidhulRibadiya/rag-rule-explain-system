# from fastapi import APIRouter, HTTPException
# from pydantic import BaseModel
# from typing import List, Optional
# import asyncio
# import re as _re

# from app.services.rewrite_service import rewrite_user_query
# from app.services.retrieval_service import retrieve_rule
# from app.services.explanation_service import generate_explanation
# from app.services.cache_service import get_cached_response, set_cached_response

# router = APIRouter()

# # ── Request / Response models ─────────────────────────────────────────────────

# class ChatRequest(BaseModel):
#     query: str

# class RuleResult(BaseModel):
#     rule_id:     str
#     sql_query:   str
#     explanation: str

# class ChatResponse(BaseModel):
#     original_query: str
#     expanded_query: str
#     rule_id:        str          # "R004" or "R004, R100" for multi
#     sql_query:      str          # single SQL or labeled multi-SQL
#     explanation:    str          # single explanation or combined
#     is_multi:       bool = False
#     rules:          List[RuleResult] = []   # populated only for multi-intent

# # ── Greeting / gibberish guard ────────────────────────────────────────────────

# _GREETING_PATTERNS = [
#     r'^(hello+|h+i+|hey+|helo+|howdy|sup|yo)\s*[!?.]*$',
#     r'^(hey\s+there|hi\s+there)\s*[!?.]*$',
#     r'^(good\s*(morning|afternoon|evening|night))\s*[!?.]*$',
#     r'^(bye|goodbye|thanks|thank\s*you|ok|okay|yes|no|sure|great)\s*[!?.]*$',
#     r'^(who\s*are\s*you|what\s*are\s*you|how\s*are\s*you)\s*[!?.]*$',
#     r'^[^a-zA-Z]*$',
# ]

# def _is_non_query(text: str) -> bool:
#     t = text.strip().lower()
#     if len(t.replace(' ','').replace('!','').replace('?','').replace('.','')) < 2:
#         return True
#     for pat in _GREETING_PATTERNS:
#         if _re.match(pat, t, _re.IGNORECASE):
#             return True
#     return False

# _GREETING_REPLY = (
#     "Hello! I'm a GST Audit Assistant. I can help you find SQL rules "
#     "for GST compliance analysis.\n\n"
#     "Try asking me things like:\n"
#     "• \"Show me unpaid invoices older than 60 days\"\n"
#     "• \"High value invoices from Delhi above 3 lakh\"\n"
#     "• \"Find businesses with multiple fraud flags\"\n"
#     "• \"GST charged below 18 percent\"\n"
#     "• \"I need to find fake bills and also identify unregistered companies\""
# )

# # ── Multi-intent splitter ─────────────────────────────────────────────────────

# _SPLIT_PATTERNS = [
#     r'\band\s+also\b',
#     r'\band\s+I\s+(?:also\s+)?(?:need|want|require)\b',
#     r'\bas\s+well\s+as\b',
#     r'\bin\s+addition\b',
#     r'\bfurthermore\b',
#     r'\bmoreover\b',
#     r'\bplus\b',
#     r'\balong\s+with\b',
#     r'(?<=\w),\s+and\s+(?=(?:find|get|show|list|identify|detect|I\s+(?:need|want)))',
# ]

# _STRIP_PREFIXES = [
#     r'^(?:I\s+)?(?:need|want|have)\s+to\s+',
#     r'^(?:I\s+(?:need|want)\s+)',
#     r'^(?:to\s+)',
#     r'^(?:find|get|show|list|identify|detect|retrieve|pull)\s+',
#     r'^(?:me|us)\s+',
#     r'^(?:all\s+)',
#     r'^(?:the\s+)',
# ]

# def _clean_intent(p: str) -> str:
#     """Strip common leading verb phrases from a split sub-query."""
#     p = p.strip().strip(',').strip('.').strip()
#     prev = None
#     while prev != p:
#         prev = p
#         for pat in _STRIP_PREFIXES:
#             p = _re.sub(pat, '', p, flags=_re.IGNORECASE).strip()
#     return p.strip()

# def split_multi_intent(query: str) -> List[str]:
#     """
#     Split a compound query into individual intent sub-queries.
#     Returns list with 1 item if no split found, or 2-3 items for compound queries.

#     Examples:
#       "fake bills and also unregistered companies"
#         → ["fake bills", "unregistered companies"]

#       "GST mismatch invoices as well as high risk businesses"
#         → ["GST mismatch invoices", "high risk businesses"]

#       "unpaid invoices over 4 lakh"
#         → ["unpaid invoices over 4 lakh"]   (no split)
#     """
#     q = query.strip()
#     for pat in _SPLIT_PATTERNS:
#         parts = _re.split(pat, q, flags=_re.IGNORECASE)
#         if len(parts) >= 2:
#             cleaned = [_clean_intent(p) for p in parts]
#             cleaned = [p for p in cleaned if len(p) > 3]
#             if len(cleaned) >= 2:
#                 print(f"🔀 Multi-intent detected: {len(cleaned)} intents → {cleaned}")
#                 return cleaned
#     return [query]

# # ── Core endpoint ─────────────────────────────────────────────────────────────

# @router.post("/explain",  response_model=ChatResponse)
# @router.post("/explain/", response_model=ChatResponse)
# async def chat_endpoint(request: ChatRequest):
#     try:
#         # ── 0. Greeting / gibberish guard ─────────────────────────────────────
#         if _is_non_query(request.query):
#             return ChatResponse(
#                 original_query=request.query,
#                 expanded_query="",
#                 rule_id="",
#                 sql_query="",
#                 explanation=_GREETING_REPLY,
#             )

#         # ── 1. Cache check (full original query) ──────────────────────────────
#         cached_data = get_cached_response(request.query)
#         if cached_data:
#             return ChatResponse(**cached_data)

#         # ── 2. Multi-intent detection ─────────────────────────────────────────
#         intents = split_multi_intent(request.query)

#         if len(intents) == 1:
#             # ── SINGLE INTENT: original fast path ─────────────────────────────
#             expanded_query = await rewrite_user_query(request.query)
#             rule = retrieve_rule(
#                 original_query=request.query,
#                 expanded_query=expanded_query
#             )

#             if not rule:
#                 return ChatResponse(
#                     original_query=request.query,
#                     expanded_query=expanded_query,
#                     rule_id="None",
#                     sql_query="None",
#                     explanation="I could not find a matching rule for your query. "
#                                 "Try rephrasing — for example: "
#                                 "\"fake bills\", \"unpaid invoices over 3 lakh\", "
#                                 "\"unregistered businesses\".",
#                 )

#             explanation = await generate_explanation(rule, request.query)
#             final_response = {
#                 "original_query": request.query,
#                 "expanded_query": expanded_query,
#                 "rule_id":        rule.get("rule_id", ""),
#                 "sql_query":      rule.get("sql_query", ""),
#                 "explanation":    explanation,
#                 "is_multi":       False,
#                 "rules":          [],
#             }
#             set_cached_response(request.query, final_response)
#             return ChatResponse(**final_response)

#         else:
#             # ── MULTI INTENT: parallel retrieval per sub-query ─────────────────
#             print(f"🔀 Running {len(intents)} parallel retrievals...")

#             # Rewrite each intent and retrieve in parallel
#             rewrite_tasks  = [rewrite_user_query(intent) for intent in intents]
#             expanded_list  = await asyncio.gather(*rewrite_tasks, return_exceptions=True)

#             # Retrieve rules (sequential to avoid overloading CPU-bound FAISS)
#             rules_found = []
#             seen_rule_ids = set()

#             for intent, expanded in zip(intents, expanded_list):
#                 exp = intent if isinstance(expanded, Exception) else expanded
#                 rule = retrieve_rule(original_query=intent, expanded_query=exp)
#                 if rule:
#                     rid = rule.get("rule_id", "")
#                     if rid not in seen_rule_ids:   # deduplicate
#                         seen_rule_ids.add(rid)
#                         rules_found.append((intent, rule))
#                         print(f"  ✅ Intent '{intent[:40]}' → {rid}")
#                     else:
#                         print(f"  ⚠ Intent '{intent[:40]}' → {rid} (duplicate, skipped)")
#                 else:
#                     print(f"  ❌ Intent '{intent[:40]}' → no rule found")

#             if not rules_found:
#                 return ChatResponse(
#                     original_query=request.query,
#                     expanded_query=", ".join(str(e) for e in expanded_list),
#                     rule_id="None",
#                     sql_query="None",
#                     explanation="I could not find matching rules for your query. "
#                                 "Try rephrasing each part separately.",
#                 )

#             # Generate explanations in parallel
#             explanation_tasks = [
#                 generate_explanation(rule, intent)
#                 for intent, rule in rules_found
#             ]
#             explanations = await asyncio.gather(*explanation_tasks, return_exceptions=True)

#             # Build structured rule list
#             rule_results: List[RuleResult] = []
#             for (intent, rule), expl in zip(rules_found, explanations):
#                 rule_results.append(RuleResult(
#                     rule_id     = rule.get("rule_id", ""),
#                     sql_query   = rule.get("sql_query", ""),
#                     explanation = expl if not isinstance(expl, Exception)
#                                        else "Explanation unavailable.",
#                 ))

#             # Build backward-compatible flat fields
#             rule_ids_str  = ", ".join(r.rule_id for r in rule_results)
#             sql_combined  = "\n\n".join(
#                 f"-- Rule {r.rule_id}\n{r.sql_query}" for r in rule_results
#             )
#             expl_combined = "\n\n".join(
#                 f"[{r.rule_id}] {r.explanation}" for r in rule_results
#             )

#             final_response = {
#                 "original_query": request.query,
#                 "expanded_query": ", ".join(
#                     str(e) for e in expanded_list
#                     if not isinstance(e, Exception)
#                 ),
#                 "rule_id":    rule_ids_str,
#                 "sql_query":  sql_combined,
#                 "explanation": expl_combined,
#                 "is_multi":   True,
#                 "rules":      [r.dict() for r in rule_results],
#             }
#             set_cached_response(request.query, final_response)
#             return ChatResponse(**final_response)

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

















from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import asyncio
import re as _re

from app.services.rewrite_service import rewrite_user_query
from app.services.retrieval_service import retrieve_rule
from app.services.explanation_service import generate_explanation
from app.services.cache_service import get_cached_response, set_cached_response

# Safe import — retrieve_top_rules added in latest retrieval_service.py
# If old retrieval_service.py is still deployed, falls back gracefully
try:
    from app.services.retrieval_service import retrieve_top_rules
except ImportError:
    def retrieve_top_rules(original_query, expanded_query="", top_k=3):
        """Fallback: use retrieve_rule when retrieve_top_rules not yet deployed."""
        rule = retrieve_rule(original_query=original_query, expanded_query=expanded_query)
        return [rule] if rule else []

router = APIRouter()

# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str

class RuleResult(BaseModel):
    rule_id:     str
    sql_query:   str
    explanation: str

class ChatResponse(BaseModel):
    original_query: str
    expanded_query: str
    rule_id:        str          # "R004" or "R004, R100" for multi
    sql_query:      str          # single SQL or labeled multi-SQL
    explanation:    str          # single explanation or combined
    is_multi:       bool = False
    rules:          List[RuleResult] = []   # populated only for multi-intent

# ── Greeting / gibberish guard ────────────────────────────────────────────────

_GREETING_PATTERNS = [
    r'^(hello+|h+i+|hey+|helo+|howdy|sup|yo)\s*[!?.]*$',
    r'^(hey\s+there|hi\s+there)\s*[!?.]*$',
    r'^(good\s*(morning|afternoon|evening|night))\s*[!?.]*$',
    r'^(bye|goodbye|thanks|thank\s*you|ok|okay|yes|no|sure|great)\s*[!?.]*$',
    r'^(who\s*are\s*you|what\s*are\s*you|how\s*are\s*you)\s*[!?.]*$',
    r'^[^a-zA-Z]*$',
]

def _is_non_query(text: str) -> bool:
    t = text.strip().lower()
    if len(t.replace(' ','').replace('!','').replace('?','').replace('.','')) < 2:
        return True
    for pat in _GREETING_PATTERNS:
        if _re.match(pat, t, _re.IGNORECASE):
            return True
    return False

_GREETING_REPLY = (
    "Hello! I'm a GST Audit Assistant. I can help you find SQL rules "
    "for GST compliance analysis.\n\n"
    "Try asking me things like:\n"
    "• \"Show me unpaid invoices older than 60 days\"\n"
    "• \"High value invoices from Delhi above 3 lakh\"\n"
    "• \"Find businesses with multiple fraud flags\"\n"
    "• \"GST charged below 18 percent\"\n"
    "• \"I need to find fake bills and also identify unregistered companies\""
)

# ── Multi-intent splitter ─────────────────────────────────────────────────────

_SPLIT_PATTERNS = [
    r'\band\s+also\b',
    r'\band\s+I\s+(?:also\s+)?(?:need|want|require)\b',
    r'\bas\s+well\s+as\b',
    r'\bin\s+addition\b',
    r'\bfurthermore\b',
    r'\bmoreover\b',
    r'\bplus\b',
    r'\balong\s+with\b',
    r'(?<=\w),\s+and\s+(?=(?:find|get|show|list|identify|detect|I\s+(?:need|want)))',
]

_STRIP_PREFIXES = [
    r'^(?:I\s+)?(?:need|want|have)\s+to\s+',
    r'^(?:I\s+(?:need|want)\s+)',
    r'^(?:to\s+)',
    r'^(?:find|get|show|list|identify|detect|retrieve|pull)\s+',
    r'^(?:me|us)\s+',
    r'^(?:all\s+)',
    r'^(?:the\s+)',
]

def _clean_intent(p: str) -> str:
    """Strip common leading verb phrases from a split sub-query."""
    p = p.strip().strip(',').strip('.').strip()
    prev = None
    while prev != p:
        prev = p
        for pat in _STRIP_PREFIXES:
            p = _re.sub(pat, '', p, flags=_re.IGNORECASE).strip()
    return p.strip()

def split_multi_intent(query: str) -> List[str]:
    """
    Split a compound query into individual intent sub-queries.
    Returns list with 1 item if no split found, or 2-3 items for compound queries.

    Examples:
      "fake bills and also unregistered companies"
        → ["fake bills", "unregistered companies"]

      "GST mismatch invoices as well as high risk businesses"
        → ["GST mismatch invoices", "high risk businesses"]

      "unpaid invoices over 4 lakh"
        → ["unpaid invoices over 4 lakh"]   (no split)
    """
    q = query.strip()
    for pat in _SPLIT_PATTERNS:
        parts = _re.split(pat, q, flags=_re.IGNORECASE)
        if len(parts) >= 2:
            cleaned = [_clean_intent(p) for p in parts]
            cleaned = [p for p in cleaned if len(p) > 3]
            if len(cleaned) >= 2:
                print(f"🔀 Multi-intent detected: {len(cleaned)} intents → {cleaned}")
                return cleaned
    return [query]

# ── Core endpoint ─────────────────────────────────────────────────────────────

@router.post("/explain",  response_model=ChatResponse)
@router.post("/explain/", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # ── 0. Greeting / gibberish guard ─────────────────────────────────────
        if _is_non_query(request.query):
            return ChatResponse(
                original_query=request.query,
                expanded_query="",
                rule_id="",
                sql_query="",
                explanation=_GREETING_REPLY,
            )

        # ── 1. Cache check (full original query) ──────────────────────────────
        cached_data = get_cached_response(request.query)
        if cached_data:
            return ChatResponse(**cached_data)

        # ── 2. Multi-intent detection ─────────────────────────────────────────
        intents = split_multi_intent(request.query)

        if len(intents) == 1:
            # ── SINGLE INTENT: retrieve top-3 relevant rules ───────────────
            expanded_query = await rewrite_user_query(request.query)

            # Get up to 3 best-matching rules (cross-encoder ranked)
            top_rules = retrieve_top_rules(
                original_query=request.query,
                expanded_query=expanded_query,
                top_k=3
            )

            # Nothing found
            if not top_rules:
                return ChatResponse(
                    original_query=request.query,
                    expanded_query=expanded_query,
                    rule_id="None",
                    sql_query="None",
                    explanation="I could not find a matching rule for your query. "
                                "Try rephrasing — for example: "
                                "\"fake bills\", \"unpaid invoices over 3 lakh\", "
                                "\"unregistered businesses\".",
                )

            # Exactly 1 rule — return as single (same as before)
            if len(top_rules) == 1:
                rule = top_rules[0]
                explanation = await generate_explanation(rule, request.query)
                final_response = {
                    "original_query": request.query,
                    "expanded_query": expanded_query,
                    "rule_id":        rule.get("rule_id", ""),
                    "sql_query":      rule.get("sql_query", ""),
                    "explanation":    explanation,
                    "is_multi":       False,
                    "rules":          [],
                }
                set_cached_response(request.query, final_response)
                return ChatResponse(**final_response)

            # 2 or 3 rules — return as multi (top-k display)
            explanation_tasks = [
                generate_explanation(rule, request.query)
                for rule in top_rules
            ]
            explanations = await asyncio.gather(*explanation_tasks, return_exceptions=True)

            rule_results: List[RuleResult] = []
            for rule, expl in zip(top_rules, explanations):
                rule_results.append(RuleResult(
                    rule_id     = rule.get("rule_id", ""),
                    sql_query   = rule.get("sql_query", ""),
                    explanation = expl if not isinstance(expl, Exception)
                                       else "Explanation unavailable.",
                ))

            rule_ids_str  = ", ".join(r.rule_id for r in rule_results)
            sql_combined  = "\n\n".join(
                f"-- Rule {r.rule_id}\n{r.sql_query}" for r in rule_results
            )
            expl_combined = "\n\n".join(
                f"[{r.rule_id}] {r.explanation}" for r in rule_results
            )

            final_response = {
                "original_query": request.query,
                "expanded_query": expanded_query,
                "rule_id":        rule_ids_str,
                "sql_query":      sql_combined,
                "explanation":    expl_combined,
                "is_multi":       True,
                "rules":          [r.dict() for r in rule_results],
            }
            set_cached_response(request.query, final_response)
            return ChatResponse(**final_response)

        else:
            # ── MULTI INTENT: parallel retrieval per sub-query ─────────────────
            print(f"🔀 Running {len(intents)} parallel retrievals...")

            # Rewrite each intent and retrieve in parallel
            rewrite_tasks  = [rewrite_user_query(intent) for intent in intents]
            expanded_list  = await asyncio.gather(*rewrite_tasks, return_exceptions=True)

            # Retrieve rules (sequential to avoid overloading CPU-bound FAISS)
            rules_found = []
            seen_rule_ids = set()

            for intent, expanded in zip(intents, expanded_list):
                exp = intent if isinstance(expanded, Exception) else expanded
                rule = retrieve_rule(original_query=intent, expanded_query=exp)
                if rule:
                    rid = rule.get("rule_id", "")
                    if rid not in seen_rule_ids:   # deduplicate
                        seen_rule_ids.add(rid)
                        rules_found.append((intent, rule))
                        print(f"  ✅ Intent '{intent[:40]}' → {rid}")
                    else:
                        print(f"  ⚠ Intent '{intent[:40]}' → {rid} (duplicate, skipped)")
                else:
                    print(f"  ❌ Intent '{intent[:40]}' → no rule found")

            if not rules_found:
                return ChatResponse(
                    original_query=request.query,
                    expanded_query=", ".join(str(e) for e in expanded_list),
                    rule_id="None",
                    sql_query="None",
                    explanation="I could not find matching rules for your query. "
                                "Try rephrasing each part separately.",
                )

            # Generate explanations in parallel
            explanation_tasks = [
                generate_explanation(rule, intent)
                for intent, rule in rules_found
            ]
            explanations = await asyncio.gather(*explanation_tasks, return_exceptions=True)

            # Build structured rule list
            rule_results: List[RuleResult] = []
            for (intent, rule), expl in zip(rules_found, explanations):
                rule_results.append(RuleResult(
                    rule_id     = rule.get("rule_id", ""),
                    sql_query   = rule.get("sql_query", ""),
                    explanation = expl if not isinstance(expl, Exception)
                                       else "Explanation unavailable.",
                ))

            # Build backward-compatible flat fields
            rule_ids_str  = ", ".join(r.rule_id for r in rule_results)
            sql_combined  = "\n\n".join(
                f"-- Rule {r.rule_id}\n{r.sql_query}" for r in rule_results
            )
            expl_combined = "\n\n".join(
                f"[{r.rule_id}] {r.explanation}" for r in rule_results
            )

            final_response = {
                "original_query": request.query,
                "expanded_query": ", ".join(
                    str(e) for e in expanded_list
                    if not isinstance(e, Exception)
                ),
                "rule_id":    rule_ids_str,
                "sql_query":  sql_combined,
                "explanation": expl_combined,
                "is_multi":   True,
                "rules":      [r.dict() for r in rule_results],
            }
            set_cached_response(request.query, final_response)
            return ChatResponse(**final_response)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
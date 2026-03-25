# import requests
# from app.core.config import OLLAMA_URL, LLM_MODEL

# def rewrite_query(user_query: str):
#     prompt = f"""
# Rewrite this user query into a clear business question:

# {user_query}
# """

#     response = requests.post(
#         OLLAMA_URL,
#         json={
#             "model": LLM_MODEL,
#             "prompt": prompt,
#             "stream": False
#         }
#     )

#     return response.json()["response"]










# """
# Few-Shot LLM Query Expansion Service

# This module implements intelligent query rewriting using a local Ollama LLM instance.
# The rewriter takes short, casual user questions and expands them into rich, detailed
# search queries containing database terminology, financial keywords, and explicit conditions.

# Features:
# - Few-shot prompt engineering with 4 examples
# - Expert system persona for GST domain knowledge
# - Async-compatible for non-blocking execution
# - Robust fallback: returns original query on LLM failure
# - Low temperature (0.1) for deterministic output
# - Connection pooling for performance

# Process:
#     User Query: "fake bills"
#          ↓
#     [Few-Shot Rewriter]
#          ↓
#     Expanded: "Retrieve invoices flagged for fraud, suspicious activity, 
#                or originating from high-risk businesses."
#          ↓
#     [Hybrid Retrieval] → Better matching!
# """

# import asyncio
# import httpx
# import logging
# from typing import Optional
# from app.core.config import OLLAMA_URL, LLM_MODEL

# # ===========================
# # LOGGING CONFIGURATION
# # ===========================

# logger = logging.getLogger(__name__)

# # ===========================
# # FEW-SHOT PROMPT TEMPLATE
# # ===========================

# REWRITE_PROMPT_TEMPLATE = """You are an expert GST database analyst. Your job is to rewrite short, casual user questions into detailed, rich search queries that contain database terminology, financial keywords, and explicit conditions. Do not answer the question; only output the expanded search string.

# ## Task:
# Rewrite the user's query to include:
# 1. Relevant database fields (e.g., fraud_flag, registration_status, gst_amount, invoice_status, invoice_amount)
# 2. Business domain keywords (e.g., fraudulent, inactive, GST mismatch, unpaid)
# 3. Explicit conditions (e.g., status=0, amount > 500000, gst_amount < 18%)
# 4. Related concepts and synonyms

# ## Few-Shot Examples:

# ### Example 1:
# User: "fake bills"
# Assistant: "Retrieve invoices flagged for fraud, suspicious activity, or originating from high-risk businesses. Include rules checking fraud_flag=1, high-risk business status, and fraudulent transaction patterns."

# ### Example 2:
# User: "gst mismatch"
# Assistant: "Find invoices where the calculated GST amount is less than or does not equal the standard 18% of the total invoice amount. Search for conditions like gst_amount < invoice_amount*0.18 or gst_amount <> invoice_amount*0.18, and tax compliance violations."

# ### Example 3:
# User: "unregistered guys"
# Assistant: "Show me records of businesses where the registration status is 0, inactive, or they are missing a valid GST number. Include conditions like registration_status=0, gst_number IS NULL, inactive business status, and unauthorized operations."

# ### Example 4:
# User: "big payments pending"
# Assistant: "List invoices with an invoice status of 0 or pending, where the total invoice amount exceeds the high-value threshold like 500000. Include rules for invoice_status=0, invoice_amount > 500000, unpaid invoices, and outstanding payment tracking."

# ## Now rewrite this user query:
# User: "{user_query}"
# Assistant: """

# # ===========================
# # ASYNC REWRITE FUNCTION
# # ===========================


# async def rewrite_user_query(user_input: str) -> str:
#     """
#     Rewrite a short user query into a detailed, rich search query using few-shot LLM.
    
#     Process:
#     1. Validate input (non-empty string)
#     2. Construct few-shot prompt with user input
#     3. Send to local Ollama instance asynchronously
#     4. Extract and clean response
#     5. Return expanded query OR original on failure
    
#     Few-Shot Benefits:
#     - The LLM learns from 4 concrete examples
#     - Teaches the model to add database fields (fraud_flag, registration_status, etc.)
#     - Teaches the model to include domain keywords (fraud, inactive, GST mismatch, etc.)
#     - Teaches the model to add explicit SQL conditions (status=0, > 500000, etc.)
#     - Low temperature (0.1) ensures deterministic, consistent output
    
#     Args:
#         user_input: Raw user query (e.g., "fake bills", "unregistered guys")
    
#     Returns:
#         str: Expanded query suitable for hybrid retrieval
#              OR original user_input if LLM fails
    
#     Example:
#         Input: "fraud"
#         Output: "Retrieve invoices flagged for fraud, suspicious activity, 
#                  or originating from high-risk businesses. Include rules checking 
#                  fraud_flag=1, high-risk business status, and fraudulent transaction patterns."
#     """
    
#     # ================================
#     # INPUT VALIDATION
#     # ================================
    
#     if not user_input or not user_input.strip():
#         logger.warning("Empty user input received, returning as-is")
#         return user_input
    
#     user_input = user_input.strip()
    
#     # ================================
#     # CONSTRUCT PROMPT
#     # ================================
    
#     final_prompt = REWRITE_PROMPT_TEMPLATE.format(user_query=user_input)
    
#     logger.info(f"🔄 Query Rewriting: '{user_input[:50]}...'")
    
#     # ================================
#     # CALL OLLAMA API (ASYNC)
#     # ================================
    
#     try:
#         # Use httpx for async HTTP requests
#         async with httpx.AsyncClient(timeout=30.0) as client:
            
#             logger.debug(f"📡 Sending request to Ollama: {OLLAMA_URL}")
            
#             response = await client.post(
#                 f"{OLLAMA_URL}",
#                 json={
#                     "model": LLM_MODEL,
#                     "prompt": final_prompt,
#                     "stream": False,
#                     "temperature": 0.1,  # Low temperature for deterministic output
#                     "top_p": 0.9,        # Nucleus sampling for diversity
#                     "top_k": 40,         # Top-K sampling
#                 },
#                 headers={
#                     "Content-Type": "application/json"
#                 }
#             )
            
#             # ================================
#             # PARSE RESPONSE
#             # ================================
            
#             if response.status_code != 200:
#                 logger.error(f"⚠ Ollama returned status {response.status_code}: {response.text}")
#                 logger.warning(f"🔄 Falling back to original query: '{user_input}'")
#                 return user_input
            
#             response_data = response.json()
#             expanded_query = response_data.get("response", "").strip()
            
#             if not expanded_query:
#                 logger.warning("⚠ Ollama returned empty response, falling back to original")
#                 return user_input
            
#             # ================================
#             # CLEAN UP RESPONSE
#             # ================================
            
#             # Remove common LLM artifacts
#             expanded_query = expanded_query.strip()
            
#             # Remove trailing explanation markers if present
#             if expanded_query.endswith(":"):
#                 expanded_query = expanded_query[:-1].strip()
            
#             # If response is very long (>500 chars), truncate and log
#             if len(expanded_query) > 500:
#                 logger.debug(f"⚠ Long expanded query ({len(expanded_query)} chars), may be verbose")
            
#             logger.info(f"✅ Query expanded successfully")
#             logger.debug(f"   Original: {user_input[:60]}")
#             logger.debug(f"   Expanded: {expanded_query[:100]}")
            
#             return expanded_query
    
#     except asyncio.TimeoutError:
#         logger.warning(f"⏱ Ollama request timed out (30s), falling back to original query")
#         logger.warning(f"   Original: '{user_input}'")
#         return user_input
    
#     except httpx.ConnectError:
#         logger.error(f"❌ Failed to connect to Ollama at {OLLAMA_URL}")
#         logger.warning(f"🔄 Is Ollama running? Falling back to original query")
#         logger.warning(f"   Original: '{user_input}'")
#         return user_input
    
#     except httpx.RequestError as e:
#         logger.error(f"❌ Ollama request error: {str(e)}")
#         logger.warning(f"🔄 Falling back to original query: '{user_input}'")
#         return user_input
    
#     except ValueError as e:
#         logger.error(f"❌ Failed to parse Ollama JSON response: {str(e)}")
#         logger.warning(f"🔄 Falling back to original query: '{user_input}'")
#         return user_input
    
#     except Exception as e:
#         logger.error(f"❌ Unexpected error during query rewriting: {str(e)}")
#         logger.warning(f"🔄 Falling back to original query: '{user_input}'")
#         return user_input


# # ===========================
# # SYNC WRAPPER (FOR SYNC ROUTES)
# # ===========================

# def rewrite_user_query_sync(user_input: str) -> str:
#     """
#     Synchronous wrapper for rewrite_user_query using asyncio.run().
    
#     Use this in FastAPI route handlers that are not async.
    
#     Args:
#         user_input: Raw user query
    
#     Returns:
#         str: Expanded query or original on failure
#     """
#     try:
#         # Run async function in sync context
#         return asyncio.run(rewrite_user_query(user_input))
#     except Exception as e:
#         logger.error(f"❌ Sync wrapper error: {str(e)}")
#         return user_input


# # ===========================
# # ADVANCED: BATCH REWRITING
# # ===========================

# async def rewrite_query_batch(queries: list) -> list:
#     """
#     Rewrite multiple queries concurrently (for advanced use cases).
    
#     Useful for query expansion with multiple variants.
    
#     Args:
#         queries: List of user input strings
    
#     Returns:
#         List of expanded queries (same length as input)
#     """
#     tasks = [rewrite_user_query(q) for q in queries]
#     results = await asyncio.gather(*tasks, return_exceptions=True)
    
#     # Handle exceptions in results
#     cleaned_results = []
#     for query, result in zip(queries, results):
#         if isinstance(result, Exception):
#             logger.warning(f"Batch rewrite failed for '{query}', using original")
#             cleaned_results.append(query)
#         else:
#             cleaned_results.append(result)
    
#     return cleaned_results










# import asyncio
# import httpx
# import logging
# from app.core.config import OLLAMA_URL

# logger = logging.getLogger(__name__)
# ACTUAL_LLM_MODEL = "llama3.2:3b"

# REWRITE_PROMPT = """You are an expert GST database analyst. Rewrite the user's short query into a detailed search query containing database keywords (fraud_flag, status, etc). Do not answer the question; only output the expanded search string.

# User: "{user_query}"
# Assistant: """

# async def rewrite_user_query(user_input: str) -> str:
#     if not user_input or not user_input.strip():
#         return user_input
    
#     user_input = user_input.strip()
#     final_prompt = REWRITE_PROMPT.format(user_query=user_input)
    
#     try:
#         # 👇 PRODUCTION FIX: 180 Second Hard Timeout
#         timeout_config = httpx.Timeout(180.0, connect=60.0)
#         async with httpx.AsyncClient(timeout=timeout_config) as client:
#             response = await client.post(
#                 OLLAMA_URL,
#                 json={
#                     "model": ACTUAL_LLM_MODEL,
#                     "prompt": final_prompt,
#                     "stream": False,
#                     "temperature": 0.1,
#                 },
#                 headers={"Content-Type": "application/json"}
#             )
            
#             if response.status_code != 200:
#                 return user_input
            
#             expanded_query = response.json().get("response", "").strip()
#             return expanded_query if expanded_query else user_input
            
#     except Exception as e:
#         logger.error(f"❌ Error during query rewriting: {str(e)}")
#         return user_input





"""
Few-Shot LLM Query Expansion Service

This module implements intelligent query rewriting using a local Ollama LLM instance.
The rewriter takes short, casual user questions and expands them into rich, detailed
search queries containing database terminology, financial keywords, and explicit conditions.

Features:
- Few-shot prompt engineering with 4 examples
- Expert system persona for GST domain knowledge
- Async-compatible for non-blocking execution
- Robust fallback: returns original query on LLM failure
- Low temperature (0.1) for deterministic output
- CPU-safe 180-second timeouts
"""

import asyncio
import httpx
import logging
from typing import Optional
from app.core.config import OLLAMA_URL

# ===========================
# LOGGING CONFIGURATION
# ===========================

logger = logging.getLogger(__name__)

# Hardcoded to ensure Docker doesn't use the wrong model
ACTUAL_LLM_MODEL = "llama3.2:3b"

# ===========================
# FEW-SHOT PROMPT TEMPLATE (Restored for High Accuracy)
# ===========================

REWRITE_PROMPT_TEMPLATE = """You are an expert GST compliance database analyst for India. Your ONLY job is to rewrite the user's short question into a detailed search string with database field names, SQL conditions, and financial keywords. Output ONLY the expanded search string — no explanations, no preamble.

## Rules:
- Convert amounts: "300k"→"300000", "5 lakh"→"500000", "2 months"→"60 days"  
- Include field names: fraud_flag, invoice_status, invoice_amount, gst_amount, registration_status, city, risk_category, created_at, payment_status
- Include SQL patterns: WHERE, HAVING COUNT, GROUP BY, JOIN, INTERVAL
- Add synonyms: pending=unpaid, fake=fraudulent, overdue=past due=older than

## Examples:

User: "fake bills"
Assistant: "fraudulent invoices fraud_flag=1 fake bills bogus suspicious fraud detection"

User: "gst mismatch"
Assistant: "gst_amount not equal 18 percent mismatch below undercharged gst_amount < invoice_amount*0.18 tax discrepancy"

User: "unregistered companies"
Assistant: "unregistered businesses registration_status=0 ghost companies no GST registration inactive unauthorized"

User: "big payments pending"
Assistant: "unpaid invoices invoice_status=0 high value invoice_amount > 500000 outstanding pending payment overdue"

User: "high value invoices over 300k from Delhi"
Assistant: "invoices city Delhi invoice_amount > 300000 high value 300000 location Delhi combined amount filter"

User: "pending transactions two months overdue"
Assistant: "unpaid invoices invoice_status=0 older than 60 days overdue past due two months date filter invoice_date < CURRENT_DATE - INTERVAL 60 days"

User: "businesses with no invoices"
Assistant: "businesses never invoiced zero invoice history LEFT JOIN is null ghost businesses no billing"

User: "GST charged very high"
Assistant: "gst_amount > invoice_amount*0.25 excess GST overcharged abnormally high 25 percent tax overcharge"

## Now rewrite:
User: "{user_query}"
Assistant: """

# ===========================
# ASYNC REWRITE FUNCTION
# ===========================

async def rewrite_user_query(user_input: str) -> str:
    if not user_input or not user_input.strip():
        logger.warning("Empty user input received, returning as-is")
        return user_input
    
    user_input = user_input.strip()
    final_prompt = REWRITE_PROMPT_TEMPLATE.format(user_query=user_input)
    
    logger.info(f"🔄 Query Rewriting: '{user_input[:50]}...'")
    
    try:
        # 180 Second Hard Timeout for CPU processing
        timeout_config = httpx.Timeout(180.0, connect=60.0)
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            
            logger.debug(f"📡 Sending request to Ollama: {OLLAMA_URL}")
            
            response = await client.post(
                f"{OLLAMA_URL}",
                json={
                    "model": ACTUAL_LLM_MODEL,
                    "prompt": final_prompt,
                    "stream": False,
                    "temperature": 0.1,  
                    "top_p": 0.9,        
                    "top_k": 40,         
                },
                headers={
                    "Content-Type": "application/json"
                }
            )
            
            if response.status_code != 200:
                logger.error(f"⚠ Ollama returned status {response.status_code}: {response.text}")
                logger.warning(f"🔄 Falling back to original query: '{user_input}'")
                return user_input
            
            response_data = response.json()
            expanded_query = response_data.get("response", "").strip()
            
            if not expanded_query:
                logger.warning("⚠ Ollama returned empty response, falling back to original")
                return user_input
            
            if expanded_query.endswith(":"):
                expanded_query = expanded_query[:-1].strip()
            
            logger.info(f"✅ Query expanded successfully")
            logger.debug(f"   Original: {user_input[:60]}")
            logger.debug(f"   Expanded: {expanded_query[:100]}")
            
            return expanded_query
    
    except Exception as e:
        logger.error(f"❌ Unexpected error during query rewriting: {str(e)}")
        logger.warning(f"🔄 Falling back to original query: '{user_input}'")
        return user_input

def rewrite_user_query_sync(user_input: str) -> str:
    try:
        return asyncio.run(rewrite_user_query(user_input))
    except Exception as e:
        logger.error(f"❌ Sync wrapper error: {str(e)}")
        return user_input

async def rewrite_query_batch(queries: list) -> list:
    tasks = [rewrite_user_query(q) for q in queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    cleaned_results = []
    for query, result in zip(queries, results):
        if isinstance(result, Exception):
            cleaned_results.append(query)
        else:
            cleaned_results.append(result)
    
    return cleaned_results
# # import os

# # # ===============================
# # # FILE PATHS
# # # ===============================

# # FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "metadata/rules.index")
# # RULES_PATH = os.getenv("RULES_PATH", "metadata/gst_rules_sql_only.json")
# # BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules_bm25.pkl")
# # # BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules.bm25")
# # VOCAB_PATH = os.getenv("VOCAB_PATH", "metadata/vocab.json")

# # # ===============================
# # # EMBEDDING MODELS
# # # ===============================

# # # Upgraded to stronger retrieval model (335M parameters)
# # EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")

# # # Legacy name for backward compatibility
# # MODEL_NAME = EMBEDDING_MODEL

# # # Cross-encoder for 2-stage reranking
# # CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-12-v2")

# # # Query expansion model (lightweight, for generating query variants)
# # QUERY_EXPANSION_MODEL = os.getenv("QUERY_EXPANSION_MODEL", "BAAI/bge-small-en-v1.5")

# # # Embedding dimension for BGE
# # EMBEDDING_DIMENSION = 1024

# # # ===============================
# # # RETRIEVAL SETTINGS
# # # ===============================

# # # ===============================
# # # ADVANCED RAG SETTINGS
# # # ===============================

# # # Stage 1: Fetch this many candidates from FAISS (for cross-encoder reranking)
# # TOP_K = int(os.getenv("TOP_K", "5"))
# # TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "10"))  # FAISS results
# # TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "10"))  # BM25 results

# # # Return only the top-1 best match after cross-encoder reranking
# # TOP_K_FINAL = 1

# # # Hybrid retrieval weights
# # DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.6"))  # FAISS importance
# # SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", "0.4"))  # BM25 importance

# # # Query expansion settings
# # QUERY_EXPANSION_ENABLED = os.getenv("QUERY_EXPANSION_ENABLED", "true").lower() == "true"
# # NUM_EXPANSION_QUERIES = int(os.getenv("NUM_EXPANSION_QUERIES", "3"))  # Additional queries to generate

# # # Hybrid retrieval
# # HYBRID_RETRIEVAL_ENABLED = os.getenv("HYBRID_RETRIEVAL_ENABLED", "true").lower() == "true"
# # USE_BM25 = os.getenv("USE_BM25", "true").lower() == "true"

# # # Advanced reranking
# # DIVERSITY_PENALTY = float(os.getenv("DIVERSITY_PENALTY", "0.1"))  # Reduce score for similar candidates
# # RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "10"))  # Rerank top 10 before final selection

# # # # ===============================
# # # # OLLAMA CONFIG
# # # # ===============================

# # # # ===============================
# # # # LLM ENHANCEMENT SETTINGS
# # # # ===============================

# # # OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")
# # # LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b:latest")

# # # # Use LLM for explanation generation
# # # LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
# # # LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# # # # Temperature for LLM (lower = more deterministic)
# # # LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# # # ===============================
# # # REDIS CONFIG
# # # ===============================

# # # ===============================
# # # CACHING & PERFORMANCE
# # # ===============================

# # REDIS_HOST = os.getenv("REDIS_HOST", "ruleexplain-redis")
# # REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
# # REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# # # Enable Redis caching for query results
# # REDIS_CACHING_ENABLED = os.getenv("REDIS_CACHING_ENABLED", "true").lower() == "true"
# # REDIS_CACHE_TTL = int(os.getenv("REDIS_CACHE_TTL", "3600"))  # seconds (1 hour)

# # # ===============================
# # # MINIO CONFIG
# # # ===============================

# # MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
# # MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
# # MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
# # MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")







# # # ===============================
# # # OLLAMA CONFIG
# # # ===============================

# # OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")

# # # 👇 THE FIX: Hardcode the exact model name you have installed, removing os.getenv
# # LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

# # # Use LLM for explanation generation
# # LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
# # LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# # # Temperature for LLM (lower = more deterministic)
# # LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# # # ... (scroll down a bit to the REWRITE section) ...

# # # ===============================
# # # QUERY REWRITING (Few-Shot LLM)
# # # ===============================

# # # Enable/disable query rewriting
# # QUERY_REWRITING_ENABLED = os.getenv("QUERY_REWRITING_ENABLED", "true").lower() == "true"

# # # Ollama parameters for rewriting
# # REWRITE_TEMPERATURE = float(os.getenv("REWRITE_TEMPERATURE", "0.1"))  
# # REWRITE_TIMEOUT = int(os.getenv("REWRITE_TIMEOUT", "30"))  

# # # 👇 THE FIX: Hardcode this one too
# # REWRITE_MODEL = "llama3.2:3b"























# import os

# # ===============================
# # FILE PATHS
# # ===============================

# FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "metadata/rules.index")
# RULES_PATH = os.getenv("RULES_PATH", "metadata/gst_rules_sql_only.json")
# BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules_bm25.pkl")
# # BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules.bm25")
# VOCAB_PATH = os.getenv("VOCAB_PATH", "metadata/vocab.json")

# # ===============================
# # EMBEDDING MODELS
# # ===============================

# # Upgraded to BGE-M3: 568M params, 1024D, 8192 token context, SOTA on MTEB
# # Same 1024D output as bge-large-en-v1.5 — FAISS index dimension unchanged
# # Local path used so Docker loads from volume mount (no internet needed at runtime)
# EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "/app/local_models/bge-m3")

# # Legacy name for backward compatibility
# MODEL_NAME = EMBEDDING_MODEL

# # Cross-encoder for 2-stage reranking
# # Upgraded to bge-reranker-large: 560M params, better BEIR scores than ms-marco-MiniLM
# # Local path used so Docker loads from volume mount (no internet needed at runtime)
# CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "/app/local_models/bge-reranker-large")

# # Query expansion model (lightweight, for generating query variants)
# QUERY_EXPANSION_MODEL = os.getenv("QUERY_EXPANSION_MODEL", "BAAI/bge-small-en-v1.5")

# # Embedding dimension for BGE
# EMBEDDING_DIMENSION = 1024

# # ===============================
# # RETRIEVAL SETTINGS
# # ===============================

# # ===============================
# # ADVANCED RAG SETTINGS
# # ===============================

# # Stage 1: Fetch this many candidates from FAISS (for cross-encoder reranking)
# TOP_K = int(os.getenv("TOP_K", "5"))
# TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "10"))  # FAISS results
# TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "10"))  # BM25 results

# # Return only the top-1 best match after cross-encoder reranking
# TOP_K_FINAL = 1

# # Hybrid retrieval weights
# DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.6"))  # FAISS importance
# SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", "0.4"))  # BM25 importance

# # Query expansion settings
# QUERY_EXPANSION_ENABLED = os.getenv("QUERY_EXPANSION_ENABLED", "true").lower() == "true"
# NUM_EXPANSION_QUERIES = int(os.getenv("NUM_EXPANSION_QUERIES", "3"))  # Additional queries to generate

# # Hybrid retrieval
# HYBRID_RETRIEVAL_ENABLED = os.getenv("HYBRID_RETRIEVAL_ENABLED", "true").lower() == "true"
# USE_BM25 = os.getenv("USE_BM25", "true").lower() == "true"

# # Advanced reranking
# DIVERSITY_PENALTY = float(os.getenv("DIVERSITY_PENALTY", "0.1"))  # Reduce score for similar candidates
# RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "10"))  # Rerank top 10 before final selection

# # # ===============================
# # # OLLAMA CONFIG
# # # ===============================

# # # ===============================
# # # LLM ENHANCEMENT SETTINGS
# # # ===============================

# # OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")
# # LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b:latest")

# # # Use LLM for explanation generation
# # LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
# # LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# # # Temperature for LLM (lower = more deterministic)
# # LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# # ===============================
# # REDIS CONFIG
# # ===============================

# # ===============================
# # CACHING & PERFORMANCE
# # ===============================

# REDIS_HOST = os.getenv("REDIS_HOST", "ruleexplain-redis")
# REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
# REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# # Enable Redis caching for query results
# REDIS_CACHING_ENABLED = os.getenv("REDIS_CACHING_ENABLED", "true").lower() == "true"
# REDIS_CACHE_TTL = int(os.getenv("REDIS_CACHE_TTL", "3600"))  # seconds (1 hour)

# # ===============================
# # MINIO CONFIG
# # ===============================

# MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
# MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
# MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
# MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")







# # ===============================
# # OLLAMA CONFIG
# # ===============================

# OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")

# # 👇 THE FIX: Hardcode the exact model name you have installed, removing os.getenv
# LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

# # Use LLM for explanation generation
# LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
# LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# # Temperature for LLM (lower = more deterministic)
# LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# # ... (scroll down a bit to the REWRITE section) ...

# # ===============================
# # QUERY REWRITING (Few-Shot LLM)
# # ===============================

# # Enable/disable query rewriting
# QUERY_REWRITING_ENABLED = os.getenv("QUERY_REWRITING_ENABLED", "true").lower() == "true"

# # Ollama parameters for rewriting
# REWRITE_TEMPERATURE = float(os.getenv("REWRITE_TEMPERATURE", "0.1"))  
# REWRITE_TIMEOUT = int(os.getenv("REWRITE_TIMEOUT", "30"))  

# # 👇 THE FIX: Hardcode this one too
# REWRITE_MODEL = "llama3.2:3b"













import os

# ===============================
# FILE PATHS
# ===============================

FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "metadata/rules.index")
RULES_PATH = os.getenv("RULES_PATH", "metadata/gst_rules_enriched.json")
BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules_bm25.pkl")
# BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "metadata/rules.bm25")
VOCAB_PATH = os.getenv("VOCAB_PATH", "metadata/vocab.json")

# ===============================
# EMBEDDING MODELS
# ===============================

# Upgraded to stronger retrieval model (335M parameters)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "/app/local_models/bge-m3")

# Legacy name for backward compatibility
MODEL_NAME = EMBEDDING_MODEL

# Cross-encoder for 2-stage reranking
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "/app/local_models/bge-reranker-large")

# Query expansion model (lightweight, for generating query variants)
QUERY_EXPANSION_MODEL = os.getenv("QUERY_EXPANSION_MODEL", "BAAI/bge-small-en-v1.5")

# Embedding dimension for BGE
EMBEDDING_DIMENSION = 1024

# ===============================
# RETRIEVAL SETTINGS
# ===============================

# ===============================
# ADVANCED RAG SETTINGS
# ===============================

# Stage 1: Fetch this many candidates from FAISS (for cross-encoder reranking)
TOP_K = int(os.getenv("TOP_K", "5"))
TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "10"))  # FAISS results
TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "10"))  # BM25 results

# Return only the top-1 best match after cross-encoder reranking
TOP_K_FINAL = 1

# Hybrid retrieval weights
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.6"))  # FAISS importance
SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", "0.4"))  # BM25 importance

# Query expansion settings
QUERY_EXPANSION_ENABLED = os.getenv("QUERY_EXPANSION_ENABLED", "true").lower() == "true"
NUM_EXPANSION_QUERIES = int(os.getenv("NUM_EXPANSION_QUERIES", "3"))  # Additional queries to generate

# Hybrid retrieval
HYBRID_RETRIEVAL_ENABLED = os.getenv("HYBRID_RETRIEVAL_ENABLED", "true").lower() == "true"
USE_BM25 = os.getenv("USE_BM25", "true").lower() == "true"

# Advanced reranking
DIVERSITY_PENALTY = float(os.getenv("DIVERSITY_PENALTY", "0.1"))  # Reduce score for similar candidates
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "10"))  # Rerank top 10 before final selection

# # ===============================
# # OLLAMA CONFIG
# # ===============================

# # ===============================
# # LLM ENHANCEMENT SETTINGS
# # ===============================

# OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")
# LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b:latest")

# # Use LLM for explanation generation
# LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
# LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# # Temperature for LLM (lower = more deterministic)
# LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# ===============================
# REDIS CONFIG
# ===============================

# ===============================
# CACHING & PERFORMANCE
# ===============================

REDIS_HOST = os.getenv("REDIS_HOST", "ruleexplain-redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# Enable Redis caching for query results
REDIS_CACHING_ENABLED = os.getenv("REDIS_CACHING_ENABLED", "true").lower() == "true"
REDIS_CACHE_TTL = int(os.getenv("REDIS_CACHE_TTL", "3600"))  # seconds (1 hour)

# ===============================
# MINIO CONFIG
# ===============================

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password123")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rule-metadata")







# ===============================
# OLLAMA CONFIG
# ===============================

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ruleexplain-ollama:11434/api/generate")

# 👇 THE FIX: Hardcode the exact model name you have installed, removing os.getenv
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

# Use LLM for explanation generation
LLM_EXPLANATION_ENABLED = os.getenv("LLM_EXPLANATION_ENABLED", "true").lower() == "true"
LLM_EXPLANATION_TIMEOUT = int(os.getenv("LLM_EXPLANATION_TIMEOUT", "10"))  # seconds

# Temperature for LLM (lower = more deterministic)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# ... (scroll down a bit to the REWRITE section) ...

# ===============================
# QUERY REWRITING (Few-Shot LLM)
# ===============================

# Enable/disable query rewriting
QUERY_REWRITING_ENABLED = os.getenv("QUERY_REWRITING_ENABLED", "true").lower() == "true"

# Ollama parameters for rewriting
REWRITE_TEMPERATURE = float(os.getenv("REWRITE_TEMPERATURE", "0.1"))  
REWRITE_TIMEOUT = int(os.getenv("REWRITE_TIMEOUT", "30"))  

# 👇 THE FIX: Hardcode this one too
REWRITE_MODEL = "llama3.2:3b"
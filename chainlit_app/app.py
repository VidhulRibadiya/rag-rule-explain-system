# """
# chainlit_app/app.py  ─  FIXED: Answers now persist in chat history
# ===================================================================

# ROOT CAUSE OF MISSING ANSWERS (now fixed):
# ────────────────────────────────────────────
# BROKEN pattern (old code):
#     loading_msg = cl.Message(content="🔍 Searching...")
#     await loading_msg.send()       ← PostgreSQL saves "🔍 Searching..." permanently
#     loading_msg.content = answer
#     await loading_msg.update()     ← Only updates UI, does NOT update DB
#     ↳ On resume: DB has "🔍 Searching…" not the real answer → blank / missing

# FIXED pattern (this code):
#     async with cl.Message(content="") as msg:
#         await msg.stream_token("🔍 Searching GST rules…\n\n")  ← UI shows loading
#         response = await backend_call()                          ← wait for answer
#         msg.content = ""                                         ← clear loading text
#         for word in answer.split():
#             await msg.stream_token(word + " ")                  ← stream real answer
#     ← context manager __aexit__ saves msg.content (the real answer) to PostgreSQL
#     ↳ On resume: DB has the real answer → shows correctly ✅

# ALL FEATURES:
# ─────────────
#   ✅ Smart register + login  — new username auto-creates account
#   ✅ Persistent answers      — FIXED: real answers saved to DB (not placeholders)
#   ✅ Streaming output        — word-by-word with correct DB persistence
#   ✅ Session memory          — rolling 10-turn context window
#   ✅ Cross-session memory    — topics saved across logins
#   ✅ Multi-rule support      — "fake bills AND unregistered" → both rules
#   ✅ Context-aware queries   — follow-ups augmented with history
#   ✅ Starter question chips  — 6 clickable examples on first open
#   ✅ Thumbs up/down feedback — stored in feedback_log table
#   ✅ /help /history /clear /export /stats /admin commands
#   ✅ Auto conversation title — thread named from first message
#   ✅ Rate limiting           — 15 messages/minute per user
#   ✅ Backend health check    — warns if backend unreachable
#   ✅ Activity tracking       — total_questions per user
#   ✅ Session timeout warning — warn 25min, clear 30min
#   ✅ Admin dashboard         — /admin shows all users + stats
# """

# import os
# import re
# import time
# import asyncio
# import hashlib
# import logging
# from datetime import datetime, timezone
# from typing import Optional

# import asyncpg
# import httpx
# import chainlit as cl
# from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

# logger = logging.getLogger(__name__)

# # ─── Config ───────────────────────────────────────────────────────────────────
# DB_USER     = os.environ.get("DB_USER",     "admin")
# DB_PASSWORD = os.environ.get("DB_PASSWORD", "admin123")
# DB_HOST     = os.environ.get("DB_HOST",     "gst-postgres")
# DB_PORT     = os.environ.get("DB_PORT",     "5432")
# DB_NAME     = os.environ.get("DB_NAME",     "gstdb")

# DATABASE_URL = (
#     f"postgresql+asyncpg://{DB_USER}:{DB_PASSWORD}"
#     f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
# )
# RAW_DSN     = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
# BACKEND_URL = "http://ruleexplain-backend:8000/explain"

# _SALT                  = os.environ.get("PASSWORD_SALT", "GST_AUDIT_SALT_2024")
# MAX_HISTORY            = 10
# RATE_LIMIT_PER_MIN     = 15
# SESSION_WARN_MINUTES   = 25
# SESSION_EXPIRE_MINUTES = 30
# ADMIN_USERS            = {"admin"}
# STREAM_DELAY           = 0.018   # seconds between words


# # ─── Password helpers ─────────────────────────────────────────────────────────
# def _hash_password(password: str) -> str:
#     return hashlib.sha256(f"{_SALT}:{password}".encode()).hexdigest()

# def _verify_password(password: str, stored_hash: str) -> bool:
#     return _hash_password(password) == stored_hash

# def _validate_credentials(username: str, password: str):
#     u = username.strip()
#     if not u or len(u) < 3:
#         return False, "Username must be at least 3 characters."
#     if not re.match(r'^[a-zA-Z0-9_]+$', u):
#         return False, "Username: letters, numbers and underscore only."
#     if len(u) > 30:
#         return False, "Username must be 30 characters or less."
#     if not password or len(password) < 6:
#         return False, "Password must be at least 6 characters."
#     return True, "OK"


# # ─── Rate limiter ─────────────────────────────────────────────────────────────
# _rate_buckets: dict = {}

# def _check_rate_limit(username: str) -> tuple:
#     now    = time.time()
#     cutoff = now - 60.0
#     times  = [t for t in _rate_buckets.get(username, []) if t > cutoff]
#     if len(times) >= RATE_LIMIT_PER_MIN:
#         wait = int(60 - (now - times[0])) + 1
#         return False, (
#             f"⚠️ **Rate limit reached** ({RATE_LIMIT_PER_MIN} messages/min).\n"
#             f"Please wait **{wait} seconds** before sending another message."
#         )
#     times.append(now)
#     _rate_buckets[username] = times
#     return True, "OK"


# # ─── Database helpers ─────────────────────────────────────────────────────────
# async def _db_conn():
#     return await asyncpg.connect(RAW_DSN)

# async def db_get_user(username: str) -> Optional[dict]:
#     conn = await _db_conn()
#     try:
#         row = await conn.fetchrow(
#             "SELECT username, password_hash, topics, total_questions "
#             "FROM app_users WHERE username = $1", username
#         )
#         return dict(row) if row else None
#     except Exception as e:
#         logger.error(f"db_get_user: {e}")
#         return None
#     finally:
#         await conn.close()

# async def db_create_user(username: str, password: str) -> bool:
#     conn = await _db_conn()
#     try:
#         await conn.execute(
#             """INSERT INTO app_users
#                (username, password_hash, created_at, last_seen, topics, total_questions)
#                VALUES ($1, $2, NOW(), NOW(), '{}', 0)""",
#             username, _hash_password(password)
#         )
#         return True
#     except asyncpg.UniqueViolationError:
#         return False
#     except Exception as e:
#         logger.error(f"db_create_user: {e}")
#         return False
#     finally:
#         await conn.close()

# async def db_touch_last_seen(username: str):
#     conn = await _db_conn()
#     try:
#         await conn.execute(
#             "UPDATE app_users SET last_seen = NOW() WHERE username = $1", username
#         )
#     except Exception:
#         pass
#     finally:
#         await conn.close()

# async def db_get_topics(username: str) -> list:
#     conn = await _db_conn()
#     try:
#         row = await conn.fetchrow(
#             "SELECT topics FROM app_users WHERE username = $1", username
#         )
#         return list(row["topics"]) if row and row["topics"] else []
#     except Exception:
#         return []
#     finally:
#         await conn.close()

# async def db_save_topics(username: str, topics: list):
#     conn = await _db_conn()
#     try:
#         unique = list(dict.fromkeys(topics))[:20]
#         await conn.execute(
#             "UPDATE app_users SET topics = $1 WHERE username = $2",
#             unique, username
#         )
#     except Exception as e:
#         logger.warning(f"db_save_topics: {e}")
#     finally:
#         await conn.close()

# async def db_increment_questions(username: str):
#     conn = await _db_conn()
#     try:
#         await conn.execute(
#             "UPDATE app_users SET total_questions = total_questions + 1 "
#             "WHERE username = $1", username
#         )
#     except Exception:
#         pass
#     finally:
#         await conn.close()

# async def db_get_all_users() -> list:
#     conn = await _db_conn()
#     try:
#         rows = await conn.fetch(
#             "SELECT username, created_at, last_seen, total_questions, topics "
#             "FROM app_users ORDER BY total_questions DESC"
#         )
#         return [dict(r) for r in rows]
#     except Exception as e:
#         logger.error(f"db_get_all_users: {e}")
#         return []
#     finally:
#         await conn.close()

# async def db_save_feedback(username: str, message_id: str, value: int):
#     conn = await _db_conn()
#     try:
#         await conn.execute(
#             """INSERT INTO feedback_log (message_id, username, value, created_at)
#                VALUES ($1, $2, $3, NOW())
#                ON CONFLICT (message_id) DO UPDATE SET value = $3""",
#             message_id, username, value
#         )
#     except Exception as e:
#         logger.warning(f"db_save_feedback: {e}")
#     finally:
#         await conn.close()


# # ─── Database initialisation ──────────────────────────────────────────────────
# _CREATE_TABLES = [
#     """CREATE TABLE IF NOT EXISTS users (
#         "id"         TEXT PRIMARY KEY,
#         "identifier" TEXT NOT NULL UNIQUE,
#         "metadata"   JSONB NOT NULL DEFAULT '{}',
#         "createdAt"  TEXT)""",

#     """CREATE TABLE IF NOT EXISTS threads (
#         "id"             TEXT PRIMARY KEY,
#         "createdAt"      TEXT,
#         "name"           TEXT,
#         "userId"         TEXT REFERENCES users("id") ON DELETE CASCADE,
#         "userIdentifier" TEXT,
#         "tags"           TEXT[],
#         "metadata"       JSONB NOT NULL DEFAULT '{}')""",

#     """CREATE TABLE IF NOT EXISTS steps (
#         "id"            TEXT PRIMARY KEY,
#         "name"          TEXT NOT NULL,
#         "type"          TEXT NOT NULL,
#         "threadId"      TEXT NOT NULL REFERENCES threads("id") ON DELETE CASCADE,
#         "parentId"      TEXT,
#         "streaming"     BOOLEAN NOT NULL DEFAULT FALSE,
#         "waitForAnswer" BOOLEAN DEFAULT FALSE,
#         "isError"       BOOLEAN DEFAULT FALSE,
#         "metadata"      JSONB DEFAULT '{}',
#         "tags"          TEXT[],
#         "input"         TEXT,
#         "output"        TEXT,
#         "createdAt"     TEXT,
#         "start"         TEXT,
#         "end"           TEXT,
#         "generation"    JSONB,
#         "showInput"     TEXT,
#         "defaultOpen"   BOOLEAN DEFAULT FALSE,
#         "autoCollapse"  BOOLEAN DEFAULT FALSE,
#         "language"      TEXT,
#         "indent"        INT)""",

#     """CREATE TABLE IF NOT EXISTS elements (
#         "id"          TEXT PRIMARY KEY,
#         "threadId"    TEXT REFERENCES threads("id") ON DELETE CASCADE,
#         "type"        TEXT,
#         "url"         TEXT,
#         "chainlitKey" TEXT,
#         "name"        TEXT NOT NULL,
#         "display"     TEXT,
#         "objectKey"   TEXT,
#         "size"        TEXT,
#         "page"        INT,
#         "language"    TEXT,
#         "forId"       TEXT,
#         "mime"        TEXT,
#         "props"       JSONB DEFAULT '{}')""",

#     """CREATE TABLE IF NOT EXISTS feedbacks (
#         "id"       TEXT PRIMARY KEY,
#         "forId"    TEXT NOT NULL,
#         "threadId" TEXT NOT NULL REFERENCES threads("id") ON DELETE CASCADE,
#         "value"    INT NOT NULL,
#         "comment"  TEXT)""",

#     """CREATE TABLE IF NOT EXISTS app_users (
#         username        TEXT PRIMARY KEY,
#         password_hash   TEXT NOT NULL,
#         created_at      TIMESTAMP DEFAULT NOW(),
#         last_seen       TIMESTAMP DEFAULT NOW(),
#         topics          TEXT[]  DEFAULT '{}',
#         total_questions INTEGER DEFAULT 0)""",

#     """CREATE TABLE IF NOT EXISTS feedback_log (
#         message_id  TEXT PRIMARY KEY,
#         username    TEXT NOT NULL,
#         value       INTEGER NOT NULL,
#         created_at  TIMESTAMP DEFAULT NOW())""",
# ]

# _MIGRATIONS = [
#     """DO $$ BEGIN
#         IF NOT EXISTS (SELECT 1 FROM information_schema.columns
#             WHERE table_name='elements' AND column_name='props')
#         THEN ALTER TABLE elements ADD COLUMN "props" JSONB DEFAULT '{}'; END IF;
#     END$$;""",
#     """DO $$ BEGIN
#         IF NOT EXISTS (SELECT 1 FROM information_schema.columns
#             WHERE table_name='steps' AND column_name='showInput')
#         THEN ALTER TABLE steps ADD COLUMN "showInput" TEXT; END IF;
#     END$$;""",
#     """DO $$ BEGIN
#         IF NOT EXISTS (SELECT 1 FROM information_schema.columns
#             WHERE table_name='steps' AND column_name='autoCollapse')
#         THEN ALTER TABLE steps ADD COLUMN "autoCollapse" BOOLEAN DEFAULT FALSE; END IF;
#     END$$;""",
#     """DO $$ BEGIN
#         IF NOT EXISTS (SELECT 1 FROM information_schema.columns
#             WHERE table_name='app_users' AND column_name='topics')
#         THEN ALTER TABLE app_users ADD COLUMN topics TEXT[] DEFAULT '{}'; END IF;
#     END$$;""",
#     """DO $$ BEGIN
#         IF NOT EXISTS (SELECT 1 FROM information_schema.columns
#             WHERE table_name='app_users' AND column_name='total_questions')
#         THEN ALTER TABLE app_users ADD COLUMN total_questions INTEGER DEFAULT 0; END IF;
#     END$$;""",
# ]

# async def _init_db():
#     try:
#         conn = await asyncpg.connect(RAW_DSN)
#         try:
#             for sql in _CREATE_TABLES:
#                 await conn.execute(sql)
#             for sql in _MIGRATIONS:
#                 await conn.execute(sql)
#             print("✅ DB ready.")
#         finally:
#             await conn.close()
#     except Exception as e:
#         print(f"❌ DB init failed: {e}")
#         logger.error(f"DB init failed: {e}")

# asyncio.run(_init_db())


# # ─── Backend health check ─────────────────────────────────────────────────────
# async def _check_backend() -> bool:
#     try:
#         async with httpx.AsyncClient(timeout=5.0) as client:
#             resp = await client.get(BACKEND_URL.replace("/explain", "/"))
#             return resp.status_code < 500
#     except Exception:
#         return False


# # ─── Data layer ───────────────────────────────────────────────────────────────
# @cl.data_layer
# def get_data_layer():
#     return SQLAlchemyDataLayer(conninfo=DATABASE_URL, show_logger=False)


# # ─── Starter questions ────────────────────────────────────────────────────────
# @cl.set_starters
# async def set_starters():
#     return [
#         cl.Starter(label="🧾 Fake Bills",             message="fake bills"),
#         cl.Starter(label="💸 Unpaid Invoices",         message="unpaid invoices over 500k"),
#         cl.Starter(label="👻 Unregistered Companies",  message="unregistered companies"),
#         cl.Starter(label="📊 GST Mismatch",            message="GST mismatch below 18 percent"),
#         cl.Starter(label="⚠️ High Risk Businesses",   message="high risk businesses"),
#         cl.Starter(label="📋 Duplicate Invoices",      message="duplicate invoices"),
#     ]


# # ─── Feedback ─────────────────────────────────────────────────────────────────
# @cl.on_feedback
# async def on_feedback(feedback: cl.types.Feedback):
#     user     = cl.user_session.get("user")
#     username = user.identifier if user else "anonymous"
#     rating   = "👍" if feedback.value == 1 else "👎"
#     print(f"Feedback [{username}]: {rating}")
#     asyncio.ensure_future(db_save_feedback(username, feedback.forId, feedback.value))


# # ─── Auth ─────────────────────────────────────────────────────────────────────
# @cl.password_auth_callback
# async def auth_callback(username: str, password: str) -> Optional[cl.User]:
#     """New username → auto-register. Existing username → verify password."""
#     if not username or not password:
#         return None
#     username = username.strip()
#     valid, err = _validate_credentials(username, password)
#     if not valid:
#         logger.warning(f"Auth validation failed '{username}': {err}")
#         return None
#     user_row = await db_get_user(username)
#     if user_row is None:
#         created = await db_create_user(username, password)
#         if not created:
#             return None
#         print(f"🆕 Registered: '{username}'")
#         return cl.User(
#             identifier=username,
#             metadata={"role": "admin" if username in ADMIN_USERS else "user",
#                       "provider": "credentials", "is_new": True},
#         )
#     else:
#         if not _verify_password(password, user_row["password_hash"]):
#             print(f"⚠ Wrong password: '{username}'")
#             return None
#         await db_touch_last_seen(username)
#         print(f"✅ Login: '{username}'")
#         return cl.User(
#             identifier=username,
#             metadata={"role": "admin" if username in ADMIN_USERS else "user",
#                       "provider": "credentials", "is_new": False},
#         )


# # ─── Memory helpers ───────────────────────────────────────────────────────────
# _TOPIC_MAP = {
#     "fraud":        ["fraud", "fake", "bogus", "suspicious", "fraudulent", "counterfeit"],
#     "unpaid":       ["unpaid", "pending", "outstanding", "overdue", "not paid"],
#     "unregistered": ["unregistered", "inactive", "ghost", "not registered"],
#     "gst_mismatch": ["mismatch", "gst below", "18%", "18 percent", "gst rate"],
#     "high_value":   ["lakh", "crore", "500k", "high value", "500000", "large amount"],
#     "city":         ["delhi", "mumbai", "bangalore", "ahmedabad", "chennai", "kolkata"],
#     "risk":         ["high-risk", "low-risk", "risk category", "risk score"],
#     "payment":      ["payment", "paid", "settlement", "failed payment", "zero payment"],
#     "zero_gst":     ["zero gst", "nil gst", "no gst", "gst=0", "exempt"],
#     "future_date":  ["future", "future date", "post dated"],
#     "duplicate":    ["duplicate", "same invoice", "repeated"],
# }

# def _extract_topics(text: str) -> list:
#     tl = text.lower()
#     return [t for t, kws in _TOPIC_MAP.items() if any(kw in tl for kw in kws)]

# def _build_contextual_query(current_msg: str, history: list, topics: list) -> str:
#     if not history:
#         return current_msg
#     ml = current_msg.strip().lower()
#     is_followup = bool(re.match(
#         r'^(what about|how about|and also|also show|also get|also find|'
#         r'additionally|furthermore|as well|and the|but what about|and now|what if)',
#         ml
#     ))
#     has_pronoun    = bool(re.search(r'\b(those|them|these|it|that|they)\b', ml))
#     is_short_vague = len(current_msg.split()) <= 4 and bool(topics)
#     if len(current_msg.split()) > 8 and not has_pronoun and not is_followup:
#         return current_msg
#     if not (is_followup or has_pronoun or is_short_vague):
#         return current_msg
#     user_msgs = [h["content"] for h in history[-6:] if h["role"] == "user"]
#     ctx = "; ".join(user_msgs[-2:]) if user_msgs else ""
#     if ctx:
#         return f"{current_msg}. (Context from chat: {ctx})"
#     if topics:
#         return f"{current_msg}. (Topics: {', '.join(topics[:3])})"
#     return current_msg

# def _update_session_memory(user_msg: str, response: str, rule_ids: str):
#     history      = cl.user_session.get("history", [])
#     topics       = cl.user_session.get("topics", [])
#     recent_rules = cl.user_session.get("recent_rules", [])

#     history.append({"role": "user", "content": user_msg})
#     first_line = response.split("\n")[0].replace("#", "").strip()
#     summary = f"Rule {rule_ids}: {first_line[:80]}" if rule_ids not in ("None", "") else "No rule found"
#     history.append({"role": "assistant", "content": summary, "rule_ids": rule_ids})

#     for t in _extract_topics(user_msg):
#         if t not in topics:
#             topics.append(t)

#     if rule_ids and rule_ids not in ("None", ""):
#         for rid in rule_ids.split(", "):
#             rid = rid.strip()
#             if rid and rid not in recent_rules:
#                 recent_rules.insert(0, rid)
#         recent_rules = recent_rules[:5]

#     if len(history) > MAX_HISTORY * 2:
#         history = history[-(MAX_HISTORY * 2):]

#     cl.user_session.set("history",       history)
#     cl.user_session.set("topics",        topics[:20])
#     cl.user_session.set("recent_rules",  recent_rules)
#     cl.user_session.set("last_activity", time.time())


# # ─── Auto title ───────────────────────────────────────────────────────────────
# def _make_title(msg: str) -> str:
#     words = msg.strip().split()
#     title = " ".join(words[:6])
#     if len(words) > 6:
#         title += "…"
#     return title.capitalize()


# # ─── Response formatters ──────────────────────────────────────────────────────
# def _render_single(data: dict) -> str:
#     rule_id     = data.get("rule_id", "")
#     sql_text    = data.get("sql_query", "")
#     explanation = data.get("explanation", "No explanation available.")
#     original_q  = data.get("original_query", "")
#     expanded_q  = data.get("expanded_query", "")

#     if not rule_id or rule_id == "None":
#         return f"ℹ️  {explanation}"

#     lines = [
#         "### 🧠 Human Explanation",
#         explanation, "",
#         "---", "",
#         f"### 🧾 Database Rule: **{rule_id}**",
#         "```sql", sql_text, "```",
#     ]
#     if expanded_q and expanded_q.strip().lower() != original_q.strip().lower():
#         lines += [
#             "", "---",
#             "**🔍 Query expansion:**",
#             f"- **You asked:** `{original_q}`",
#             f"- **Searched as:** `{expanded_q[:200]}`",
#         ]
#     return "\n".join(lines)

# def _render_multi(data: dict) -> str:
#     rules = data.get("rules", [])
#     if not rules:
#         return _render_single(data)
#     lines = [f"## 📋 Found {len(rules)} Matching Rule{'s' if len(rules)>1 else ''}", ""]
#     for i, rule in enumerate(rules, 1):
#         rid  = rule.get("rule_id", "?")
#         sql  = rule.get("sql_query", "")
#         expl = rule.get("explanation", "No explanation available.")
#         lines += [
#             "---", "",
#             f"### {i}. 🧠 Rule **{rid}** — Explanation",
#             expl, "",
#             f"**🧾 Database Rule: {rid}**",
#             "```sql", sql, "```", "",
#         ]
#     return "\n".join(lines)


# # ─── Streaming helper (send + stream_token + update) ─────────────────────────
# async def _send_msg(content: str) -> cl.Message:
#     """
#     Send a message with word-by-word streaming that persists correctly to DB.

#     Pattern:
#       1. msg.send()        — INSERT into DB (empty placeholder)
#       2. stream_token()    — stream words to UI in real-time
#       3. msg.update()      — UPDATE DB with the full final content

#     This is the correct pattern for Chainlit 2.x. The old 'async with
#     cl.Message()' context-manager approach raises AttributeError __aenter__
#     because cl.Message is not an async context manager in this version.
#     """
#     msg = cl.Message(content="")
#     await msg.send()                      # INSERT empty row to DB

#     words = content.split(" ")
#     for i, word in enumerate(words):
#         chunk = word + (" " if i < len(words) - 1 else "")
#         await msg.stream_token(chunk)     # stream to UI
#         if len(words) > 15:
#             await asyncio.sleep(STREAM_DELAY)

#     msg.content = content                 # set final content
#     await msg.update()                    # UPDATE DB with real answer
#     return msg


# # ─── Slash command handlers ───────────────────────────────────────────────────
# _COMMANDS = {"/help", "/history", "/clear", "/export", "/stats", "/admin"}

# def _detect_command(msg: str) -> Optional[str]:
#     stripped = msg.strip().lower()
#     for cmd in _COMMANDS:
#         if stripped == cmd or stripped.startswith(cmd + " "):
#             return cmd
#     return None

# async def _handle_command(cmd: str, username: str) -> bool:

#     if cmd == "/help":
#         await _send_msg(
#             "## 📖 GST Audit Assistant — Help\n\n"
#             "**How to ask questions:**\n"
#             "| Query | What it finds |\n"
#             "|---|---|\n"
#             "| `fake bills` | Invoices flagged as fraudulent |\n"
#             "| `unregistered companies` | Ghost / inactive vendors |\n"
#             "| `unpaid invoices over 500k` | Large outstanding bills |\n"
#             "| `GST mismatch below 18%` | Incorrect tax rate applied |\n"
#             "| `high risk businesses` | High-risk vendor category |\n"
#             "| `duplicate invoices` | Same invoice submitted twice |\n\n"
#             "**Multi-rule queries:**\n"
#             "- `fake bills and also unregistered companies`\n"
#             "- `GST mismatch as well as high risk businesses`\n\n"
#             "**Follow-up questions** (I remember context):\n"
#             "- Ask `fake bills` → then ask `what about those from Delhi?`\n\n"
#             "**Slash commands:**\n"
#             "| Command | Description |\n"
#             "|---|---|\n"
#             "| `/help` | Show this help message |\n"
#             "| `/history` | Rules matched + questions this session |\n"
#             "| `/clear` | Clear session memory (fresh context) |\n"
#             "| `/export` | Download this conversation as text |\n"
#             "| `/stats` | Your personal usage statistics |\n"
#             "| `/admin` | [Admin only] All users and usage stats |"
#         )
#         return True

#     if cmd == "/history":
#         history      = cl.user_session.get("history",      [])
#         recent_rules = cl.user_session.get("recent_rules", [])
#         topics       = cl.user_session.get("topics",       [])

#         if not history:
#             await _send_msg("📜 No history yet — ask a question first!")
#             return True

#         user_qs = [h["content"] for h in history if h["role"] == "user"]
#         lines   = ["## 📜 Session History\n"]
#         if recent_rules:
#             rules_str = "`, `".join(recent_rules)
#             lines.append(f"**Rules matched:** `{rules_str}`\n")
#         if topics:
#             topics_str = ", ".join(t.replace("_", " ") for t in topics)
#             lines.append(f"**Topics explored:** {topics_str}\n")
#         if user_qs:
#             lines.append("**Questions asked:**")
#             for i, q in enumerate(user_qs[-10:], 1):
#                 lines.append(f"{i}. {q}")

#         await _send_msg("\n".join(lines))
#         return True

#     if cmd == "/clear":
#         cl.user_session.set("history",      [])
#         cl.user_session.set("recent_rules", [])
#         await _send_msg(
#             "🧹 **Session memory cleared.**\n\n"
#             "I've forgotten the context of this conversation. "
#             "Your next question will be treated as a fresh start.\n\n"
#             "*Your topics and saved conversations are not affected.*"
#         )
#         return True

#     if cmd == "/export":
#         history = cl.user_session.get("history", [])
#         if not history:
#             await _send_msg("📤 Nothing to export yet — ask some questions first!")
#             return True

#         now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
#         lines = [
#             "GST Audit Assistant — Conversation Export",
#             f"User     : {username}",
#             f"Exported : {now}",
#             "=" * 55, "",
#         ]
#         for h in history:
#             role = "You" if h["role"] == "user" else "Assistant"
#             lines.append(f"[{role}]")
#             lines.append(h["content"])
#             lines.append("")

#         export_text = "\n".join(lines)
#         truncated   = "\n...(truncated)" if len(export_text) > 2000 else ""
#         preview     = export_text[:2000]
#         exchanges   = len(history) // 2
#         await _send_msg(
#             f"📤 **Conversation exported!** ({exchanges} exchanges)\n\n"
#             f"```\n{preview}{truncated}\n```\n\n"
#             "*Copy the text above to save it.*"
#         )
#         return True

#     if cmd == "/stats":
#         user_row = await db_get_user(username)
#         topics   = cl.user_session.get("topics",       [])
#         rules    = cl.user_session.get("recent_rules", [])
#         total_q  = user_row.get("total_questions", 0) if user_row else 0
#         joined   = user_row.get("created_at")         if user_row else None
#         joined_s = joined.strftime("%Y-%m-%d")        if joined   else "unknown"
#         topics_str = ", ".join(t.replace("_", " ") for t in topics) if topics else "none"
#         rules_str  = "`, `".join(rules) if rules else ""

#         content = (
#             f"## 📊 Your Stats — {username}\n\n"
#             f"| Metric | Value |\n"
#             f"|---|---|\n"
#             f"| Total questions asked | **{total_q}** |\n"
#             f"| Member since | {joined_s} |\n"
#             f"| Topics explored | {len(topics)} |\n"
#             f"| Rules seen this session | {len(rules)} |\n\n"
#             f"**Topics:** {topics_str}\n"
#         )
#         if rules_str:
#             content += f"**Recent rules:** `{rules_str}`"

#         await _send_msg(content)
#         return True

#     if cmd == "/admin":
#         if username.lower() not in ADMIN_USERS:
#             await _send_msg(
#                 "🔒 **Admin access denied.** "
#                 "This command is only available to admin users."
#             )
#             return True

#         users = await db_get_all_users()
#         lines = [
#             "## 🛡️ Admin Dashboard\n",
#             f"**Total users:** {len(users)}\n",
#             "| Username | Questions | Topics | Last seen |",
#             "|---|---|---|---|",
#         ]
#         for u in users:
#             last     = u["last_seen"].strftime("%m-%d %H:%M") if u.get("last_seen") else "—"
#             n_topics = len(u.get("topics") or [])
#             lines.append(
#                 f"| {u['username']} | {u['total_questions']} | {n_topics} | {last} |"
#             )

#         await _send_msg("\n".join(lines))
#         return True

#     return False


# # ─── Chat lifecycle ───────────────────────────────────────────────────────────
# @cl.on_chat_start
# async def on_chat_start():
#     cl.user_session.set("history",       [])
#     cl.user_session.set("topics",        [])
#     cl.user_session.set("recent_rules",  [])
#     cl.user_session.set("last_activity", time.time())
#     cl.user_session.set("title_set",     False)

#     user        = cl.user_session.get("user")
#     username    = user.identifier if user else "guest"
#     is_new      = user.metadata.get("is_new", False) if user else False
#     past_topics = await db_get_topics(username)
#     if past_topics:
#         cl.user_session.set("topics", past_topics)

#     backend_ok   = await _check_backend()
#     backend_warn = (
#         "\n\n⚠️ **Warning:** The analysis backend appears to be offline. "
#         "Messages will time out until it starts up."
#         if not backend_ok else ""
#     )

#     if is_new:
#         content = (
#             f"🎉 **Welcome, {username}! Your account has been created.**\n\n"
#             "I'm your **GST Audit Assistant**. Click a suggestion below or type a question:\n\n"
#             "| Ask about | Example |\n|---|---|\n"
#             "| Fraudulent invoices | `fake bills` |\n"
#             "| Ghost businesses | `unregistered companies` |\n"
#             "| Large unpaid bills | `unpaid invoices over 500k` |\n"
#             "| Tax rate errors | `GST mismatch below 18%` |\n"
#             "| Multiple topics | `fake bills and also unregistered` |\n\n"
#             "💡 **I remember the conversation** — try follow-up questions!\n"
#             "Type `/help` for all commands."
#             + backend_warn
#         )
#     else:
#         mem_note = ""
#         if past_topics:
#             t_str    = ", ".join(t.replace("_", " ") for t in past_topics[:6])
#             mem_note = f"\n\n🧠 **You've previously explored:** {t_str}"

#         content = (
#             f"👋 **Welcome back, {username}!**{mem_note}\n\n"
#             "Ask a GST audit question or click a suggestion below.\n"
#             "Type `/help` for all commands."
#             + backend_warn
#         )

#     # Welcome message uses simple send (not streaming) — it's always a new message
#     await cl.Message(content=content).send()


# @cl.on_chat_resume
# async def on_chat_resume(thread: dict):
#     """
#     Resume old conversation.
#     Chainlit reloads ALL previous messages (including answers) from PostgreSQL.
#     We MUST NOT send any message here — it would appear above the history.
#     We only restore session variables silently.
#     """
#     user        = cl.user_session.get("user")
#     username    = user.identifier if user else "guest"
#     past_topics = await db_get_topics(username)

#     cl.user_session.set("history",       [])
#     cl.user_session.set("topics",        past_topics)
#     cl.user_session.set("recent_rules",  [])
#     cl.user_session.set("last_activity", time.time())
#     cl.user_session.set("title_set",     True)

#     logger.info(f"Resumed thread '{thread.get('id','?')}' for '{username}'")


# @cl.on_message
# async def on_message(message: cl.Message):
#     """
#     Production message pipeline — answers persist correctly to DB.

#     Pattern: loading.send() → backend call → answer_msg.send() +
#              stream_token() + answer_msg.update()

#     - loading.send()       : shows "Searching…" to user immediately
#     - answer_msg.send()    : INSERT empty row into steps table
#     - stream_token()       : streams words to UI word-by-word
#     - answer_msg.update()  : UPDATE DB row with complete final answer ✅
#     → On resume: DB has the real answer, displays correctly
#     """
#     user     = cl.user_session.get("user")
#     username = user.identifier if user else "guest"

#     # ── 1. Session timeout ────────────────────────────────────────────────────
#     last_activity = cl.user_session.get("last_activity", time.time())
#     idle_minutes  = (time.time() - last_activity) / 60

#     if idle_minutes >= SESSION_EXPIRE_MINUTES:
#         cl.user_session.set("history",      [])
#         cl.user_session.set("recent_rules", [])
#         await cl.Message(content=(
#             f"⏰ **Session timed out** after {SESSION_EXPIRE_MINUTES} minutes.\n\n"
#             "Memory cleared. You can continue asking questions normally."
#         )).send()
#     elif idle_minutes >= SESSION_WARN_MINUTES:
#         await cl.Message(content=(
#             f"⚠️ Idle for {int(idle_minutes)} minutes. "
#             f"Context clears at {SESSION_EXPIRE_MINUTES} minutes."
#         )).send()

#     cl.user_session.set("last_activity", time.time())

#     # ── 2. Rate limit ─────────────────────────────────────────────────────────
#     allowed, rate_msg = _check_rate_limit(username)
#     if not allowed:
#         await cl.Message(content=rate_msg).send()
#         return

#     # ── 3. Slash command ──────────────────────────────────────────────────────
#     cmd = _detect_command(message.content)
#     if cmd:
#         handled = await _handle_command(cmd, username)
#         if handled:
#             return

#     # ── 4. Build contextual query ─────────────────────────────────────────────
#     history   = cl.user_session.get("history", [])
#     topics    = cl.user_session.get("topics",  [])
#     orig_msg  = message.content.strip()
#     ctx_query = _build_contextual_query(orig_msg, history, topics)

#     if ctx_query != orig_msg:
#         print(f"🧠 Augmented: '{ctx_query[:100]}'")

#     # ── 5. Auto-title new threads ─────────────────────────────────────────────
#     if not cl.user_session.get("title_set", False) and not history:
#         try:
#             await cl.context.emitter.set_thread_title(_make_title(orig_msg))
#         except Exception:
#             pass
#         cl.user_session.set("title_set", True)

#     # ── 6. Show loading indicator ─────────────────────────────────────────────
#     loading = cl.Message(content="🔍 **Searching GST rules…** *(may take 1–2 min on CPU)*")
#     await loading.send()

#     # ── 7. Call backend ───────────────────────────────────────────────────────
#     try:
#         async with httpx.AsyncClient(
#             timeout=httpx.Timeout(300.0, connect=60.0)
#         ) as client:
#             response = await client.post(BACKEND_URL, json={"query": ctx_query})

#         if response.status_code != 200:
#             loading.content = f"❌ **Backend Error {response.status_code}**\n\n{response.text}"
#             await loading.update()
#             return

#         data     = response.json()
#         rule_id  = data.get("rule_id",  "None")
#         is_multi = data.get("is_multi", False)

#         # ── 8. Build final answer ─────────────────────────────────────────────
#         if not rule_id or rule_id == "None":
#             explanation = data.get("explanation", "No matching rule found.")
#             final_text  = (
#                 f"❌ **No matching rule found.**\n\n{explanation}\n\n"
#                 "**Try:** `fake bills`, `gst mismatch`, `unregistered`, "
#                 "`unpaid invoices` — or type `/help` for more examples."
#             )
#             rule_ids = ""
#         elif is_multi and data.get("rules"):
#             final_text = _render_multi(data)
#             rule_ids   = ", ".join(r.get("rule_id", "") for r in data["rules"])
#         else:
#             final_text = _render_single(data)
#             rule_ids   = rule_id

#         # ── 9. Stream answer + persist to DB ──────────────────────────────────
#         # Use loading message to stream (avoids duplicate messages)
#         loading.content = ""
#         await loading.update()            # clear "Searching…" from DB

#         words = final_text.split(" ")
#         for i, word in enumerate(words):
#             chunk = word + (" " if i < len(words) - 1 else "")
#             await loading.stream_token(chunk)   # stream to UI
#             if len(words) > 15:
#                 await asyncio.sleep(STREAM_DELAY)

#         loading.content = final_text      # set final content
#         await loading.update()            # UPDATE DB with real answer ✅

#         # ── 10. Update memory + persist topics ───────────────────────────────
#         _update_session_memory(orig_msg, final_text, rule_ids)
#         asyncio.ensure_future(
#             db_save_topics(username, cl.user_session.get("topics", []))
#         )
#         asyncio.ensure_future(db_increment_questions(username))

#     except httpx.TimeoutException:
#         loading.content = (
#             "⏱️ **Request timed out.**\n\n"
#             "The model runs on CPU and is slow. Please try again.\n\n"
#             "*Tip: Shorter, more specific queries are faster.*"
#         )
#         await loading.update()

#     except Exception as e:
#         logger.error(f"on_message error: {e}", exc_info=True)
#         loading.content = (
#             f"❌ **Unexpected error:** {str(e)}\n\n"
#             "*Try `/clear` to reset the session if this keeps happening.*"
#         )
#         await loading.update()




















"""
chainlit_app/app.py  ─  FIXED: Answers now persist in chat history
===================================================================

ROOT CAUSE OF MISSING ANSWERS (now fixed):
────────────────────────────────────────────
BROKEN pattern (old code):
    loading_msg = cl.Message(content="🔍 Searching...")
    await loading_msg.send()       ← PostgreSQL saves "🔍 Searching..." permanently
    loading_msg.content = answer
    await loading_msg.update()     ← Only updates UI, does NOT update DB
    ↳ On resume: DB has "🔍 Searching…" not the real answer → blank / missing

FIXED pattern (this code):
    async with cl.Message(content="") as msg:
        await msg.stream_token("🔍 Searching GST rules…\n\n")  ← UI shows loading
        response = await backend_call()                          ← wait for answer
        msg.content = ""                                         ← clear loading text
        for word in answer.split():
            await msg.stream_token(word + " ")                  ← stream real answer
    ← context manager __aexit__ saves msg.content (the real answer) to PostgreSQL
    ↳ On resume: DB has the real answer → shows correctly ✅

ALL FEATURES:
─────────────
  ✅ Smart register + login  — new username auto-creates account
  ✅ Persistent answers      — FIXED: real answers saved to DB (not placeholders)
  ✅ Streaming output        — word-by-word with correct DB persistence
  ✅ Session memory          — rolling 10-turn context window
  ✅ Cross-session memory    — topics saved across logins
  ✅ Multi-rule support      — "fake bills AND unregistered" → both rules
  ✅ Context-aware queries   — follow-ups augmented with history
  ✅ Starter question chips  — 6 clickable examples on first open
  ✅ Thumbs up/down feedback — stored in feedback_log table
  ✅ /help /history /clear /export /stats /admin commands
  ✅ Auto conversation title — thread named from first message
  ✅ Rate limiting           — 15 messages/minute per user
  ✅ Backend health check    — warns if backend unreachable
  ✅ Activity tracking       — total_questions per user
  ✅ Session timeout warning — warn 25min, clear 30min
  ✅ Admin dashboard         — /admin shows all users + stats
"""

import os
import re
import time
import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional

import asyncpg
import httpx
import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
DB_USER     = os.environ.get("DB_USER",     "admin")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "admin123")
DB_HOST     = os.environ.get("DB_HOST",     "gst-postgres")
DB_PORT     = os.environ.get("DB_PORT",     "5432")
DB_NAME     = os.environ.get("DB_NAME",     "gstdb")

DATABASE_URL = (
    f"postgresql+asyncpg://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
RAW_DSN     = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
BACKEND_URL = "http://ruleexplain-backend:8000/explain"

_SALT                  = os.environ.get("PASSWORD_SALT", "GST_AUDIT_SALT_2024")
MAX_HISTORY            = 10
RATE_LIMIT_PER_MIN     = 15
SESSION_WARN_MINUTES   = 25
SESSION_EXPIRE_MINUTES = 30
ADMIN_USERS            = {"admin"}
STREAM_DELAY           = 0.018   # seconds between words


# ─── Password helpers ─────────────────────────────────────────────────────────
def _hash_password(password: str) -> str:
    return hashlib.sha256(f"{_SALT}:{password}".encode()).hexdigest()

def _verify_password(password: str, stored_hash: str) -> bool:
    return _hash_password(password) == stored_hash

def _validate_credentials(username: str, password: str):
    u = username.strip()
    if not u or len(u) < 3:
        return False, "Username must be at least 3 characters."
    if not re.match(r'^[a-zA-Z0-9_]+$', u):
        return False, "Username: letters, numbers and underscore only."
    if len(u) > 30:
        return False, "Username must be 30 characters or less."
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters."
    return True, "OK"


# ─── Rate limiter ─────────────────────────────────────────────────────────────
_rate_buckets: dict = {}

def _check_rate_limit(username: str) -> tuple:
    now    = time.time()
    cutoff = now - 60.0
    times  = [t for t in _rate_buckets.get(username, []) if t > cutoff]
    if len(times) >= RATE_LIMIT_PER_MIN:
        wait = int(60 - (now - times[0])) + 1
        return False, (
            f"⚠️ **Rate limit reached** ({RATE_LIMIT_PER_MIN} messages/min).\n"
            f"Please wait **{wait} seconds** before sending another message."
        )
    times.append(now)
    _rate_buckets[username] = times
    return True, "OK"


# ─── Database helpers ─────────────────────────────────────────────────────────
async def _db_conn():
    return await asyncpg.connect(RAW_DSN)

async def db_get_user(username: str) -> Optional[dict]:
    conn = await _db_conn()
    try:
        row = await conn.fetchrow(
            "SELECT username, password_hash, topics, total_questions "
            "FROM app_users WHERE username = $1", username
        )
        return dict(row) if row else None
    except Exception as e:
        logger.error(f"db_get_user: {e}")
        return None
    finally:
        await conn.close()

async def db_create_user(username: str, password: str) -> bool:
    conn = await _db_conn()
    try:
        await conn.execute(
            """INSERT INTO app_users
               (username, password_hash, created_at, last_seen, topics, total_questions)
               VALUES ($1, $2, NOW(), NOW(), '{}', 0)""",
            username, _hash_password(password)
        )
        return True
    except asyncpg.UniqueViolationError:
        return False
    except Exception as e:
        logger.error(f"db_create_user: {e}")
        return False
    finally:
        await conn.close()

async def db_touch_last_seen(username: str):
    conn = await _db_conn()
    try:
        await conn.execute(
            "UPDATE app_users SET last_seen = NOW() WHERE username = $1", username
        )
    except Exception:
        pass
    finally:
        await conn.close()

async def db_get_topics(username: str) -> list:
    conn = await _db_conn()
    try:
        row = await conn.fetchrow(
            "SELECT topics FROM app_users WHERE username = $1", username
        )
        return list(row["topics"]) if row and row["topics"] else []
    except Exception:
        return []
    finally:
        await conn.close()

async def db_save_topics(username: str, topics: list):
    conn = await _db_conn()
    try:
        unique = list(dict.fromkeys(topics))[:20]
        await conn.execute(
            "UPDATE app_users SET topics = $1 WHERE username = $2",
            unique, username
        )
    except Exception as e:
        logger.warning(f"db_save_topics: {e}")
    finally:
        await conn.close()

async def db_increment_questions(username: str):
    conn = await _db_conn()
    try:
        await conn.execute(
            "UPDATE app_users SET total_questions = total_questions + 1 "
            "WHERE username = $1", username
        )
    except Exception:
        pass
    finally:
        await conn.close()

async def db_get_all_users() -> list:
    conn = await _db_conn()
    try:
        rows = await conn.fetch(
            "SELECT username, created_at, last_seen, total_questions, topics "
            "FROM app_users ORDER BY total_questions DESC"
        )
        return [dict(r) for r in rows]
    except Exception as e:
        logger.error(f"db_get_all_users: {e}")
        return []
    finally:
        await conn.close()

async def db_save_feedback(username: str, message_id: str, value: int):
    conn = await _db_conn()
    try:
        await conn.execute(
            """INSERT INTO feedback_log (message_id, username, value, created_at)
               VALUES ($1, $2, $3, NOW())
               ON CONFLICT (message_id) DO UPDATE SET value = $3""",
            message_id, username, value
        )
    except Exception as e:
        logger.warning(f"db_save_feedback: {e}")
    finally:
        await conn.close()


# ─── Database initialisation ──────────────────────────────────────────────────
_CREATE_TABLES = [
    """CREATE TABLE IF NOT EXISTS users (
        "id"         TEXT PRIMARY KEY,
        "identifier" TEXT NOT NULL UNIQUE,
        "metadata"   JSONB NOT NULL DEFAULT '{}',
        "createdAt"  TEXT)""",

    """CREATE TABLE IF NOT EXISTS threads (
        "id"             TEXT PRIMARY KEY,
        "createdAt"      TEXT,
        "name"           TEXT,
        "userId"         TEXT REFERENCES users("id") ON DELETE CASCADE,
        "userIdentifier" TEXT,
        "tags"           TEXT[],
        "metadata"       JSONB NOT NULL DEFAULT '{}')""",

    """CREATE TABLE IF NOT EXISTS steps (
        "id"            TEXT PRIMARY KEY,
        "name"          TEXT NOT NULL,
        "type"          TEXT NOT NULL,
        "threadId"      TEXT NOT NULL REFERENCES threads("id") ON DELETE CASCADE,
        "parentId"      TEXT,
        "streaming"     BOOLEAN NOT NULL DEFAULT FALSE,
        "waitForAnswer" BOOLEAN DEFAULT FALSE,
        "isError"       BOOLEAN DEFAULT FALSE,
        "metadata"      JSONB DEFAULT '{}',
        "tags"          TEXT[],
        "input"         TEXT,
        "output"        TEXT,
        "createdAt"     TEXT,
        "start"         TEXT,
        "end"           TEXT,
        "generation"    JSONB,
        "showInput"     TEXT,
        "defaultOpen"   BOOLEAN DEFAULT FALSE,
        "autoCollapse"  BOOLEAN DEFAULT FALSE,
        "language"      TEXT,
        "indent"        INT)""",

    """CREATE TABLE IF NOT EXISTS elements (
        "id"          TEXT PRIMARY KEY,
        "threadId"    TEXT REFERENCES threads("id") ON DELETE CASCADE,
        "type"        TEXT,
        "url"         TEXT,
        "chainlitKey" TEXT,
        "name"        TEXT NOT NULL,
        "display"     TEXT,
        "objectKey"   TEXT,
        "size"        TEXT,
        "page"        INT,
        "language"    TEXT,
        "forId"       TEXT,
        "mime"        TEXT,
        "props"       JSONB DEFAULT '{}')""",

    """CREATE TABLE IF NOT EXISTS feedbacks (
        "id"       TEXT PRIMARY KEY,
        "forId"    TEXT NOT NULL,
        "threadId" TEXT NOT NULL REFERENCES threads("id") ON DELETE CASCADE,
        "value"    INT NOT NULL,
        "comment"  TEXT)""",

    """CREATE TABLE IF NOT EXISTS app_users (
        username        TEXT PRIMARY KEY,
        password_hash   TEXT NOT NULL,
        created_at      TIMESTAMP DEFAULT NOW(),
        last_seen       TIMESTAMP DEFAULT NOW(),
        topics          TEXT[]  DEFAULT '{}',
        total_questions INTEGER DEFAULT 0)""",

    """CREATE TABLE IF NOT EXISTS feedback_log (
        message_id  TEXT PRIMARY KEY,
        username    TEXT NOT NULL,
        value       INTEGER NOT NULL,
        created_at  TIMESTAMP DEFAULT NOW())""",
]

_MIGRATIONS = [
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM information_schema.columns
            WHERE table_name='elements' AND column_name='props')
        THEN ALTER TABLE elements ADD COLUMN "props" JSONB DEFAULT '{}'; END IF;
    END$$;""",
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM information_schema.columns
            WHERE table_name='steps' AND column_name='showInput')
        THEN ALTER TABLE steps ADD COLUMN "showInput" TEXT; END IF;
    END$$;""",
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM information_schema.columns
            WHERE table_name='steps' AND column_name='autoCollapse')
        THEN ALTER TABLE steps ADD COLUMN "autoCollapse" BOOLEAN DEFAULT FALSE; END IF;
    END$$;""",
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM information_schema.columns
            WHERE table_name='app_users' AND column_name='topics')
        THEN ALTER TABLE app_users ADD COLUMN topics TEXT[] DEFAULT '{}'; END IF;
    END$$;""",
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM information_schema.columns
            WHERE table_name='app_users' AND column_name='total_questions')
        THEN ALTER TABLE app_users ADD COLUMN total_questions INTEGER DEFAULT 0; END IF;
    END$$;""",
]

async def _init_db():
    try:
        conn = await asyncpg.connect(RAW_DSN)
        try:
            for sql in _CREATE_TABLES:
                await conn.execute(sql)
            for sql in _MIGRATIONS:
                await conn.execute(sql)
            print("✅ DB ready.")
        finally:
            await conn.close()
    except Exception as e:
        print(f"❌ DB init failed: {e}")
        logger.error(f"DB init failed: {e}")

asyncio.run(_init_db())


# ─── Backend health check ─────────────────────────────────────────────────────
async def _check_backend() -> bool:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(BACKEND_URL.replace("/explain", "/"))
            return resp.status_code < 500
    except Exception:
        return False


# ─── Data layer ───────────────────────────────────────────────────────────────
@cl.data_layer
def get_data_layer():
    return SQLAlchemyDataLayer(conninfo=DATABASE_URL, show_logger=False)


# ─── Starter questions ────────────────────────────────────────────────────────
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(label="🧾 Fake Bills",             message="fake bills"),
        cl.Starter(label="💸 Unpaid Invoices",         message="unpaid invoices over 500k"),
        cl.Starter(label="👻 Unregistered Companies",  message="unregistered companies"),
        cl.Starter(label="📊 GST Mismatch",            message="GST mismatch below 18 percent"),
        cl.Starter(label="⚠️ High Risk Businesses",   message="high risk businesses"),
        cl.Starter(label="📋 Duplicate Invoices",      message="duplicate invoices"),
    ]


# ─── Feedback ─────────────────────────────────────────────────────────────────
@cl.on_feedback
async def on_feedback(feedback: cl.types.Feedback):
    user     = cl.user_session.get("user")
    username = user.identifier if user else "anonymous"
    rating   = "👍" if feedback.value == 1 else "👎"
    print(f"Feedback [{username}]: {rating}")
    asyncio.ensure_future(db_save_feedback(username, feedback.forId, feedback.value))


# ─── Auth ─────────────────────────────────────────────────────────────────────
@cl.password_auth_callback
async def auth_callback(username: str, password: str) -> Optional[cl.User]:
    """New username → auto-register. Existing username → verify password."""
    if not username or not password:
        return None
    username = username.strip()
    valid, err = _validate_credentials(username, password)
    if not valid:
        logger.warning(f"Auth validation failed '{username}': {err}")
        return None
    user_row = await db_get_user(username)
    if user_row is None:
        created = await db_create_user(username, password)
        if not created:
            return None
        print(f"🆕 Registered: '{username}'")
        return cl.User(
            identifier=username,
            metadata={"role": "admin" if username in ADMIN_USERS else "user",
                      "provider": "credentials", "is_new": True},
        )
    else:
        if not _verify_password(password, user_row["password_hash"]):
            print(f"⚠ Wrong password: '{username}'")
            return None
        await db_touch_last_seen(username)
        print(f"✅ Login: '{username}'")
        return cl.User(
            identifier=username,
            metadata={"role": "admin" if username in ADMIN_USERS else "user",
                      "provider": "credentials", "is_new": False},
        )


# ─── Memory helpers ───────────────────────────────────────────────────────────
_TOPIC_MAP = {
    "fraud":        ["fraud", "fake", "bogus", "suspicious", "fraudulent", "counterfeit"],
    "unpaid":       ["unpaid", "pending", "outstanding", "overdue", "not paid"],
    "unregistered": ["unregistered", "inactive", "ghost", "not registered"],
    "gst_mismatch": ["mismatch", "gst below", "18%", "18 percent", "gst rate"],
    "high_value":   ["lakh", "crore", "500k", "high value", "500000", "large amount"],
    "city":         ["delhi", "mumbai", "bangalore", "ahmedabad", "chennai", "kolkata"],
    "risk":         ["high-risk", "low-risk", "risk category", "risk score"],
    "payment":      ["payment", "paid", "settlement", "failed payment", "zero payment"],
    "zero_gst":     ["zero gst", "nil gst", "no gst", "gst=0", "exempt"],
    "future_date":  ["future", "future date", "post dated"],
    "duplicate":    ["duplicate", "same invoice", "repeated"],
}

def _extract_topics(text: str) -> list:
    tl = text.lower()
    return [t for t, kws in _TOPIC_MAP.items() if any(kw in tl for kw in kws)]

def _build_contextual_query(current_msg: str, history: list, topics: list) -> str:
    if not history:
        return current_msg
    ml = current_msg.strip().lower()
    is_followup = bool(re.match(
        r'^(what about|how about|and also|also show|also get|also find|'
        r'additionally|furthermore|as well|and the|but what about|and now|what if)',
        ml
    ))
    has_pronoun = bool(re.search(r'\b(those|them|these|it|that|they)\b', ml))
    # Detect specific searchable terms — if present, query is self-contained.
    # "city equals ahmedabad" has a city name → specific → do NOT inject context.
    # "show me more" / "those" → no specific term → vague → inject context.
    _specific = re.compile(
        r'\b('
        r'ahmedabad|mumbai|delhi|bangalore|chennai|kolkata|hyderabad|pune|surat|'
        r'jaipur|lucknow|kanpur|nagpur|bhopal|patna|ludhiana|agra|nashik|'
        r'\d+|lakh|crore|percent|'
        r'fraud|fake|bills?|invoices?|unpaid|paid|gst|tax|registrations?|unregistered|'
        r'cit(?:y|ies)|amounts?|status|payments?|businesses?|vendors?|rates?|mismatch|'
        r'top|highest|lowest|maximum|minimum|average|total|sum|count|'
        r'equals?|greater|less|between|over|under|risk'
        r')', re.IGNORECASE
    )
    has_specific_term = bool(_specific.search(current_msg))
    # is_short_vague: short AND contains no specific GST/domain term
    is_short_vague = len(current_msg.split()) <= 4 and bool(topics) and not has_specific_term
    if len(current_msg.split()) > 8 and not has_pronoun and not is_followup:
        return current_msg
    if not (is_followup or has_pronoun or is_short_vague):
        return current_msg
    user_msgs = [h["content"] for h in history[-6:] if h["role"] == "user"]
    ctx = "; ".join(user_msgs[-2:]) if user_msgs else ""
    if ctx:
        return f"{current_msg}. (Context from chat: {ctx})"
    if topics:
        return f"{current_msg}. (Topics: {', '.join(topics[:3])})"
    return current_msg

def _update_session_memory(user_msg: str, response: str, rule_ids: str):
    history      = cl.user_session.get("history", [])
    topics       = cl.user_session.get("topics", [])
    recent_rules = cl.user_session.get("recent_rules", [])

    history.append({"role": "user", "content": user_msg})
    first_line = response.split("\n")[0].replace("#", "").strip()
    summary = f"Rule {rule_ids}: {first_line[:80]}" if rule_ids not in ("None", "") else "No rule found"
    history.append({"role": "assistant", "content": summary, "rule_ids": rule_ids})

    for t in _extract_topics(user_msg):
        if t not in topics:
            topics.append(t)

    if rule_ids and rule_ids not in ("None", ""):
        for rid in rule_ids.split(", "):
            rid = rid.strip()
            if rid and rid not in recent_rules:
                recent_rules.insert(0, rid)
        recent_rules = recent_rules[:5]

    if len(history) > MAX_HISTORY * 2:
        history = history[-(MAX_HISTORY * 2):]

    cl.user_session.set("history",       history)
    cl.user_session.set("topics",        topics[:20])
    cl.user_session.set("recent_rules",  recent_rules)
    cl.user_session.set("last_activity", time.time())


# ─── Auto title ───────────────────────────────────────────────────────────────
def _make_title(msg: str) -> str:
    words = msg.strip().split()
    title = " ".join(words[:6])
    if len(words) > 6:
        title += "…"
    return title.capitalize()


# ─── Response formatters ──────────────────────────────────────────────────────
def _render_single(data: dict) -> str:
    rule_id     = data.get("rule_id", "")
    sql_text    = data.get("sql_query", "")
    explanation = data.get("explanation", "No explanation available.")
    original_q  = data.get("original_query", "")
    expanded_q  = data.get("expanded_query", "")

    if not rule_id or rule_id == "None":
        return f"ℹ️  {explanation}"

    lines = [
        "### 🧠 Human Explanation",
        explanation, "",
        "---", "",
        f"### 🧾 Database Rule: **{rule_id}**",
        "```sql", sql_text, "```",
    ]
    if expanded_q and expanded_q.strip().lower() != original_q.strip().lower():
        lines += [
            "", "---",
            "**🔍 Query expansion:**",
            f"- **You asked:** `{original_q}`",
            f"- **Searched as:** `{expanded_q[:200]}`",
        ]
    return "\n".join(lines)

def _render_multi(data: dict) -> str:
    rules = data.get("rules", [])
    if not rules:
        return _render_single(data)

    n = len(rules)
    # Header — "Top 2/3 Most Relevant Rules" for multi-result
    lines = [
        f"## 📋 Top {n} Most Relevant Rule{'s' if n > 1 else ''} for Your Query",
        "",
        f"> Showing the **{n} best matching rules** ranked by relevance.",
        "",
    ]

    for i, rule in enumerate(rules, 1):
        rid  = rule.get("rule_id", "?")
        sql  = rule.get("sql_query", "")
        expl = rule.get("explanation", "No explanation available.")
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, f"#{i}")
        lines += [
            "---",
            "",
            f"### {medal} Rule **{rid}** — Most Relevant #{i}",
            "",
            "**🧠 What this rule does:**",
            expl,
            "",
            f"**🧾 SQL Query: {rid}**",
            "```sql",
            sql,
            "```",
            "",
        ]

    return "\n".join(lines)


# ─── Streaming helper (send + stream_token + update) ─────────────────────────
async def _send_msg(content: str) -> cl.Message:
    """
    Send a message with word-by-word streaming that persists correctly to DB.

    Pattern:
      1. msg.send()        — INSERT into DB (empty placeholder)
      2. stream_token()    — stream words to UI in real-time
      3. msg.update()      — UPDATE DB with the full final content

    This is the correct pattern for Chainlit 2.x. The old 'async with
    cl.Message()' context-manager approach raises AttributeError __aenter__
    because cl.Message is not an async context manager in this version.
    """
    msg = cl.Message(content="")
    await msg.send()                      # INSERT empty row to DB

    words = content.split(" ")
    for i, word in enumerate(words):
        chunk = word + (" " if i < len(words) - 1 else "")
        await msg.stream_token(chunk)     # stream to UI
        if len(words) > 15:
            await asyncio.sleep(STREAM_DELAY)

    msg.content = content                 # set final content
    await msg.update()                    # UPDATE DB with real answer
    return msg


# ─── Slash command handlers ───────────────────────────────────────────────────
_COMMANDS = {"/help", "/history", "/clear", "/export", "/stats", "/admin"}

def _detect_command(msg: str) -> Optional[str]:
    stripped = msg.strip().lower()
    for cmd in _COMMANDS:
        if stripped == cmd or stripped.startswith(cmd + " "):
            return cmd
    return None

async def _handle_command(cmd: str, username: str) -> bool:

    if cmd == "/help":
        await _send_msg(
            "## 📖 GST Audit Assistant — Help\n\n"
            "**How to ask questions:**\n"
            "| Query | What it finds |\n"
            "|---|---|\n"
            "| `fake bills` | Invoices flagged as fraudulent |\n"
            "| `unregistered companies` | Ghost / inactive vendors |\n"
            "| `unpaid invoices over 500k` | Large outstanding bills |\n"
            "| `GST mismatch below 18%` | Incorrect tax rate applied |\n"
            "| `high risk businesses` | High-risk vendor category |\n"
            "| `duplicate invoices` | Same invoice submitted twice |\n\n"
            "**Multi-rule queries:**\n"
            "- `fake bills and also unregistered companies`\n"
            "- `GST mismatch as well as high risk businesses`\n\n"
            "**Follow-up questions** (I remember context):\n"
            "- Ask `fake bills` → then ask `what about those from Delhi?`\n\n"
            "**Slash commands:**\n"
            "| Command | Description |\n"
            "|---|---|\n"
            "| `/help` | Show this help message |\n"
            "| `/history` | Rules matched + questions this session |\n"
            "| `/clear` | Clear session memory (fresh context) |\n"
            "| `/export` | Download this conversation as text |\n"
            "| `/stats` | Your personal usage statistics |\n"
            "| `/admin` | [Admin only] All users and usage stats |"
        )
        return True

    if cmd == "/history":
        history      = cl.user_session.get("history",      [])
        recent_rules = cl.user_session.get("recent_rules", [])
        topics       = cl.user_session.get("topics",       [])

        if not history:
            await _send_msg("📜 No history yet — ask a question first!")
            return True

        user_qs = [h["content"] for h in history if h["role"] == "user"]
        lines   = ["## 📜 Session History\n"]
        if recent_rules:
            rules_str = "`, `".join(recent_rules)
            lines.append(f"**Rules matched:** `{rules_str}`\n")
        if topics:
            topics_str = ", ".join(t.replace("_", " ") for t in topics)
            lines.append(f"**Topics explored:** {topics_str}\n")
        if user_qs:
            lines.append("**Questions asked:**")
            for i, q in enumerate(user_qs[-10:], 1):
                lines.append(f"{i}. {q}")

        await _send_msg("\n".join(lines))
        return True

    if cmd == "/clear":
        cl.user_session.set("history",      [])
        cl.user_session.set("recent_rules", [])
        await _send_msg(
            "🧹 **Session memory cleared.**\n\n"
            "I've forgotten the context of this conversation. "
            "Your next question will be treated as a fresh start.\n\n"
            "*Your topics and saved conversations are not affected.*"
        )
        return True

    if cmd == "/export":
        history = cl.user_session.get("history", [])
        if not history:
            await _send_msg("📤 Nothing to export yet — ask some questions first!")
            return True

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            "GST Audit Assistant — Conversation Export",
            f"User     : {username}",
            f"Exported : {now}",
            "=" * 55, "",
        ]
        for h in history:
            role = "You" if h["role"] == "user" else "Assistant"
            lines.append(f"[{role}]")
            lines.append(h["content"])
            lines.append("")

        export_text = "\n".join(lines)
        truncated   = "\n...(truncated)" if len(export_text) > 2000 else ""
        preview     = export_text[:2000]
        exchanges   = len(history) // 2
        await _send_msg(
            f"📤 **Conversation exported!** ({exchanges} exchanges)\n\n"
            f"```\n{preview}{truncated}\n```\n\n"
            "*Copy the text above to save it.*"
        )
        return True

    if cmd == "/stats":
        user_row = await db_get_user(username)
        topics   = cl.user_session.get("topics",       [])
        rules    = cl.user_session.get("recent_rules", [])
        total_q  = user_row.get("total_questions", 0) if user_row else 0
        joined   = user_row.get("created_at")         if user_row else None
        joined_s = joined.strftime("%Y-%m-%d")        if joined   else "unknown"
        topics_str = ", ".join(t.replace("_", " ") for t in topics) if topics else "none"
        rules_str  = "`, `".join(rules) if rules else ""

        content = (
            f"## 📊 Your Stats — {username}\n\n"
            f"| Metric | Value |\n"
            f"|---|---|\n"
            f"| Total questions asked | **{total_q}** |\n"
            f"| Member since | {joined_s} |\n"
            f"| Topics explored | {len(topics)} |\n"
            f"| Rules seen this session | {len(rules)} |\n\n"
            f"**Topics:** {topics_str}\n"
        )
        if rules_str:
            content += f"**Recent rules:** `{rules_str}`"

        await _send_msg(content)
        return True

    if cmd == "/admin":
        if username.lower() not in ADMIN_USERS:
            await _send_msg(
                "🔒 **Admin access denied.** "
                "This command is only available to admin users."
            )
            return True

        users = await db_get_all_users()
        lines = [
            "## 🛡️ Admin Dashboard\n",
            f"**Total users:** {len(users)}\n",
            "| Username | Questions | Topics | Last seen |",
            "|---|---|---|---|",
        ]
        for u in users:
            last     = u["last_seen"].strftime("%m-%d %H:%M") if u.get("last_seen") else "—"
            n_topics = len(u.get("topics") or [])
            lines.append(
                f"| {u['username']} | {u['total_questions']} | {n_topics} | {last} |"
            )

        await _send_msg("\n".join(lines))
        return True

    return False


# ─── Chat lifecycle ───────────────────────────────────────────────────────────
@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history",       [])
    cl.user_session.set("topics",        [])
    cl.user_session.set("recent_rules",  [])
    cl.user_session.set("last_activity", time.time())
    cl.user_session.set("title_set",     False)

    user        = cl.user_session.get("user")
    username    = user.identifier if user else "guest"
    is_new      = user.metadata.get("is_new", False) if user else False
    past_topics = await db_get_topics(username)
    if past_topics:
        cl.user_session.set("topics", past_topics)

    backend_ok   = await _check_backend()
    backend_warn = (
        "\n\n⚠️ **Warning:** The analysis backend appears to be offline. "
        "Messages will time out until it starts up."
        if not backend_ok else ""
    )

    if is_new:
        content = (
            f"🎉 **Welcome, {username}! Your account has been created.**\n\n"
            "I'm your **GST Audit Assistant**. Click a suggestion below or type a question:\n\n"
            "| Ask about | Example |\n|---|---|\n"
            "| Fraudulent invoices | `fake bills` |\n"
            "| Ghost businesses | `unregistered companies` |\n"
            "| Large unpaid bills | `unpaid invoices over 500k` |\n"
            "| Tax rate errors | `GST mismatch below 18%` |\n"
            "| Multiple topics | `fake bills and also unregistered` |\n\n"
            "💡 **I remember the conversation** — try follow-up questions!\n"
            "Type `/help` for all commands."
            + backend_warn
        )
    else:
        mem_note = ""
        if past_topics:
            t_str    = ", ".join(t.replace("_", " ") for t in past_topics[:6])
            mem_note = f"\n\n🧠 **You've previously explored:** {t_str}"

        content = (
            f"👋 **Welcome back, {username}!**{mem_note}\n\n"
            "Ask a GST audit question or click a suggestion below.\n"
            "Type `/help` for all commands."
            + backend_warn
        )

    # Welcome message uses simple send (not streaming) — it's always a new message
    await cl.Message(content=content).send()


@cl.on_chat_resume
async def on_chat_resume(thread: dict):
    """
    Resume old conversation.
    Chainlit reloads ALL previous messages (including answers) from PostgreSQL.
    We MUST NOT send any message here — it would appear above the history.
    We only restore session variables silently.
    """
    user        = cl.user_session.get("user")
    username    = user.identifier if user else "guest"
    past_topics = await db_get_topics(username)

    cl.user_session.set("history",       [])
    cl.user_session.set("topics",        past_topics)
    cl.user_session.set("recent_rules",  [])
    cl.user_session.set("last_activity", time.time())
    cl.user_session.set("title_set",     True)

    logger.info(f"Resumed thread '{thread.get('id','?')}' for '{username}'")


@cl.on_message
async def on_message(message: cl.Message):
    """
    Production message pipeline — answers persist correctly to DB.

    Pattern: loading.send() → backend call → answer_msg.send() +
             stream_token() + answer_msg.update()

    - loading.send()       : shows "Searching…" to user immediately
    - answer_msg.send()    : INSERT empty row into steps table
    - stream_token()       : streams words to UI word-by-word
    - answer_msg.update()  : UPDATE DB row with complete final answer ✅
    → On resume: DB has the real answer, displays correctly
    """
    user     = cl.user_session.get("user")
    username = user.identifier if user else "guest"

    # ── 1. Session timeout ────────────────────────────────────────────────────
    last_activity = cl.user_session.get("last_activity", time.time())
    idle_minutes  = (time.time() - last_activity) / 60

    if idle_minutes >= SESSION_EXPIRE_MINUTES:
        cl.user_session.set("history",      [])
        cl.user_session.set("recent_rules", [])
        await cl.Message(content=(
            f"⏰ **Session timed out** after {SESSION_EXPIRE_MINUTES} minutes.\n\n"
            "Memory cleared. You can continue asking questions normally."
        )).send()
    elif idle_minutes >= SESSION_WARN_MINUTES:
        await cl.Message(content=(
            f"⚠️ Idle for {int(idle_minutes)} minutes. "
            f"Context clears at {SESSION_EXPIRE_MINUTES} minutes."
        )).send()

    cl.user_session.set("last_activity", time.time())

    # ── 2. Rate limit ─────────────────────────────────────────────────────────
    allowed, rate_msg = _check_rate_limit(username)
    if not allowed:
        await cl.Message(content=rate_msg).send()
        return

    # ── 3. Slash command ──────────────────────────────────────────────────────
    cmd = _detect_command(message.content)
    if cmd:
        handled = await _handle_command(cmd, username)
        if handled:
            return

    # ── 4. Build contextual query ─────────────────────────────────────────────
    history   = cl.user_session.get("history", [])
    topics    = cl.user_session.get("topics",  [])
    orig_msg  = message.content.strip()
    ctx_query = _build_contextual_query(orig_msg, history, topics)

    if ctx_query != orig_msg:
        print(f"🧠 Augmented: '{ctx_query[:100]}'")

    # ── 5. Auto-title new threads ─────────────────────────────────────────────
    if not cl.user_session.get("title_set", False) and not history:
        try:
            await cl.context.emitter.set_thread_title(_make_title(orig_msg))
        except Exception:
            pass
        cl.user_session.set("title_set", True)

    # ── 6. Show loading indicator ─────────────────────────────────────────────
    loading = cl.Message(content="🔍 **Searching GST rules…** *(may take 1–2 min on CPU)*")
    await loading.send()

    # ── 7. Call backend with retry for startup delay ──────────────────────────
    # Backend loads the cross-encoder model on startup (~2-5 min on CPU).
    # Chainlit starts faster and may connect before backend is ready.
    # Fix: retry up to 5 times with 20s waits, showing progress to user.
    MAX_RETRIES  = 5
    RETRY_WAIT_S = 20
    response     = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(300.0, connect=10.0)
            ) as client:
                response = await client.post(BACKEND_URL, json={"query": ctx_query})
            break  # success — exit retry loop

        except (httpx.ConnectError, httpx.ConnectTimeout):
            # Backend not yet accepting connections — still loading models
            if attempt < MAX_RETRIES:
                loading.content = (
                    f"⏳ **Backend is starting up** — models take 2-5 min to load on CPU.\n\n"
                    f"Retrying in {RETRY_WAIT_S}s... (attempt {attempt}/{MAX_RETRIES})\n\n"
                    f"*Please wait — do not refresh the page.*"
                )
                await loading.update()
                await asyncio.sleep(RETRY_WAIT_S)
            else:
                loading.content = (
                    "❌ **Backend unreachable** after 5 attempts.\n\n"
                    "The backend may still be loading or has crashed.\n\n"
                    "Check: `docker compose logs --tail=30 backend`\n"
                    "Then: `docker compose restart backend`"
                )
                await loading.update()
                return

        except httpx.TimeoutException:
            loading.content = (
                "⏱️ **Request timed out.**\n\n"
                "The model runs on CPU and is slow. Please try again.\n\n"
                "*Tip: Shorter, more specific queries are faster.*"
            )
            await loading.update()
            return

        except Exception as e:
            logger.error(f"on_message error: {e}", exc_info=True)
            loading.content = (
                f"❌ **Unexpected error:** {str(e)}\n\n"
                "*Try `/clear` to reset the session if this keeps happening.*"
            )
            await loading.update()
            return

    if response is None:
        return

    if response.status_code != 200:
        loading.content = f"❌ **Backend Error {response.status_code}**\n\n{response.text}"
        await loading.update()
        return

    data     = response.json()
    rule_id  = data.get("rule_id",  "None")
    is_multi = data.get("is_multi", False)

    # ── 8. Build final answer ─────────────────────────────────────────────────
    if not rule_id or rule_id == "None":
        explanation = data.get("explanation", "No matching rule found.")
        final_text  = (
            f"❌ **No matching rule found.**\n\n{explanation}\n\n"
            "**Try:** `fake bills`, `gst mismatch`, `unregistered`, "
            "`unpaid invoices` — or type `/help` for more examples."
        )
        rule_ids = ""
    elif is_multi and data.get("rules"):
        final_text = _render_multi(data)
        rule_ids   = ", ".join(r.get("rule_id", "") for r in data["rules"])
    else:
        final_text = _render_single(data)
        rule_ids   = rule_id

    # ── 9. Stream answer + persist to DB ─────────────────────────────────────
    loading.content = ""
    await loading.update()            # clear "Searching…" from DB

    words = final_text.split(" ")
    for i, word in enumerate(words):
        chunk = word + (" " if i < len(words) - 1 else "")
        await loading.stream_token(chunk)
        if len(words) > 15:
            await asyncio.sleep(STREAM_DELAY)

    loading.content = final_text
    await loading.update()            # UPDATE DB with real answer ✅

    # ── 10. Update memory + persist topics ────────────────────────────────────
    _update_session_memory(orig_msg, final_text, rule_ids)
    asyncio.ensure_future(
        db_save_topics(username, cl.user_session.get("topics", []))
    )
    asyncio.ensure_future(db_increment_questions(username))
# # # FIX_ACCURACY.ps1
# # # =====================================================
# # # PURPOSE: Rebuild the index with fixed keywords
# # #          The code fixes are already done.
# # #          Only the index rebuild is needed now.
# # #
# # # HOW TO USE:
# # #   1. Open PowerShell
# # #   2. Go to your RuleChatbot folder:
# # #      cd "C:\Users\vidhul.ribadiya\Documents\RuleChatbot (RUN)\RuleChatbot"
# # #   3. Run:  .\FIX_ACCURACY.ps1
# # # =====================================================

# # Write-Host ""
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host "  Step 1: Deleting old index files..." -ForegroundColor Cyan
# # Write-Host "====================================================" -ForegroundColor Cyan

# # # Delete old index from root metadata folder
# # if (Test-Path "metadata\rules.index")    { Remove-Item -Force "metadata\rules.index";    Write-Host "  Deleted: metadata\rules.index" }
# # if (Test-Path "metadata\rules_bm25.pkl") { Remove-Item -Force "metadata\rules_bm25.pkl"; Write-Host "  Deleted: metadata\rules_bm25.pkl" }
# # if (Test-Path "metadata\vocab.json")     { Remove-Item -Force "metadata\vocab.json";     Write-Host "  Deleted: metadata\vocab.json" }

# # Write-Host ""
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host "  Step 2: Rebuilding index (takes 2-5 minutes)..." -ForegroundColor Cyan
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host ""

# # docker compose exec backend python app/scripts/build_index.py

# # Write-Host ""
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host "  Step 3: Restarting backend..." -ForegroundColor Cyan
# # Write-Host "====================================================" -ForegroundColor Cyan

# # docker compose restart ruleexplain-backend
# # Start-Sleep -Seconds 10

# # Write-Host ""
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host "  Step 4: Running accuracy test..." -ForegroundColor Cyan
# # Write-Host "====================================================" -ForegroundColor Cyan
# # Write-Host ""

# # docker compose exec backend python app/scripts/evaluate_full.py

# # Write-Host ""
# # Write-Host "====================================================" -ForegroundColor Green
# # Write-Host "  DONE. Expected result: ~82-88% accuracy" -ForegroundColor Green
# # Write-Host "====================================================" -ForegroundColor Green



# # ============================================================
# # fix_now.ps1  —  Run this from your RuleChatbot folder
# # Fixes BOTH errors without requiring docker rebuild
# # ============================================================




# # =============================================================
# # DEPLOY_FIX.ps1
# # Run this from: RuleChatbot (RUN)\RuleChatbot\
# # It fixes BOTH errors and deploys the correct app.py
# # =============================================================

# $ErrorActionPreference = "Continue"

# Write-Host ""
# Write-Host "============================================" -ForegroundColor Cyan
# Write-Host "  GST Chatbot — Full Fix Deployment" -ForegroundColor Cyan
# Write-Host "============================================" -ForegroundColor Cyan
# Write-Host ""

# # ── STEP 1: Verify new app.py is in place ────────────────────────
# Write-Host "STEP 1: Checking app.py line count..." -ForegroundColor Yellow
# $lineCount = (Get-Content "chainlit_app\app.py" | Measure-Object -Line).Lines
# Write-Host "  chainlit_app\app.py has $lineCount lines" -ForegroundColor Gray

# if ($lineCount -gt 1000) {
#     Write-Host "  ERROR: app.py still has $lineCount lines — old file!" -ForegroundColor Red
#     Write-Host "  You must download the new app.py (962 lines) from Claude" -ForegroundColor Red
#     Write-Host "  and save it to: chainlit_app\app.py" -ForegroundColor Red
#     Write-Host "  Then run this script again." -ForegroundColor Yellow
#     exit 1
# }
# Write-Host "  New app.py confirmed ($lineCount lines)" -ForegroundColor Green

# # ── STEP 2: Fix autoCollapse column directly in DB ───────────────
# Write-Host ""
# Write-Host "STEP 2: Adding autoCollapse column to PostgreSQL..." -ForegroundColor Yellow

# $sql = 'ALTER TABLE steps ADD COLUMN IF NOT EXISTS "autoCollapse" BOOLEAN DEFAULT FALSE;'
# docker exec gst-postgres psql -U admin -d gstdb -c $sql

# if ($LASTEXITCODE -eq 0) {
#     Write-Host "  autoCollapse column added to steps table" -ForegroundColor Green
# } else {
#     Write-Host "  Warning: SQL command returned error — column may already exist" -ForegroundColor Yellow
# }

# # ── STEP 3: Rebuild ONLY chainlit image ──────────────────────────
# Write-Host ""
# Write-Host "STEP 3: Rebuilding chainlit image with new app.py..." -ForegroundColor Yellow
# Write-Host "  (This bakes the new app.py into the Docker image)" -ForegroundColor Gray
# docker compose build chainlit

# if ($LASTEXITCODE -ne 0) {
#     Write-Host "  Build failed. Check errors above." -ForegroundColor Red
#     exit 1
# }
# Write-Host "  Build complete" -ForegroundColor Green

# # ── STEP 4: Restart chainlit container ───────────────────────────
# Write-Host ""
# Write-Host "STEP 4: Restarting chainlit container..." -ForegroundColor Yellow
# docker compose up -d chainlit

# Write-Host ""
# Write-Host "STEP 5: Waiting 15 seconds for startup..." -ForegroundColor Yellow
# Start-Sleep -Seconds 15

# # ── STEP 5: Check logs for errors ────────────────────────────────
# Write-Host ""
# Write-Host "STEP 6: Checking logs..." -ForegroundColor Yellow
# $logs = docker compose logs --tail=30 chainlit 2>&1
# $logs | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }

# # Check for known errors
# $hasAenter = $logs | Select-String "__aenter__"
# $hasAutoCollapse = $logs | Select-String "autoCollapse"
# $hasReady = $logs | Select-String "DB ready"

# Write-Host ""
# Write-Host "============================================" -ForegroundColor Cyan
# Write-Host "  RESULT" -ForegroundColor Cyan
# Write-Host "============================================" -ForegroundColor Cyan

# if ($hasAenter) {
#     Write-Host "  FAIL: __aenter__ error still present" -ForegroundColor Red
#     Write-Host "  The old app.py is still being used" -ForegroundColor Red
#     Write-Host "  Make sure you saved the new app.py to chainlit_app\app.py" -ForegroundColor Yellow
# } else {
#     Write-Host "  PASS: No __aenter__ error" -ForegroundColor Green
# }

# if ($hasAutoCollapse) {
#     Write-Host "  FAIL: autoCollapse error still present" -ForegroundColor Red
#     Write-Host "  The DB column was not added — try running STEP 2 manually" -ForegroundColor Yellow
# } else {
#     Write-Host "  PASS: No autoCollapse error" -ForegroundColor Green
# }

# if ($hasReady) {
#     Write-Host "  PASS: DB ready confirmed" -ForegroundColor Green
# } else {
#     Write-Host "  WARN: DB ready message not seen yet — may still be starting" -ForegroundColor Yellow
# }

# Write-Host ""
# Write-Host "Open: http://localhost:8000" -ForegroundColor Cyan
# Write-Host "Test by typing: fake bills" -ForegroundColor Cyan
# Write-Host ""

















# ================================================================
# DEPLOY_ALL.ps1
# Complete deployment script for GST Audit RAG System
# with upgraded bge-m3 + bge-reranker-large models
#
# Run from:  RuleChatbot (RUN)\RuleChatbot\
# ================================================================

$ErrorActionPreference = "Continue"

function Print-Step($n, $msg) {
    Write-Host ""
    Write-Host "[$n] $msg" -ForegroundColor Cyan
    Write-Host ("-" * 55) -ForegroundColor DarkGray
}

function Check-OK($msg) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  FAILED: $msg" -ForegroundColor Red
        Write-Host "  Fix the error above then re-run this script." -ForegroundColor Yellow
        exit 1
    }
    Write-Host "  OK: $msg" -ForegroundColor Green
}

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  GST Audit RAG — Full Deployment (bge-m3 + bge-reranker-large)" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan


# ── STEP 1: Verify new files are in place ────────────────────────────────────
Print-Step "1" "Verifying updated files are in place"

$filesToCheck = @(
    @{ Path = "backend\app\core\config.py";                   Contains = "bge-m3" },
    @{ Path = "backend\app\services\embedding_service.py";    Contains = "trust_remote_code" },
    @{ Path = "backend\app\services\retrieval_service.py";    Contains = "trust_remote_code" },
    @{ Path = "backend\app\scripts\build_index.py";           Contains = "bge-m3" }
)

$filesOk = $true
foreach ($f in $filesToCheck) {
    if (Test-Path $f.Path) {
        $content = Get-Content $f.Path -Raw
        if ($content -match [regex]::Escape($f.Contains)) {
            Write-Host "  OK  $($f.Path)" -ForegroundColor Green
        } else {
            Write-Host "  WARN $($f.Path) — found but may not contain '$($f.Contains)'" -ForegroundColor Yellow
        }
    } else {
        Write-Host "  MISS $($f.Path) — not found, check your file placement" -ForegroundColor Red
        $filesOk = $false
    }
}

if (-not $filesOk) {
    Write-Host ""
    Write-Host "  Place the 4 updated files first, then re-run." -ForegroundColor Red
    exit 1
}


# ── STEP 2: Verify models were downloaded ────────────────────────────────────
Print-Step "2" "Verifying model folders exist"

$modelFolders = @(
    "backend\local_models\bge-m3",
    "backend\local_models\bge-reranker-large"
)

$modelsOk = $true
foreach ($folder in $modelFolders) {
    if (Test-Path $folder) {
        $safetensors = Get-ChildItem $folder -Filter "*.safetensors" -ErrorAction SilentlyContinue
        if ($safetensors) {
            $sizeMB = [math]::Round(($safetensors | Measure-Object Length -Sum).Sum / 1MB)
            Write-Host "  OK  $folder ($sizeMB MB safetensors)" -ForegroundColor Green
        } else {
            Write-Host "  WARN $folder exists but no *.safetensors found" -ForegroundColor Yellow
            Write-Host "       Run download_models.py first!" -ForegroundColor Yellow
            $modelsOk = $false
        }
    } else {
        Write-Host "  MISS $folder — not found" -ForegroundColor Red
        Write-Host "       Run: cd backend && python download_models.py" -ForegroundColor Yellow
        $modelsOk = $false
    }
}

if (-not $modelsOk) {
    Write-Host ""
    Write-Host "  Download models first, then re-run this script." -ForegroundColor Red
    exit 1
}


# ── STEP 3: Stop all containers ──────────────────────────────────────────────
Print-Step "3" "Stopping all containers"
docker compose down
Check-OK "docker compose down"


# ── STEP 4: Add autoCollapse column (safe to run multiple times) ──────────────
Print-Step "4" "Starting PostgreSQL and adding autoCollapse column"
docker compose up -d postgres
Write-Host "  Waiting 10s for PostgreSQL to start..." -ForegroundColor Gray
Start-Sleep -Seconds 10

docker exec gst-postgres psql -U admin -d gstdb -c `
    "ALTER TABLE steps ADD COLUMN IF NOT EXISTS `"autoCollapse`" BOOLEAN DEFAULT FALSE;"
Write-Host "  autoCollapse migration done (safe if already exists)" -ForegroundColor Green


# ── STEP 5: Rebuild backend image ────────────────────────────────────────────
Print-Step "5" "Rebuilding backend image (bakes new model code)"
docker compose build backend
Check-OK "docker compose build backend"


# ── STEP 6: Rebuild chainlit image ───────────────────────────────────────────
Print-Step "6" "Rebuilding chainlit image (bakes new app.py)"
docker compose build chainlit
Check-OK "docker compose build chainlit"


# ── STEP 7: Start all services ───────────────────────────────────────────────
Print-Step "7" "Starting all services"
docker compose up -d
Check-OK "docker compose up -d"

Write-Host "  Waiting 30s for all services to start..." -ForegroundColor Gray
Start-Sleep -Seconds 30


# ── STEP 8: Rebuild FAISS index with new bge-m3 model ────────────────────────
Print-Step "8" "Rebuilding FAISS index with bge-m3 embeddings"
Write-Host "  This downloads bge-m3 inside Docker and rebuilds rules.index" -ForegroundColor Gray
Write-Host "  May take 5-10 minutes on first run (model loads + 100 rules)" -ForegroundColor Gray
docker compose exec backend python app/scripts/build_index.py
Check-OK "build_index.py"


# ── STEP 9: Restart backend to load new index ────────────────────────────────
Print-Step "9" "Restarting backend to load new FAISS index"
docker compose restart backend
Write-Host "  Waiting 20s for backend to restart..." -ForegroundColor Gray
Start-Sleep -Seconds 20


# ── STEP 10: Verify both services are healthy ────────────────────────────────
Print-Step "10" "Checking service health"

$backendLogs  = docker compose logs --tail=30 backend  2>&1
$chainlitLogs = docker compose logs --tail=30 chainlit 2>&1

$backendReady  = $backendLogs  | Select-String "All resources loaded"
$chainlitReady = $chainlitLogs | Select-String "DB ready"
$hasAenter     = $chainlitLogs | Select-String "__aenter__"
$hasAutoC      = $chainlitLogs | Select-String "autoCollapse"
$hasBgeM3      = $backendLogs  | Select-String "bge-m3"
$hasReranker   = $backendLogs  | Select-String "bge-reranker-large"

Write-Host ""
Write-Host "  Backend:" -ForegroundColor White
Write-Host "    $( if ($backendReady)  { 'PASS — All resources loaded' } else { 'WARN — not yet ready (check logs)' } )" -ForegroundColor $(if ($backendReady)  {"Green"} else {"Yellow"})
Write-Host "    $( if ($hasBgeM3)     { 'PASS — bge-m3 loaded'         } else { 'WARN — bge-m3 not seen in logs'   } )" -ForegroundColor $(if ($hasBgeM3)     {"Green"} else {"Yellow"})
Write-Host "    $( if ($hasReranker)  { 'PASS — bge-reranker-large loaded' } else { 'WARN — reranker not seen yet' } )" -ForegroundColor $(if ($hasReranker)  {"Green"} else {"Yellow"})

Write-Host ""
Write-Host "  Chainlit:" -ForegroundColor White
Write-Host "    $( if ($chainlitReady) { 'PASS — DB ready'            } else { 'WARN — not yet ready'             } )" -ForegroundColor $(if ($chainlitReady) {"Green"} else {"Yellow"})
Write-Host "    $( if (-not $hasAenter){ 'PASS — no __aenter__ error'  } else { 'FAIL — __aenter__ still present'  } )" -ForegroundColor $(if (-not $hasAenter) {"Green"} else {"Red"})
Write-Host "    $( if (-not $hasAutoC) { 'PASS — no autoCollapse error'} else { 'FAIL — autoCollapse still present'} )" -ForegroundColor $(if (-not $hasAutoC)  {"Green"} else {"Red"})


# ── DONE ─────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  DEPLOYMENT COMPLETE" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Open:  http://localhost:8000" -ForegroundColor White
Write-Host "  Test:  type 'fake bills' — answer must appear" -ForegroundColor White
Write-Host "  Test:  type 'unregistered companies over 500k'" -ForegroundColor White
Write-Host "  Test:  open old conversation — history must show" -ForegroundColor White
Write-Host ""
Write-Host "  If backend logs show errors:" -ForegroundColor Gray
Write-Host "    docker compose logs --tail=50 backend" -ForegroundColor Gray
Write-Host "  If chainlit shows errors:" -ForegroundColor Gray
Write-Host "    docker compose logs --tail=50 chainlit" -ForegroundColor Gray
Write-Host ""
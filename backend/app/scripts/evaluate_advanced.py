import os
import sys
import time
from collections import defaultdict

# Ensure the app module is in the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from app.services.retrieval_service import retrieve_rule, load_faiss_index, load_rules, load_bm25_index

# ==========================================
# ADVANCED STRESS-TEST DATASET
# ==========================================
TEST_CASES = [
    # --- CATEGORY 1: Exact Matches & Sparse Search (BM25 Priority) ---
    {"category": "Exact Match", "query": "Find rule R093", "expected_rule_id": "R093"},
    {"category": "Exact Match", "query": "Find rule R024", "expected_rule_id": "R024"},
    {"category": "Exact Match", "query": "gst_number LIKE 'GST000%'", "expected_rule_id": "R048"},
    {"category": "Exact Match", "query": "city='Mumbai'", "expected_rule_id": "R020"},
    {"category": "Exact Match", "query": "Businesses without a GST number (IS NULL)", "expected_rule_id": "R069"},

    # --- CATEGORY 2: Business Slang & Semantic Search (FAISS Priority) ---
    {"category": "Semantic", "query": "Show me invoices where the GST charged is less than 18%.", "expected_rule_id": "R002"},
    {"category": "Semantic", "query": "Get me all invoices over 500k.", "expected_rule_id": "R006"},
    {"category": "Semantic", "query": "Pull all records that have been flagged for fraud.", "expected_rule_id": "R004"},
    {"category": "Semantic", "query": "Which businesses have multiple fraud flags?", "expected_rule_id": "R055"},
    {"category": "Semantic", "query": "Invoices where no GST was charged at all (Zero GST).", "expected_rule_id": "R026"},
    {"category": "Semantic", "query": "List the top 10 highest value invoices.", "expected_rule_id": "R019"},
    {"category": "Semantic", "query": "Show me companies operating out of Mumbai.", "expected_rule_id": "R020"},
    {"category": "Semantic", "query": "Find unregistered businesses.", "expected_rule_id": "R100"},
    {"category": "Semantic", "query": "Find payments that failed or have a status of 0.", "expected_rule_id": "R008"},

    # --- CATEGORY 3: Complex Logic & Math (Cross-Encoder Priority) ---
    {"category": "Complex Logic", "query": "Show me unpaid invoices older than 60 days.", "expected_rule_id": "R003"},
    {"category": "Complex Logic", "query": "High value invoices over 300k from Delhi.", "expected_rule_id": "R024"},
    {"category": "Complex Logic", "query": "GST charged is abnormally high, over 25 percent.", "expected_rule_id": "R011"},
    {"category": "Complex Logic", "query": "Payment amount is less than half (50%) of the total invoice amount.", "expected_rule_id": "R012"},
    {"category": "Complex Logic", "query": "Invoices dated in the future (greater than current date).", "expected_rule_id": "R014"},
    {"category": "Complex Logic", "query": "Invoice amounts between 100,000 and 200,000.", "expected_rule_id": "R015"},
    {"category": "Complex Logic", "query": "Invoices that are larger than the overall average invoice amount.", "expected_rule_id": "R016"},
    {"category": "Complex Logic", "query": "Businesses whose total sum of invoices exceeds 2 million.", "expected_rule_id": "R017"},
    {"category": "Complex Logic", "query": "Invoices created in the current month.", "expected_rule_id": "R018"},
    {"category": "Complex Logic", "query": "Unpaid invoices over 400,000.", "expected_rule_id": "R077"},
    {"category": "Complex Logic", "query": "Fraudulent invoices that also have an amount over 700k.", "expected_rule_id": "R021"}
]

def run_evaluation():
    print("🚀 Starting Advanced RAG Stress Test...")
    
    # Pre-load resources
    load_faiss_index()
    load_rules()
    load_bm25_index()
    
    category_stats = defaultdict(lambda: {"passed": 0, "total": 0})
    results_log = []
    passed = 0
    total = len(TEST_CASES)
    
    start_time = time.time()
    
    for i, test in enumerate(TEST_CASES, 1):
        query = test["query"]
        expected = test["expected_rule_id"]
        category = test["category"]
        
        category_stats[category]["total"] += 1
        
        print(f"\nEvaluating [{i}/{total}] ({category}): '{query}'")
        
        # Call retrieval pipeline
        result = retrieve_rule(query)
        
        if result and result.get("rule_id") == expected:
            status = "✅ PASS"
            passed += 1
            category_stats[category]["passed"] += 1
            actual = expected
        else:
            status = "❌ FAIL"
            actual = result.get("rule_id") if result else "None"
            
        results_log.append({
            "category": category,
            "query": query,
            "expected": expected,
            "actual": actual,
            "status": status
        })
        
    end_time = time.time()
    
    # ==========================================
    # PRINT SUMMARY DASHBOARD
    # ==========================================
    print("\n" + "="*90)
    print("📊 ADVANCED EVALUATION SUMMARY")
    print("="*90)
    print(f"{'Status':<8} | {'Expected':<10} | {'Actual':<10} | {'Category':<15} | {'Query'}")
    print("-" * 90)
    
    for log in results_log:
        short_query = log['query'][:40] + "..." if len(log['query']) > 40 else log['query']
        print(f"{log['status']:<8} | {log['expected']:<10} | {log['actual']:<10} | {log['category']:<15} | {short_query}")
        
    print("="*90)
    
    # Print Category Breakdown
    print("📈 ACCURACY BY CATEGORY:")
    for cat, stats in category_stats.items():
        cat_acc = (stats["passed"] / stats["total"]) * 100
        print(f"   - {cat:<15}: {cat_acc:5.1f}% ({stats['passed']}/{stats['total']})")
    
    print("-" * 90)
    accuracy = (passed / total) * 100
    avg_latency = (end_time - start_time) / total
    
    print(f"🏆 Overall Accuracy: {accuracy:.1f}% ({passed}/{total} correct)")
    print(f"⏱️ Average Speed:   {avg_latency:.3f} seconds per query")
    print("="*90)

if __name__ == "__main__":
    run_evaluation()
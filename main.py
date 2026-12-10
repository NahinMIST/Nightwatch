from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Dict, Any, List
import json
import os
import google.generativeai as genai
from datetime import datetime

# Configure Gemini API (Get free key from Google AI Studio)
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6KgUwUvIpIWzv2YBXFlQ5nHnqbGB3CNsZXdQfCKq8WxTQ"))
model = genai.GenerativeModel('gemini-1.5-flash', generation_config={"response_mime_type": "application/json"})

app = FastAPI()

# In-memory database for sessions
# structure: { "session_id": { "balances": {}, "processed_seqs": {}, "history": [], "ruleset": {} } }
DB = {}

@app.get("/health")
def health():
    return {"status": "ok"}

# --- LLM PARSER FUNCTION ---
def parse_rules_to_json(english_ruleset: dict) -> dict:
    prompt = f"""
    You are a strict JSON parser for a banking rule engine.
    Convert the following English ruleset into the exact JSON format required.
    
    Input ruleset:
    {json.dumps(english_ruleset, indent=2)}

    Output format required for EACH rule:
    {{
      "id": "string",
      "when": {{
        // Recursive object: {"all": [...]}, {"any": [...]}, {"not": {...}}, or leaf {"fact": "keyword", "op": "operator", "value": "val"}
      }},
      "then": {{"decision": "APPROVE|HOLD|DECLINE", "reason": "NONE|ACCOUNT_TAKEOVER|...", "freeze": boolean}},
      "stop": boolean
    }}
    
    Refer to these exact Keywords for facts:
    event.amount, event.geo, event.rail, account.balance, txn.hour, 
    txn.geo_is_home, txn.amount_pct_of_monthly_avg, counterparty.is_new, 
    f.out_count_10m, f.failed_logins_45m, f.mins_since_sim_swap, etc.
    
    Refer to these exact Operators:
    eq, neq, gt, gte, lt, lte, in, not_in, contains_any, is_missing.
    
    Output MUST be a single JSON object containing a "rules" list, matching the input order.
    Do not output any markdown or explanation. Just the JSON.
    """
    try:
        response = model.generate_content(prompt)
        compiled = json.loads(response.text)
        return compiled
    except Exception as e:
        print("LLM Parsing Error:", e)
        return None

# --- RULE EVALUATOR FUNCTION ---
def evaluate_condition(cond: dict, context: dict) -> bool:
    if "all" in cond:
        return all(evaluate_condition(c, context) for c in cond["all"])
    if "any" in cond:
        return any(evaluate_condition(c, context) for c in cond["any"])
    if "not" in cond:
        return not evaluate_condition(cond["not"], context)
    
    # Leaf node
    fact_key = cond.get("fact")
    op = cond.get("op")
    val = cond.get("value")
    
    # Get fact value from context (history, balances, current event)
    fact_val = context.get(fact_key)
    
    # Handle missing facts
    if op == "is_missing":
        return fact_val is None
    if fact_val is None:
        return False # Strictly false for all other ops if missing

    try:
        if op == "eq": return fact_val == val
        if op == "neq": return fact_val != val
        if op == "gt": return fact_val > val
        if op == "gte": return fact_val >= val
        if op == "lt": return fact_val < val
        if op == "lte": return fact_val <= val
        if op == "in": return fact_val in val
        if op == "not_in": return fact_val not in val
        if op == "contains_any":
            if not isinstance(fact_val, str): return False
            fact_str = fact_val.lower()
            return any(str(v).lower() in fact_str for v in val)
    except:
        return False
    return False

# --- MAIN ENDPOINT ---
@app.post("/decide")
async def decide(request: Request):
    event = await request.json()
    session_id = event.get("session_id")
    seq = event.get("seq")
    event_type = event.get("type")
    
    # Init session
    if session_id not in DB:
        DB[session_id] = {"balances": {}, "processed_seqs": {}, "history": [], "ruleset": {}}
    session = DB[session_id]

    # 1. Idempotency (Duplicates)
    if seq in session["processed_seqs"]:
        return session["processed_seqs"][seq]

    # 2. SESSION_START
    if event_type == "SESSION_START":
        config = event.get("config", {})
        for acc in config.get("accounts", []):
            session["balances"][acc["account_id"]] = acc["balance"]
        
        # Compile rules
        english_rules = config.get("rules", {})
        compiled = parse_rules_to_json(english_rules)
        
        if compiled is None:
            response = {"error": "COMPILATION_FAILED"} # Will trigger 422 later
            session["processed_seqs"][seq] = response
            return response
        
        session["ruleset"] = compiled
        session["ruleset"]["default"] = english_rules.get("default", {"decision": "APPROVE", "reason": "NONE"})
        session["history"].append(event)
        
        # ACK Response for Session Start
        response = {"status": "ACK"} 
        session["processed_seqs"][seq] = response
        return response

    # 3. RULES_UPDATE
    if event_type == "RULES_UPDATE":
        english_rules = event.get("rules", {})
        compiled = parse_rules_to_json(english_rules)
        if compiled is None:
            response = {"error": "COMPILATION_FAILED"}
            session["processed_seqs"][seq] = response
            return response
        session["ruleset"] = compiled
        session["ruleset"]["default"] = english_rules.get("default", {"decision": "APPROVE", "reason": "NONE"})
        session["history"].append(event)
        
        response = {"status": "ACK"}
        session["processed_seqs"][seq] = response
        return response

    # 4. EVALUATE NORMAL EVENT
    # Build Context (Facts)
    account_id = event.get("account_id")
    context = {}
    
    # Basic built-in facts
    if account_id and account_id in session["balances"]:
        context["account.balance"] = session["balances"][account_id]
    
    if "ts" in event:
        try:
            dt = datetime.fromisoformat(event["ts"].replace("+06:00", ""))
            context["txn.hour"] = dt.hour
        except: pass

    if "geo" in event and "customer" in event:
        context["txn.geo_is_home"] = event["geo"] == event["customer"].get("home_geo")

    if "amount" in event and "customer" in event:
        avg = event["customer"].get("avg_monthly_out", 0)
        context["txn.amount_pct_of_monthly_avg"] = int((event["amount"] * 100) / max(1, avg))

    # Dynamic Features (Simplified - add more if time permits)
    # e.g., context["f.out_count_10m"] = ...
    
    # Apply default context from event fields directly (e.g., event.amount)
    for k, v in event.items():
        context[f"event.{k}"] = v
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                context[f"event.{k}.{sub_k}"] = sub_v

    # Run Rules Engine
    final_decision = session["ruleset"].get("default", {"decision": "APPROVE", "reason": "NONE"})
    matched_rule_id = None
    
    rules = session["ruleset"].get("rules", [])
    # Sort rules by priority (assumes LLM includes priority or we rely on provided list)
    # If LLM missed priority, assuming array order is correct.
    
    for rule in rules:
        if not rule.get("enabled", True): continue
        
        if evaluate_condition(rule["when"], context):
            final_decision = rule["then"]
            matched_rule_id = rule["id"]
            if rule.get("stop", False):
                break
    
    # Update Balance (Basic approximation)
    if account_id and account_id in session["balances"]:
        if event_type in ["TRANSFER", "CARD_TXN", "BILL_PAY", "MFS_CASHOUT"] and final_decision["decision"] == "APPROVE":
            session["balances"][account_id] -= event.get("amount", 0)
        elif event_type in ["SALARY_CREDIT", "REMITTANCE_IN"]:
            session["balances"][account_id] += event.get("amount", 0)

    # Format Response
    response = {
        "decision": final_decision.get("decision", "APPROVE"),
        "reason_code": final_decision.get("reason", "NONE"),
        "matched_rule": matched_rule_id
    }
    if final_decision.get("freeze"):
        response["freeze"] = True
        
    session["processed_seqs"][seq] = response
    session["history"].append(event)
    
    return response
from PIL import Image
import pytesseract
import cv2
import numpy as np
import re
import os
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
import psutil
import time
import platform

if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
else:
    pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"

IMAGE_PATH = r"C:\Users\TRISHA\OneDrive\Pictures\Screenshots\Screenshot (162).png"
RISK_FILE_PATH = r"C:\Users\TRISHA\OneDrive\Desktop\summarizer\Contract_Risk_Words.csv"
OUTPUT_DIR = os.path.dirname(IMAGE_PATH)
MASTER_RISK_CSV = os.path.join(OUTPUT_DIR, "risk_words_master.csv")

# thresholds
SIMILARITY_THRESHOLD_SEMANTIC = 0.72
MIN_LEXICAL_TERM_LENGTH = 4
CONTEXT_WINDOW_TOKENS = 4
SHORT_WORD_WHITELIST = {"shall", "may"}
STOPWORDS_FOR_RISK = {"the", "a", "an", "and", "or", "if", "in", "on", "at", "to", "of", "for"}
RISKY_CONTEXT_VERBS = {
    "liable", "indemnify", "indemnify and hold harmless", "pay", "terminate",
    "breach", "be liable", "compensate", "recover", "interest", "penalty"
}
SUMMARY_SENTENCES = 5
HIGHLIGHT_START = "❗"
HIGHLIGHT_END = "❗"


def load_risk_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Risk file not found at: {path}")

    risk_list = []
    _, ext = os.path.splitext(path.lower())
    try:
        if ext in [".csv", ".tsv"]:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            cols = [c.lower() for c in df.columns]
            term_col = df.columns[cols.index("term")] if "term" in cols else df.columns[0]
            meaning_col = df.columns[cols.index("meaning")] if "meaning" in cols else (df.columns[1] if df.shape[1] > 1 else None)
            for _, row in df.iterrows():
                term = str(row[term_col]).strip()
                meaning = str(row[meaning_col]).strip() if meaning_col else ""
                if term:
                    risk_list.append({"term": term, "meaning": meaning})
        else:
            with open(path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    if ":" in line:
                        term, meaning = line.split(":", 1)
                    elif " - " in line:
                        term, meaning = line.split(" - ", 1)
                    else:
                        term, meaning = line, ""
                    risk_list.append({"term": term.strip(), "meaning": meaning.strip()})
    except Exception as e:
        raise RuntimeError(f"Failed to parse risk file: {e}")

    seen = set()
    final = []
    for r in risk_list:
        t = r['term'].strip()
        if not t:
            continue
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        final.append({"term": t, "meaning": r.get("meaning", "").strip()})
    return final


def save_master_risk_terms(found_terms, master_path=MASTER_RISK_CSV):
    existing_terms = set()
    if os.path.exists(master_path):
        try:
            df_existing = pd.read_csv(master_path, dtype=str, keep_default_na=False)
            if "term" in df_existing.columns:
                existing_terms = set(df_existing["term"].dropna().str.lower().tolist())
        except Exception:
            existing_terms = set()

    new_rows = []
    for r in found_terms:
        key = r['term'].strip().lower()
        if not key:
            continue
        if key not in existing_terms:
            new_rows.append({"term": r['term'].strip(), "meaning": r.get("meaning", "").strip()})
            existing_terms.add(key)

    if new_rows:
        if os.path.exists(master_path):
            df_old = pd.read_csv(master_path, dtype=str, keep_default_na=False)
            df_new = pd.DataFrame(new_rows)
            df_combined = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_combined = pd.DataFrame(new_rows)
        df_combined.to_csv(master_path, index=False)
    return [r['term'] for r in new_rows]


def safe_wrap_once(text, match_text, start_marker=HIGHLIGHT_START, end_marker=HIGHLIGHT_END):
    pattern = re.compile(rf"(?i)\b({re.escape(match_text)})\b")
    def repl(m):
        original = m.group(1)
        left_index = m.start(1) - len(start_marker)
        right_index = m.end(1) + len(end_marker)
        already_wrapped = False
        if left_index >= 0 and text[left_index:m.start(1)] == start_marker:
            already_wrapped = True
        if right_index <= len(text) and text[m.end(1):right_index] == end_marker:
            already_wrapped = True
        if already_wrapped:
            return original
        return f"{start_marker}{original}{end_marker}"
    return pattern.sub(repl, text)


def is_valid_lexical_term(term):
    t = term.strip()
    if not t:
        return False
    if t.isdigit():
        return False
    if t.lower() in STOPWORDS_FOR_RISK:
        return False
    if " " in t:
        return True
    if len(t) >= MIN_LEXICAL_TERM_LENGTH:
        return True
    if t.lower() in SHORT_WORD_WHITELIST:
        return True
    return False


def short_word_in_risky_context(line, term):
    tokens = re.findall(r"\w+|\S", line)
    toks_lower = [t.lower() for t in tokens]
    idxs = [i for i, t in enumerate(toks_lower) if t == term.lower()]
    if not idxs:
        return False
    for i in idxs:
        start = max(0, i - CONTEXT_WINDOW_TOKENS)
        end = min(len(toks_lower), i + CONTEXT_WINDOW_TOKENS + 1)
        window = " ".join(toks_lower[start:end])
        for v in RISKY_CONTEXT_VERBS:
            if v in window:
                return True
    return False


def sentence_meaning_explanations(lines):
    explanations = []
    for line in lines:
        low = line.lower()
        if any(k in low for k in ["agreement", "party", "parties"]):
            explanations.append("Refers to parties or terms of the agreement.")
        elif any(k in low for k in ["payment", "invoice", "due", "fee", "payable"]):
            explanations.append("Relates to payment or financial terms.")
        elif any(k in low for k in ["terminate", "termination", "cancel", "renewal"]):
            explanations.append("Talks about termination or renewal.")
        elif any(k in low for k in ["confidential", "secret", "non-disclosure", "nda"]):
            explanations.append("Mentions confidentiality or non-disclosure obligations.")
        elif any(k in low for k in ["liabil", "indemn", "damages", "fault", "negligence"]):
            explanations.append("Discusses liability, indemnity or legal responsibility.")
        else:
            explanations.append("General contractual statement.")
    return explanations


def pick_summary_sentences(lines, embeddings, k=5):
    if not lines:
        return []
    emb_stack = torch.stack(list(embeddings)) if isinstance(embeddings, (list, tuple)) else embeddings
    centroid = torch.mean(emb_stack, dim=0, keepdim=True)
    sims = util.cos_sim(emb_stack, centroid).squeeze(1).cpu().numpy()
    idx_sorted = np.argsort(-sims)
    topk = sorted(idx_sorted[:min(k, len(lines))])
    return [lines[i] for i in topk]


# MAIN
def main():
    # --- PERFORMANCE MONITORING START ---
    start_time = time.time()
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)
    print(f"\n[Performance Monitor] Memory before execution: {mem_before:.2f} MB")

    # --- OCR ---
    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise RuntimeError("Failed to read image with OpenCV.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2)
    resized = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    smooth = cv2.GaussianBlur(resized, (3, 3), 0)
    processed_img = Image.fromarray(smooth)

    config = r"--oem 3 --psm 4"
    ocr_text = pytesseract.image_to_string(processed_img, lang="eng", config=config)
    highlighted_contract = ocr_text

    lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    print("\n--- OCR Extracted Lines ---")
    for i, l in enumerate(lines, 1):
        print(f"{i}. {l}")

    print("\n[Loading sentence-transformers model]")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    line_embeddings = model.encode(lines, convert_to_tensor=True)

    risk_terms = load_risk_file(RISK_FILE_PATH)
    if not risk_terms:
        raise ValueError("No risk terms loaded from provided file.")
    print(f"Loaded {len(risk_terms)} risk terms from: {RISK_FILE_PATH}")

    risk_texts = [r['meaning'] if r.get('meaning') else r['term'] for r in risk_terms]
    risk_embeddings = model.encode(risk_texts, convert_to_tensor=True)

    lexical_candidates = [r for r in risk_terms if is_valid_lexical_term(r['term'])]
    results = []
    found_terms_in_contract = []
    explanations = sentence_meaning_explanations(lines)

    for idx, (line, emb, expl) in enumerate(zip(lines, line_embeddings, explanations), start=1):
        lexical_matches = []
        reasons = []
        detection_sources = []

        for r in lexical_candidates:
            term = r['term']
            if re.search(rf"\b{re.escape(term)}\b", line, flags=re.IGNORECASE):
                if len(term) < MIN_LEXICAL_TERM_LENGTH and term.lower() not in SHORT_WORD_WHITELIST:
                    continue
                if term.lower() in SHORT_WORD_WHITELIST:
                    if not short_word_in_risky_context(line, term):
                        continue
                lexical_matches.append(r)

        for t in lexical_matches:
            highlighted_contract = safe_wrap_once(highlighted_contract, t['term'])
            if t not in found_terms_in_contract:
                found_terms_in_contract.append(t)
            reasons.append(f"Contains risky term '{t['term']}'" + (f" ({t['meaning']})" if t.get('meaning') else ""))
            detection_sources.append("lexical")

        best_score = 0.0
        best_match = None
        if not lexical_matches:
            sims = util.cos_sim(emb, risk_embeddings)[0].cpu().numpy()
            best_idx = int(np.argmax(sims))
            best_score = float(sims[best_idx])
            best_match = risk_terms[best_idx]
            if best_score >= SIMILARITY_THRESHOLD_SEMANTIC:
                if not best_match['term'].strip().isdigit():
                    reasons.append(f"Semantically similar to '{best_match['term']}' (score={best_score:.2f})")
                    detection_sources.append("semantic")
                    if best_match not in found_terms_in_contract:
                        found_terms_in_contract.append(best_match)
                    if is_valid_lexical_term(best_match['term']):
                        highlighted_contract = safe_wrap_once(highlighted_contract, best_match['term'])

        risk_flag = len(reasons) > 0
        results.append({
            "Line No": idx,
            "Line Text": line,
            "Meaning (short)": expl,
            "Matched_Risky_Words": "; ".join([m['term'] for m in lexical_matches]) if lexical_matches else (best_match['term'] if (best_match and best_score >= SIMILARITY_THRESHOLD_SEMANTIC) else ""),
            "Matched_Meanings": "; ".join([m.get('meaning','') for m in lexical_matches]) if lexical_matches else (best_match.get('meaning','') if (best_match and best_score >= SIMILARITY_THRESHOLD_SEMANTIC) else ""),
            "Risk_Status": "⚠ Risky" if risk_flag else "✅ Safe",
            "Why_Risky": "; ".join(reasons) if reasons else "No detected risk.",
            "Detection_Source": ",".join(detection_sources) if detection_sources else "none",
            "Best_Semantic_Score": round(best_score, 3)
        })

    out_csv = os.path.join(OUTPUT_DIR, "risk_analysis_results.csv")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nSaved risk analysis CSV: {out_csv}")

    unique_new = {}
    for item in found_terms_in_contract:
        k = item['term'].strip().lower()
        if k and k not in unique_new:
            unique_new[k] = {"term": item['term'].strip(), "meaning": item.get("meaning","").strip()}
    added = save_master_risk_terms(list(unique_new.values()), MASTER_RISK_CSV)
    print(f"Updated master risk CSV ({MASTER_RISK_CSV}) with new terms: {added}")

    highlight_path = os.path.join(OUTPUT_DIR, "highlighted_contract.txt")
    with open(highlight_path, "w", encoding="utf-8") as f:
        f.write(highlighted_contract)
    print(f"Saved highlighted contract: {highlight_path}")

    line_emb_list = [e for e in line_embeddings]
    summary_sentences = pick_summary_sentences(lines, line_emb_list, k=SUMMARY_SENTENCES)
    risky_lines = [r["Line Text"] for r in results if r["Risk_Status"].startswith("⚠")]

    summary_text = "CONTRACT SUMMARY\n\n"
    summary_text += "This summary provides a concise overview of the contract.\n\n"
    summary_text += "Representative Sentences:\n"
    for s in summary_sentences:
        summary_text += f"- {s}{' ⚠' if s in risky_lines else ''}\n"

    risk_count = len(risky_lines)
    if risk_count == 0:
        level = "Low"
    elif risk_count <= 3:
        level = "Medium"
    else:
        level = "High"
    summary_text += f"\nOverall Risk Level: {level}\n"
    summary_text += f"Total Risky Clauses: {risk_count}\n\n"
    summary_text += "Key Risky Lines (brief):\n"
    for r in results:
        if r["Risk_Status"].startswith("⚠"):
            summary_text += f"- {r['Line Text']} → {r['Why_Risky']}\n"

    summary_path = os.path.join(OUTPUT_DIR, "contract_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Saved contract summary: {summary_path}")

    # --- PERFORMANCE MONITORING END ---
    end_time = time.time()
    mem_after = process.memory_info().rss / (1024 * 1024)
    runtime = end_time - start_time

    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"Runtime: {runtime:.2f} seconds")
    print(f"Peak Memory Usage: {mem_after - mem_before:.2f} MB (approx.)")
    print(f"Final Memory in Use: {mem_after:.2f} MB")

    print("\n☑️ Done. Outputs:")
    print(f" - risk_analysis: {out_csv}")
    print(f" - master risk words: {MASTER_RISK_CSV}")
    print(f" - highlighted_contract: {highlight_path}")
    print(f" - contract_summary: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Fatal error:", exc)
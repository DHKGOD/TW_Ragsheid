#!/usr/bin/env python3
"""Extract and chunk IRS PDF publications into passages for evaluation."""

import fitz  # PyMuPDF
import os
import json
import re

CORPUS_DIR = "irs_corpus"


def chunk_text(text, min_len=100, max_len=600):
    """Split text into passages of reasonable length."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    passages = []
    current = ''
    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent) < 10:
            continue
        if len(current) + len(sent) < max_len:
            current = (current + ' ' + sent).strip()
        else:
            if len(current) >= min_len:
                passages.append(current)
            current = sent
    if len(current) >= min_len:
        passages.append(current)
    return passages


def extract_pdf(path):
    """Extract and clean text from a PDF."""
    doc = fitz.open(path)
    full_text = ''
    for page in doc:
        text = page.get_text()
        # Join broken lines (PDF line wraps)
        text = re.sub(r'\n(?=[a-z])', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        full_text += text + ' '
    doc.close()
    return full_text


def main():
    all_passages = []
    stats = {}

    for pdf_file in sorted(os.listdir(CORPUS_DIR)):
        if not pdf_file.endswith('.pdf'):
            continue
        path = os.path.join(CORPUS_DIR, pdf_file)
        print(f"Processing {pdf_file}...")

        full_text = extract_pdf(path)
        passages = chunk_text(full_text)

        for p in passages:
            all_passages.append({"text": p, "source": pdf_file})

        stats[pdf_file] = len(passages)
        print(f"  {len(passages)} passages, {len(full_text):,} chars")

    # Save all passages
    out_path = os.path.join(CORPUS_DIR, "all_passages.json")
    with open(out_path, "w") as f:
        json.dump(all_passages, f, indent=2)

    print(f"\nTotal: {len(all_passages)} passages")
    for name, count in stats.items():
        print(f"  {name}: {count}")

    # Count passages with dollar amounts
    dollar_count = sum(1 for p in all_passages if re.search(r'\$\d', p["text"]))
    pct_count = sum(1 for p in all_passages if re.search(r'\d+%|\d+\s*percent', p["text"]))
    print(f"\nPassages with $ amounts: {dollar_count}")
    print(f"Passages with percentages: {pct_count}")

    # Show samples
    print("\n--- Sample Passages ---")
    shown = 0
    for p in all_passages:
        if re.search(r'\$[\d,]+', p["text"]) and shown < 5:
            print(f"\n[{p['source']}]:")
            print(f"  {p['text'][:300]}")
            shown += 1

    return all_passages


if __name__ == "__main__":
    passages = main()

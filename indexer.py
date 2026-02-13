# indexer.py
import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

from preprocessor import Preprocessor, PreprocessorConfig

def read_corpus_files(corpus_dir: str) -> List[Tuple[int, str, str]]:
    """
    Returns list of (doc_id, filename, text)
    doc_id starts at 1.
    """
    files = sorted([
        f for f in os.listdir(corpus_dir)
        if os.path.isfile(os.path.join(corpus_dir, f)) and f.lower().endswith(".txt")
    ])

    docs = []
    for i, fname in enumerate(files, start=1):
        path = os.path.join(corpus_dir, fname)
        with open(path, "r", encoding="utf-8") as fp:
            text = fp.read()
        docs.append((i, fname, text))
    return docs

def build_inverted_index(docs, preprocessor: Preprocessor, positional: bool = False):
    """
    If positional=False:
      index[term] = sorted list of doc_ids (no duplicates)
    If positional=True:
      index[term][doc_id] = [pos1, pos2, ...]
    """
    doc_id_to_name: Dict[int, str] = {}
    if not positional:
        postings = defaultdict(set)  # term -> set(doc_id)
        for doc_id, fname, text in docs:
            doc_id_to_name[doc_id] = fname
            tokens = preprocessor.preprocess(text)
            for tok in set(tokens):
                postings[tok].add(doc_id)
        # convert to sorted lists
        index = {term: sorted(list(docset)) for term, docset in postings.items()}
        return index, doc_id_to_name
    else:
        postings = defaultdict(lambda: defaultdict(list))  # term -> doc_id -> positions
        for doc_id, fname, text in docs:
            doc_id_to_name[doc_id] = fname
            tokens = preprocessor.preprocess(text)
            for pos, tok in enumerate(tokens):
                postings[tok][doc_id].append(pos)
        # convert nested defaultdicts to dicts
        index = {term: {str(doc): pos_list for doc, pos_list in docmap.items()}
                 for term, docmap in postings.items()}
        return index, doc_id_to_name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Path to corpus folder with .txt files")
    parser.add_argument("--index", required=True, help="Path to output JSON index file")
    parser.add_argument("--positional", action="store_true", help="Build positional index")
    args = parser.parse_args()

    docs = read_corpus_files(args.corpus)

    cfg = PreprocessorConfig(
        do_casefold=True,
        do_lemmatize=True,
        keep_numbers=True,
        normalize_dates=True
    )
    pre = Preprocessor(cfg)

    index, doc_map = build_inverted_index(docs, pre, positional=args.positional)

    # compute df stats
    if not args.positional:
        df = {term: len(postings) for term, postings in index.items()}
    else:
        df = {term: len(doc_dict) for term, doc_dict in index.items()}

    out = {
        "metadata": {
            "num_docs": len(docs),
            "positional": args.positional,
            "preprocessor": cfg.__dict__,
        },
        "doc_id_map": {str(k): v for k, v in doc_map.items()},
        "df": df,
        "index": index
    }

    with open(args.index, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Wrote index to {args.index} with {len(index)} terms.")

if __name__ == "__main__":
    main()

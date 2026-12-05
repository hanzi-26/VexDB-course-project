"""trec_eval-compatible linear-gain nDCG and binary Recall."""

from math import log2


def quality(ranked, judged, k=10):
    positives = {doc: rel for doc, rel in judged.items() if rel > 0}
    if not positives:
        raise ValueError("Query needs a positively judged document")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate document in ranking")
    ideal = sum(rel/log2(i+2) for i, rel in enumerate(sorted(positives.values(), reverse=True)[:k]))
    dcg = sum(positives.get(doc, 0)/log2(i+2) for i, doc in enumerate(ranked[:k]))
    return dcg/ideal, len(set(ranked[:k]) & positives.keys())/len(positives)

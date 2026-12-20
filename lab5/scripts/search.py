"""Поиск двустиший по словам и триграммам с оценкой Hit@3."""

import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def words(text):
    return re.findall(r"[^\W\d_]+", text.lower())


def trigrams(text):
    for word in words(text):
        for start in range(len(word) - 2):
            yield word[start : start + 3]


METHODS = {"words": words, "trigrams": trigrams}


def unit_vector(counts, idf):
    """Веса TF-IDF, нормированные по длине вектора."""
    weights = {term: tf * idf[term] for term, tf in counts.items() if term in idf}
    length = math.sqrt(math.fsum(weight ** 2 for weight in weights.values()))
    if not length:
        return {}
    return {term: weight / length for term, weight in weights.items()}


def build_index(documents, tokenize):
    counts = {}
    df = Counter()
    for doc in documents:
        frequencies = Counter(tokenize(doc["text"]))
        counts[doc["doc_id"]] = frequencies
        # Каждое двустишие учитывается в df признака только один раз.
        df.update(frequencies.keys())

    size = len(documents)
    idf = {term: 1 + math.log((1 + size) / (1 + n)) for term, n in df.items()}
    vectors = {doc_id: unit_vector(tf, idf) for doc_id, tf in counts.items()}
    return idf, vectors


def top_three(query_vector, vectors):
    if not query_vector:
        return []
    matches = []
    for doc_id, vector in vectors.items():
        # Для единичных векторов скалярное произведение равно косинусу.
        score = math.fsum(
            weight * vector.get(term, 0) for term, weight in query_vector.items()
        )
        if score > 0:
            matches.append((doc_id, score))
    matches.sort(key=lambda pair: (-pair[1], pair[0]))
    return matches[:3]


def hit(relevant_ids, ranked_ids):
    return int(bool(set(relevant_ids.split()).intersection(ranked_ids.split()[:3])))


def search(documents, queries):
    doc_ids = {doc["doc_id"] for doc in documents}
    if not documents or len(doc_ids) != len(documents):
        raise ValueError("Пустой корпус или повторяющиеся doc_id")
    rows = []
    for query in queries:
        relevant = set(query["relevant_doc_ids"].split())
        if not relevant or not relevant.issubset(doc_ids):
            raise ValueError(f"Проверьте эталон для {query['query_id']}")
        rows.append(query.copy())

    for method, tokenize in METHODS.items():
        idf, vectors = build_index(documents, tokenize)
        for row in rows:
            query_vector = unit_vector(Counter(tokenize(row["query"])), idf)
            matches = top_three(query_vector, vectors)
            ranked_ids = " ".join(doc_id for doc_id, _ in matches)
            row[f"{method}_top3"] = ranked_ids
            row[f"{method}_scores"] = " ".join(f"{score:.8f}" for _, score in matches)
            row[f"{method}_hit"] = hit(row["relevant_doc_ids"], ranked_ids)
    return rows


def summarize(rows):
    if not rows or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Нет запросов или повторяются query_id")
    summary = []
    for method in METHODS:
        hits = 0
        for row in rows:
            value = hit(row["relevant_doc_ids"], row[f"{method}_top3"])
            if value != int(row[f"{method}_hit"]):
                raise ValueError(f"Ошибка оценки {method} для {row['query_id']}")
            hits += value
        summary.append({
            "method": method,
            "hits": hits,
            "queries": len(rows),
            "hit_at_3": f"{hits / len(rows):.8f}",
            "hit_at_3_percent": f"{100 * hits / len(rows):.2f}",
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recalculate", action="store_true",
        help="Пересчитать Hit@3 из сохранённых ответов без запуска поиска",
    )
    args = parser.parse_args()
    predictions = RESULTS / "predictions.csv"
    if args.recalculate:
        rows = read_csv(predictions)
    else:
        documents = read_csv(ROOT / "data" / "documents.csv")
        queries = read_csv(ROOT / "data" / "queries.csv")
        rows = search(documents, queries)

    summary = summarize(rows)
    RESULTS.mkdir(exist_ok=True)
    if not args.recalculate:
        save_csv(predictions, rows)
    save_csv(RESULTS / "summary.csv", summary)
    for result in summary:
        print(f"{result['method']}: {result['hits']}/{result['queries']} "
              f"(Hit@3 = {result['hit_at_3_percent']}%)")


if __name__ == "__main__":
    main()

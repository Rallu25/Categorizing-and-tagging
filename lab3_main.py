import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy


class Tee:
    def __init__(self, filename: str):
        self.file = open(filename, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)

    def flush(self):
        self.file.flush()
        self.stdout.flush()

    def close(self):
        self.file.close()


def pos_tagging_demo(nlp, text: str, top_n: int = 15):
    doc = nlp(text)

    tokens_pos = [(t.text, t.pos_, t.tag_) for t in doc if not t.is_space]
    pos_counts = Counter([pos for _, pos, _ in tokens_pos])

    print("\n================ POS TAGGING (MY TEXT) ================")
    print("Text:", text)
    print("\n--- Token / POS / Tag (first 60) ---")
    for i, (tok, pos, tag) in enumerate(tokens_pos[:60], 1):
        print(f"{i:02d}. {tok:<15} {pos:<6} {tag}")

    print("\n--- POS Distribution (top) ---")
    for pos, cnt in pos_counts.most_common(top_n):
        print(f"{pos:<6} {cnt}")

    return tokens_pos, pos_counts

def bigrams_from_text(nlp, text: str, top_n: int = 20):
    doc = nlp(text)
    words = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]

    bigrams = list(zip(words, words[1:]))
    bigram_counts = Counter(bigrams)

    print("\n================ COLLOCATIONS / BIGRAMS (MY TEXT) ================")
    print("\n--- Top bigrams by frequency ---")
    for (w1, w2), cnt in bigram_counts.most_common(top_n):
        print(f"{w1} {w2}: {cnt}")

    return bigram_counts

def compute_expected_counts(df: pd.DataFrame) -> pd.DataFrame:
    df["A1"] = df["O11"] + df["O12"]
    df["A2"] = df["O21"] + df["O22"]
    df["B1"] = df["O11"] + df["O21"]
    df["B2"] = df["O12"] + df["O22"]
    df["Z"] = df["A1"] + df["A2"]

    df["E11"] = (df["A1"] * df["B1"]) / df["Z"]
    df["E12"] = (df["A1"] * df["B2"]) / df["Z"]
    df["E21"] = (df["A2"] * df["B1"]) / df["Z"]
    df["E22"] = (df["A2"] * df["B2"]) / df["Z"]
    return df


def log_likelihood_g2(o, e) -> float:
    if o <= 0 or e <= 0:
        return 0.0
    return 2.0 * o * math.log(o / e)


def add_association_scores(df: pd.DataFrame) -> pd.DataFrame:
    numerator = (df["O11"] * df["O22"] - df["O12"] * df["O21"]).abs()
    yates = (numerator - (df["Z"] / 2.0)).clip(lower=0)
    denom = (df["A1"] * df["A2"] * df["B1"] * df["B2"]).replace(0, pd.NA)
    df["chisq"] = (df["Z"] * (yates ** 2) / denom).fillna(0)

    df["loglik"] = (
        df.apply(lambda r: log_likelihood_g2(r["O11"], r["E11"]), axis=1)
        + df.apply(lambda r: log_likelihood_g2(r["O12"], r["E12"]), axis=1)
        + df.apply(lambda r: log_likelihood_g2(r["O21"], r["E21"]), axis=1)
        + df.apply(lambda r: log_likelihood_g2(r["O22"], r["E22"]), axis=1)
    )
    return df


def analyze_brown_bigrams(path: str, top_n: int = 20):
    print("\n================ BROWN BIGRAMS (DATASET) ================")
    print("Reading:", path)

    df = pd.read_csv(path, sep=r"\s+", engine="python")

    for col in ["O11", "O12", "O21", "O22"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df = compute_expected_counts(df)
    df = add_association_scores(df)

    df["bigram"] = df["word1"].astype(str) + " " + df["word2"].astype(str)

    print("\n--- Top bigrams by Chi-square ---")
    top_chi = df.sort_values("chisq", ascending=False).head(top_n)
    for _, r in top_chi.iterrows():
        print(f"{r['bigram']:<25} chisq={r['chisq']:.3f}  O11={r['O11']}")

    print("\n--- Top bigrams by Log-likelihood (G^2) ---")
    top_ll = df.sort_values("loglik", ascending=False).head(top_n)
    for _, r in top_ll.iterrows():
        print(f"{r['bigram']:<25} loglik={r['loglik']:.3f}  O11={r['O11']}")

    out_csv = "brown_bigrams_scored_top.csv"
    df.sort_values("loglik", ascending=False).head(200).to_csv(out_csv, index=False)
    print(f"\nSaved top-scored bigrams to: {out_csv}")


def main():
    tee = Tee("output_lab3.txt")
    sys.stdout = tee

    try:
        nlp = spacy.load("en_core_web_sm")

        my_text = (
            "Customer value proposition has become one of the most widely used terms in business markets. "
            "Our research shows that many value propositions make claims without evidence. "
            "The supplier offered a price concession to win the business, leaving money on the table."
        )

        pos_tagging_demo(nlp, my_text)

        bigrams_from_text(nlp, my_text)

        data_path = Path("brown_bigrams.tbl.txt")
        if not data_path.exists():
            print("\nERROR: brown_bigrams.tbl.txt not found in the project folder.")
            print("Copy the file next to lab3_main.py and run again.")
            return

        analyze_brown_bigrams(str(data_path), top_n=20)

        print("\nDONE. Output saved to output_lab3.txt")

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()

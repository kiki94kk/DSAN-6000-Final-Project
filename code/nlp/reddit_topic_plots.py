#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate topic visualizations from LDA outputs.

Directory structure:

    code/
        reddit_topic_plots.py

    nlp/
        topic_term/
            part-*.csv          # columns: topic, term, weight
        topic_subreddit/
            part-*.csv          # columns: subreddit, avg(t0), avg(t1), ...

Outputs → nlp/plots/
"""

import os
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud


# ============================================================
# 1. Paths (adapted to your folders)
# ============================================================

BASE = "data/csv/milestone2-nlp"

TERMS_GLOB = os.path.join(BASE, "topic_term", "part-*.csv")
SUBR_TOPIC_GLOB = os.path.join(BASE, "topic_subreddit", "part-*.csv")
PLOT_DIR = os.path.join(BASE, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 2. Load topic-term weights
# ============================================================

terms_files = sorted(glob.glob(TERMS_GLOB))
if not terms_files:
    raise RuntimeError(f"No topic-term CSV files found under: {TERMS_GLOB}")

print(f"Loading topic-term weights from {len(terms_files)} file(s)...")
topic_terms = pd.concat([pd.read_csv(f) for f in terms_files], ignore_index=True)

# Ensure correct dtypes
if topic_terms["topic"].dtype != int and not pd.api.types.is_integer_dtype(topic_terms["topic"]):
    topic_terms["topic"] = topic_terms["topic"].astype(int)

topics = sorted(topic_terms["topic"].unique().tolist())


# ============================================================
# 3. Load subreddit-topic distribution
# ============================================================

subr_files = sorted(glob.glob(SUBR_TOPIC_GLOB))
if not subr_files:
    raise RuntimeError(f"No subreddit-topic CSV files found under: {SUBR_TOPIC_GLOB}")

print(f"Loading subreddit-topic distributions from {len(subr_files)} file(s)...")
subr_topic = pd.concat([pd.read_csv(f) for f in subr_files], ignore_index=True)

if "subreddit" not in subr_topic.columns:
    raise RuntimeError("subreddit-topic CSV must contain a 'subreddit' column.")

# All non-subreddit columns are assumed to be topic probability columns
topic_prob_cols = [c for c in subr_topic.columns if c != "subreddit"]
if not topic_prob_cols:
    raise RuntimeError("No topic probability columns found in subreddit-topic CSV.")


# ============================================================
# A. Per-topic top words bar charts
# ============================================================

print("Creating per-topic top-terms bar charts...")

max_terms = 12  # top N words per topic

for t in topics:
    df_t = (
        topic_terms[topic_terms["topic"] == t]
        .sort_values("weight", ascending=False)
        .head(max_terms)
    )

    if df_t.empty:
        continue

    # Reverse order for nicer horizontal bar plot (largest at top)
    df_t = df_t.iloc[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(df_t["term"], df_t["weight"])
    plt.xlabel("Weight")
    plt.ylabel("Term")
    plt.title(f"Topic {t}: top {len(df_t)} terms")
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"nlp_topic{t}_top_terms.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


# ============================================================
# B. Per-topic word clouds
# ============================================================

print("Creating per-topic word clouds...")

for t in topics:
    df_t = topic_terms[topic_terms["topic"] == t]
    if df_t.empty:
        continue

    freq_dict = dict(zip(df_t["term"], df_t["weight"]))

    wc = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        colormap="tab20",
        max_words=200
    ).generate_from_frequencies(freq_dict)

    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Topic {t} word cloud")
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"nlp_topic{t}_wordcloud.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


# ============================================================
# C. Subreddit × Topic heatmap
# ============================================================

print("Creating subreddit-topic heatmap...")

# To avoid too many rows, keep top N subreddits by total topic mass
subr_topic["total_mass"] = subr_topic[topic_prob_cols].sum(axis=1)
subr_topic_top = (
    subr_topic
    .sort_values("total_mass", ascending=False)
    .head(25)  # adjust if you want more or fewer subreddits
)

heat_data = subr_topic_top[topic_prob_cols].values

plt.figure(figsize=(10, 8))
im = plt.imshow(heat_data, aspect="auto")
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.xlabel("Topic")
plt.ylabel("Subreddit")

# x-axis labels: try to parse "avg(t0)" style; otherwise use column name
x_labels = []
for col in topic_prob_cols:
    if "(" in col and ")" in col:
        inner = col.split("(", 1)[1].split(")", 1)[0]
        x_labels.append(inner)
    else:
        x_labels.append(col)

plt.xticks(range(len(topic_prob_cols)), x_labels, rotation=45, ha="right")
plt.yticks(range(len(subr_topic_top)), subr_topic_top["subreddit"])

plt.title("Subreddit vs topic distribution (average probabilities)")
plt.tight_layout()
heat_path = os.path.join(PLOT_DIR, "nlp_subreddit_topic_heatmap.png")
plt.savefig(heat_path)
plt.close()
print(f"Saved {heat_path}")


print(f"All topic visualizations saved to {PLOT_DIR}")
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create NLP visualizations from sentiment CSVs.

Inputs:
  data/csv/milestone2-nlp/sentiment_subreddit/nlp_sentiment_subreddit.csv
  data/csv/milestone2-nlp/docs/part-*.csv

Outputs (in data/plots/):
  nlp_sentiment_trends.png
  nlp_sentiment_distribution.png
  nlp_sentiment_vs_engagement.png
  nlp_sentiment_by_subreddit.png
  nlp_topic_evolution.png
  nlp_topic_wordcloud.png
"""

import os
import glob
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")    
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths based on YOUR directory structure
# ============================================================

BASE = BASE = "data/csv/milestone2-nlp"

SUB_FILE = os.path.join(BASE, "sentiment_subreddit", "nlp_sentiment_subreddit.csv")
DOC_GLOB = os.path.join(BASE, "docs", "part-*.csv")
PLOT_DIR = os.path.join(BASE, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 2. Load subreddit-time sentiment
# ============================================================

print("Loading subreddit sentiment CSV:", SUB_FILE)
sent_week = pd.read_csv(SUB_FILE)
sent_week["week"] = pd.to_datetime(sent_week["week"])


# ============================================================
# 3. Load doc-level sentiment files
# ============================================================

doc_files = sorted(glob.glob(DOC_GLOB))
if not doc_files:
    raise RuntimeError(f"No part CSV files found under: {DOC_GLOB}")

print(f"Loading {len(doc_files)} document part files ...")
docs = pd.concat([pd.read_csv(f) for f in doc_files], ignore_index=True)


# ============================================================
# A. Sentiment trend over time (top subreddits)
# ============================================================

print("Creating nlp_sentiment_trends.png ...")

sub_counts = sent_week.groupby("subreddit")["n_docs"].sum().sort_values(ascending=False)
top_subs = sub_counts.head(6).index.tolist()

plt.figure(figsize=(10, 6))
for sub in top_subs:
    tmp = sent_week[sent_week["subreddit"] == sub].sort_values("week")
    plt.plot(tmp["week"], tmp["mean_sentiment"], marker=".", label=sub)

plt.axhline(0.0, linestyle="--", linewidth=1)
plt.xlabel("Week")
plt.ylabel("Mean sentiment")
plt.title("Weekly sentiment trends (top subreddits)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_sentiment_trends.png"))
plt.close()


# ============================================================
# B. Sentiment distribution (doc sample)
# ============================================================

print("Creating nlp_sentiment_distribution.png ...")

plt.figure(figsize=(8, 5))
docs["sentiment"].hist(bins=50)
plt.xlabel("Sentiment score")
plt.ylabel("Frequency")
plt.title("Sentiment distribution (sampled documents)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_sentiment_distribution.png"))
plt.close()


# ============================================================
# C. Sentiment vs engagement correlation
# ============================================================

print("Creating nlp_sentiment_vs_engagement.png ...")

docs_plot = docs.copy()
docs_plot["engagement"] = docs_plot["engagement"].clip(lower=0)
docs_plot["engagement_log1p"] = docs_plot["engagement"].apply(lambda x: math.log1p(x))

plt.figure(figsize=(8, 6))
plt.scatter(
    docs_plot["sentiment"],
    docs_plot["engagement_log1p"],
    s=5,
    alpha=0.3
)
plt.xlabel("Sentiment")
plt.ylabel("log(1 + engagement)")
plt.title("Sentiment vs. engagement")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_sentiment_vs_engagement.png"))
plt.close()


# ============================================================
# D. Language patterns across subreddits (topic bar chart)
# ============================================================

print("Creating nlp_sentiment_by_subreddit.png ...")

sub_mean = (
    sent_week
    .groupby("subreddit")
    .agg(
        mean_sent=("mean_sentiment", "mean"),
        total_docs=("n_docs", "sum")
    )
    .reset_index()
    .sort_values("total_docs", ascending=False)
    .head(15)
)

plt.figure(figsize=(10, 6))
plt.barh(sub_mean["subreddit"], sub_mean["mean_sent"])
plt.axvline(0.0, linestyle="--", linewidth=1)
plt.xlabel("Mean sentiment")
plt.ylabel("Subreddit")
plt.title("Average sentiment by subreddit (top by volume)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_sentiment_by_subreddit.png"))
plt.close()


# ============================================================
# E. Topic evolution over time (subreddit = topic)
# ============================================================

print("Creating nlp_topic_evolution.png ...")

plt.figure(figsize=(10, 6))
for sub in top_subs:
    tmp = sent_week[sent_week["subreddit"] == sub].sort_values("week")
    plt.plot(tmp["week"], tmp["n_docs"], marker=".", label=sub)

plt.xlabel("Week")
plt.ylabel("Document count (posts + comments)")
plt.title("Topic evolution over time (subreddits as topics)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_topic_evolution.png"))
plt.close()


# ============================================================
# F. Topic word cloud (subreddit = topic)
# ============================================================

print("Creating nlp_topic_wordcloud.png ...")

from wordcloud import WordCloud

sub_freq = (
    sent_week
    .groupby("subreddit")
    .agg(total_docs=("n_docs", "sum"))
    .reset_index()
)

freq_dict = dict(zip(sub_freq["subreddit"], sub_freq["total_docs"]))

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
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "nlp_topic_wordcloud.png"))
plt.close()


print(f"All NLP visualizations saved to {PLOT_DIR}")
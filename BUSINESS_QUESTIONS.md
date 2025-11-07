# Business Questions and Technical Approaches

# Political Reddit — Business/Policy Research Questions

Below are **10** researchable questions tailored to a politics-focused Reddit dataset (posts and comments).  
Each item includes an analysis type, a technical approach designed for **Spark** (SQL/DataFrame/MLlib), and the expected outcome.

---

## Q1. Can topic momentum predict next-week attention (for example, stock price and other social factors)?
**Analysis Type:** NLP + Time Series + ML
**Technical Approach:**  
- Create weekly features per topic (keywords or LDA): counts, sentiment, domain authority.  
- Predict next-week `post_count` or `comment_count` using Spark ML with rolling validation.  
- Match the posts time to the stock price time series to see correlation.
  - Time seties model choice:
    - ARIMA
    - Prophet --> Traditional above
    - LSTM
    - TCN
    - MTCN
    - Mamba-SSM --> Deep Learning above
- Report feature importance and error metrics.  
**Expected Outcome:** One-week-ahead attention forecasts for resource allocation and content planning.

---

## Q2. How polarized are left- and right-leaning communities?
**Analysis Type:** NLP + Comparative Metrics  
**Technical Approach:**  
- Label subreddits as left vs. right using a curated list --> we need to think about how to label them efficiently.  
- Score `body/title` with sentiment (e.g., FinBERT --> scaled from 0 to 1) and summarize external link domains.  
- Compare sentiment means and variances; compute cross-community author overlap and Jaccard overlap of domains.  
**Expected Outcome:** Quantified polarization across text and sources to inform moderation and messaging strategy.

---

## Q3. How fast and how deep do low-credibility links spread?
**Analysis Type:** ML
**Technical Approach:**  
- Tag posts with low-credibility domains; reconstruct threads via `link_id/parent_id`.  
- Compute depth, time-to-50-comments, and first-hour volume; compare with high credibility controls.  
- Estimate diffusion half-life using window functions.  
**Expected Outcome:** Diffusion fingerprints for risky content, with actionable early-response windows.

---

## Q4. Do new rules or bans reduce toxic content?
**Analysis Type:** EDA
**Technical Approach:**  
- Compile policy effective dates per subreddit.  
- Measure `toxicity` (lexicon or model) and volume before vs. after; create matched controls.  
- Estimate differences-in-differences with robustness checks for window size and weighting.  
**Expected Outcome:** Causal evidence on rule effectiveness and its duration to support policy iteration.

---

## Q5. What posting times yield the strongest engagement?
**Analysis Type:** EDA + Scheduling  
**Technical Approach:**  
- Extract hour, day of week, and month from `created_utc`.  
- `groupBy(subreddit, hour, dow)` to compute `avg_score` and `avg_num_comments`; produce heatmaps.  
- Rank top-K time slots per subreddit.  
**Expected Outcome:** Practical posting calendars per community to maximize reach and interaction.

---

## Q6. How do activity levels change around major political events?
**Analysis Type:** EDA + Event Study  
**Technical Approach:**  
- Build event windows using `created_utc` (e.g., T−7 … T+7 days).  
- Aggregate `post_count`, `comment_count`, `avg_score` by `subreddit` and relative day.  
- Compare pre vs. post means and compute lift with bootstrapped CIs; visualize time profiles.  
**Expected Outcome:** Identify the most event-sensitive subreddits and peak lags to guide monitoring and content timing.

---

## Q7. Are there coordinated or bot-like accounts?
**Analysis Type:** ML + Anomaly detection  
**Technical Approach:**  
- For each author compute entropy of subreddit mix, burstiness, repeated-link rate, and crosspost synchronization.  
- Use Isolation Forest or LOF to flag anomalies; validate links to low-credibility domains.  
**Expected Outcome:** Ranked list of suspicious accounts with interpretable features for trust and safety review.

---

## Q8. What is the immediate sentiment impact of major policy releases?
**Analysis Type:** EDA + NLP
**Technical Approach:**  
- Build minute/hour bins around release times; aggregate comment sentiment and volume in political subreddits.  
- Compare to same-time-of-day baselines; estimate abnormal sentiment and abnormal volume.  
**Expected Outcome:** Shock magnitude and decay curves by policy type and party to inform communications response.

---

## Q9. Which subreddits pose higher brand-safety risk?
**Analysis Type:** EDA
**Technical Approach:**  
- Define a composite index from `toxicity`, low-credibility share, sensitive-term density, and enforcement history.  
- Compute rolling scores per subreddit and visualize trends.  
**Expected Outcome:** A ranked risk list and thresholds for ad allow/avoid decisions and partner guidance.

---

## Q10. Does sentiment on reddit effectly reflect the business VIX Score?
**Analysis Type:** ML + Time series
**Technical Approach:**  
- Use FinBERT to compute daily sentiment scores from posts and comments in political subreddits.
- Align daily sentiment scores with daily VIX scores.
- Conduct correlation analysis and build regression models to assess predictive power.
**Expected Outcome:** Evidence of post-policy migration patterns and identification of “landing” communities.

---

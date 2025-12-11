# Milestone 1: Exploratory Data Analysis

**Due:** Week 3
**Git Tag:** `v0.1-eda`

## Deliverables

### 1. Code (`code/eda/` directory)

For the code section, please view the code folder in the main branch.

### 2. EDA Summarization:
#### a. Data set overview and statistical findings:

![quality](data/plots/eda_quality.png)

| data_type   | total_rows | size_gb | date_range_start | date_range_end |
|-------------|-----------:|--------:|------------------|----------------|
| comments    | 28,174,686 |   15.20 | 2023-06-01       | 2024-07-31     |
| submissions | 1,000,805  |    0.87 | 2023-06-01       | 2024-07-31     |

The comments numbers are extensively more than submissions. However, this is a common senario, since answers are always more than the questions. Thus, from the sentiment analysis perspective, we are going to focus more on comments, which will provide us a more and sufficient dataset for ML traning.

##### a.1: Activity by hour
| hour |  comments | submissions |   total |
|----:|----------:|------------:|--------:|
| 0   | 1,356,021 |       42,442| 1,398,463|
| 1   | 1,340,549 |       40,995| 1,381,544|
| 2   | 1,255,832 |       38,144| 1,293,976|
| 3   | 1,104,328 |       34,470| 1,138,798|
| 4   |   936,507 |       30,139|   966,646|
| 5   |   782,887 |       27,734|   810,621|
| 6   |   662,448 |       25,608|   688,056|
| 7   |   574,779 |       24,360|   599,139|
| 8   |   526,399 |       24,086|   550,485|
| 9   |   526,510 |       25,520|   552,030|
| 10  |   606,690 |       28,571|   635,261|
| 11  |   781,133 |       34,286|   815,419|
| 12  | 1,006,749 |       41,349| 1,048,098|
| 13  | 1,249,845 |       49,129| 1,298,974|
| 14  | 1,431,467 |       53,255| 1,484,722|
| 15  | 1,535,589 |       56,795| 1,592,384|
| 16  | 1,589,739 |       57,318| 1,647,057|
| 17  | 1,616,513 |       57,413| 1,673,926|
| 18  | 1,640,552 |       56,101| 1,696,653|
| 19  | 1,604,229 |       54,386| 1,658,615|
| 20  | 1,577,432 |       54,026| 1,631,458|
| 21  | 1,546,572 |       51,413| 1,597,985|
| 22  | 1,479,230 |       48,389| 1,527,619|
| 23  | 1,442,686 |       44,876| 1,487,562|

A Clean and consistent hourly time series data will also allowing us to do more temporal analysis.

##### a.2: Completeness Checks
| data_type   | total_rows | null_text | null_author | date_start | date_end   |
|-------------|-----------:|----------:|------------:|------------|------------|
| comments    | 28,174,686 |         0 |           0 | 2023-06-01 | 2024-07-31 |
| submissions | 1,000,805  |         0 |           0 | 2023-06-01 | 2024-07-31 |

Clean data without numerous about of nulls in the dataset, which is a good indicator for further data analysis.

#### b. Summary
**Summary:** The dataset covers 2023-06-01 to 2024-07-31 with 29.18M total records (comments ≈ 96.6% of rows) and ~16.07 GB on disk; completeness is excellent with zero nulls in `text` and `author` for both comments and submissions. Hourly activity shows a clear diurnal pattern in UTC: a trough around 04:00 (≈0.97M total) rises steadily through midday and peaks at 18:00 (≈1.70M), a peak-to-trough ratio of ~1.76, consistent with evening engagement being highest; these patterns can guide job scheduling, rate-limit planning, and time-of-day analyses for downstream political content studies.

#### c. In-detial EDA analysis

- Temproal
![Engagement by hour (UTC)](data/plots/eda_hourly_patterns.png)
From this plot, we are able to see a clear and clean engagement by hour plot, which indicating the most concentrated time for comments and submissions. The comments and submission number usually reaches the peak from 5PM to 2 AM, and this is consistant with people's working/studying life. 

![engagement](data/plots/eda_temporal_patterns.png)
Monthly activity is fairly stable between roughly 1.7–2.2M rows from mid-2023 through June-2024, with small oscillations, then it jumps to about 3.6M in July-2024—a ~70–110% lift over recent months.

Given our politics-focused filter, that surge almost certainly reflects July-2024’s extraordinary U.S. political news cycle: the June-27 presidential debate spillover, the July-13 assassination attempt on Donald Trump, the Republican National Convention (July 15–18), and the July-21 announcement that President Biden would not seek re-election, which a sequence of high-salience events that concentrated discussion and drove atypically high posting and commenting.

- Correlation heatmap
![Correlation_heatmap](data/plots/eda_correlations_heatmap.png)
The correlation heatmap shows that volume metrics move together: num_comments and total_rows are perfectly aligned (1.00 by construction), and both have strong positive correlations with num_submissions (0.78) and with avg_num_comments_per_post and avg_submission_score (≈0.72), indicating that subreddits with more activity also tend to see more comments per post and higher submission scores. By contrast, avg_comment_score relates only weakly to overall volume (num_comments 0.38, total_rows 0.38) and moderately to num_submissions (0.51) and avg_submission_score (0.57), suggesting that comment scoring dynamics are less tied to scale than submission scoring. Overall, engagement and quality at the submission level rise with activity, while comment scores are more idiosyncratic; analysts should expect multicollinearity among the volume features and consider dimensionality reduction or careful feature selection in downstream models.

- Score distribution
![score_dist](data/plots/eda_score_distribution.png)
Most activity sits in very low score bins, with a dominant spike just above zero for comments, indicating that the majority of comments receive minimal upvotes or are quickly neutralized; submissions are far fewer but show a thicker right tail than comments within the same clip window. Counts taper smoothly as scores rise, and the bars at 50 reflect clipping of extreme outliers rather than a true modal value. Overall, the plot highlights a highly skewed distribution where low-engagement content is the norm while high-scoring items are rare but present, especially among submissions.

- Top comments by score
![score_C](data/plots/eda_top_comments_by_score.png)
The ranking shows a steep head and a long tail: the single highest-scoring comment exceeds 31k, then drops quickly to the 22–20k range and declines gradually toward ≈14k by rank 50. This pattern suggests a few viral comments capture disproportionate attention, while the rest, though still exceptional, receive progressively less engagement.

- Top submissions by score
![submission](data/plots/eda_top_submissions_by_score.png)
Submissions peak much higher than comments, with the top entry near 89k, the next around 77k, then a smooth decay into the 60–40k band by ranks 10–50. The broader and higher plateau compared with comments indicates that highly ranked posts attract sustained voting over longer horizons, consistent with front-page exposure and cross-subreddit visibility.

#### d. EDA Questions
Actually, from the most EDA we've been made, we already git an answer for the questions below, and I will answer according to the questions in the next few tasks.

1. For time series analysis in VIX score prediction, which data should we use to train the model? Submission or Comments?

2. For Stock-Related issues, what does this dataset allowing us to do? Predict the stock price, or predict the risk?

3. What else dataset can we implement to enhance this dataset for more predictions. For example, in temperal analysis, if we want to use ARIMAX or VARX, what will be the X?

#### e. Unexpected Observation
We did not expect the huge difference between the submission and comments.


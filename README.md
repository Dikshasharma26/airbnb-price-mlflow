# Assignment #1 — ROI & Practical Social Media Analytics (20%)

**Goal:** Analyze a multi-channel social media campaign using a realistic campaign dataset. Compute ROI in multiple ways, diagnose what drives conversions/revenue, and recommend how to allocate budget.

**Covers:** LO-1 to LO-4 (Lectures 1–4). **Presentation:** Week 5.

---

## The scenario

NorthStar Coffee, a Canadian direct-to-consumer (DTC) coffee brand, ran paid activity on six channels for 180 days. The CMO wants to know **where next month's budget should go**.

The export is the raw one, straight out of the ad platforms — and **three things went wrong during those 180 days that nobody has told you about.** Part of your job is to find them.

### Your data

| File | Contents |
|---|---|
| `campaign_data.csv` | one row per channel per day: `date, channel, impressions, clicks, likes, shares, comments, conversions, cost, revenue` |
| `channel_profiles.csv` | one row per channel: post counts, fan posts, mentions, followers, following, listed — the inputs for SME, SMI and SMP |

### Business assumptions — use these exact numbers

- **Gross margin = 62%.** Revenue is not profit. A channel returning $1.30 of revenue per $1 spent is *losing money*.
- All figures are CAD.

> **Note on the data:** some columns need type conversion before they are usable. `-1` in an engagement column is not a value — it is the ad platform's API error code for "could not retrieve". Treating it as a number is the commonest way to corrupt an engagement average.

---

## What to submit

- **Report (PDF, 5–7 pages, or an equivalent Markdown file)** with figures/tables — **and the Key Findings Table below, filled in.**
- **Jupyter Notebook** with code and brief commentary.
- If you used your own data: include a **data dictionary** (1–2 paragraphs).

---

## Key Findings Table — required, put this in your report

Fill every cell. This is how your numbers are checked, and it is the first thing that will be looked at.

| # | Finding | Your answer |
|---|---|---|
| 1 | Rows before cleaning → after cleaning | |
| 2 | Duplicate rows removed | |
| 3 | Rows with impossible values (and what made them impossible) | |
| 4 | Total cost / total revenue (CAD) | |
| 5 | Overall ROI on **revenue** (%) | |
| 6 | Overall ROI on **gross profit** (%) | |
| 7 | Best channel by revenue ROI / worst channel by revenue ROI | |
| 8 | How many of the 6 channels **lose money on gross profit** (your Task 2 table: all cleaned rows, before removing bot or outage days) | |
| 9 | Channel with the highest engagement per dollar | |
| 10 | Channel with the highest SMP followers-to-following ratio | |
| 11 | Channel with the **lowest** followers-to-following ratio, and its follower growth % | |
| 12 | **Bot-traffic channel** and roughly when it starts | |
| 13 | **Tracking-outage channel**, when it starts, and your estimate of the revenue it hid | |
| 14 | **Promotion** start date | |
| 15 | Channel you recommend **increasing** / **decreasing** | |
| 16 | How many channels are still profitable if gross margin were **45%** instead of 62% | |

---

## Suggested Report Structure (5–7 pages)

Clear and concise, aimed at a technical but non-specialist audience (e.g., a marketing manager).

1. **Introduction** – Dataset description and objectives.
2. **Data Preparation** – Cleaning steps, type conversions, rate features (CTR, CPC, CR), outlier handling.
3. **ROI Analysis** – Traditional, gross-profit, engagement-based and attribution ROI; the SME/SMI/SMP value metrics; charts and interpretation.
4. **Diagnostic: what went wrong during the campaign** – the three findings, your evidence for each, and what each one does to your ROI table.
5. **Descriptive & Diagnostic** – Key stats, correlation, discussion of drivers.
6. **Prescriptive Recommendation** – Suggested budget allocation with justification, plus a sensitivity check.
7. **Infrastructure, Monitoring & Ethics** – Tools/workflow, one monitoring signal, one ethical/privacy risk and mitigation.
8. **Conclusion** – Key findings and recommendations in plain language.

---

## Tasks

### 1) Data Cleaning and Preparation

- Consider whether **any columns need type conversion** (e.g., converting a `date` column to datetime, or ensuring numeric fields are truly numeric). Check the channel names too.
- Handle **duplicate rows** and **physically impossible rows** (can clicks exceed impressions?). Report how many of each you removed.
- Decide what to do with **missing engagement values** and with `-1`. **Justify your choice** — and say what the alternative would have changed.
- Create **rate-based features** (choose at least two):
  - Click-Through Rate (CTR) = clicks / impressions
  - Cost Per Click (CPC) = cost / clicks
  - Conversion Rate (CR) = conversions / clicks
- Check for **outliers** (boxplots or z-scores). Briefly justify whether you remove, winsorize, or keep them.

### 2) ROI Analysis

- Compute ROI **four** ways:
  - **Traditional ROI:** (Revenue − Cost) / Cost × 100%
  - **Gross-profit ROI:** same formula, but the gain is Revenue × 0.62. **This is the number the CFO cares about.**
  - **Engagement-based ROI:** use `engagement = likes + 2×shares + 3×comments`, then engagement / cost per channel.
  - **Channel Attribution ROI:** set reasonable weights per channel and estimate ROI under this weighting. Explain your weights.
- **Value metrics (Lecture 2)** — from `channel_profiles.csv`, per channel:

  | Metric | Type | Formula |
  |---|---|---|
  | Reply % | SME | `brand_replies / (brand_posts + brand_replies + brand_reposts) × 100` |
  | User mentions per post | SME | `user_mentions_total / brand_posts` |
  | Fan-to-brand content ratio | SME | `fan_posts / brand_posts` |
  | Favorited proportion | SMI | `posts_favorited / brand_posts` |
  | Brand mentions per fan post | SMI | `brand_mentions_total / fan_posts` |
  | Follower growth % | SMP | `followers_end / followers_start − 1` |
  | Followers-to-following ratio | SMP | `followers_end / following` |
  | Listed per 1,000 followers | SMP | `listed / followers_end × 1000` |

- Visualize ROI by channel (bar chart) and trend over time (line chart).
- **Discuss:** your revenue ranking, your gross-profit ranking, your engagement ranking and your influence ranking will **not** agree. Using the V2F / V2C categories from Lecture 2, say which of these is tangible value to the firm and which is not — and which one you put in front of the CFO.

### 3) Descriptive & Diagnostic Analytics

Lecture 3 separates **descriptive** (what happened) from **diagnostic** (why). This task is both.

- Descriptive summaries (by channel and overall) for **impressions, clicks, conversions, cost, revenue**.
- Correlation matrix **using numeric columns only**. Note which engagement columns move together and what that means for interpreting them.
- **Find the three things that went wrong.** None of them are labelled:
  - **(a) A channel receiving bot traffic.** A click farm sends clicks and likes but never buys. Look for a channel whose **CTR jumps while its conversion rate collapses**. Either signal alone is weak; together they are hard to explain any other way.
  - **(b) A channel whose conversion tracking broke.** It keeps spending but records **zero conversions and zero revenue for a long run of days**. Estimate the revenue that was earned but never recorded, and state your method.
  - **(c) A company-wide promotion.** For about two weeks, **revenue and conversions rise on every channel at once** without a matching rise in spend.
- For each: give your **evidence** (a chart or a number, not a hunch) and say what it does to the ROI you computed in Task 2. **One of them means a channel in your ROI table is being judged unfairly — say which, and by how much.**

### 4) Predictive Analytics — **BONUS (up to +5 marks)**

*This uses techniques covered after Lecture 4, so it is optional this time and marked as bonus.*

- Build a simple model to predict conversions (LinearRegression or a tree-based regressor).
- Use a **time-based** split (train on the earlier days), not a random one, and say why.
- Evaluate with MAE or R². **Do not use `revenue` as a predictor** — revenue is conversions × order value, so including it leaks the answer.

### 5) Prescriptive Recommendation

- Recommend **how to allocate next month's budget across channels**, ranking by **gross-profit ROI computed on data that excludes the bot-traffic days and the tracking-outage days**.
- Show a short table with your proposed allocation in dollars, adding up to the total spend of the **last 30 days** in the data.
- The data shows **diminishing returns** — revenue per dollar falls as daily spend rises. Show this for one channel and say what it means for the *size* of your increase. "Increase channel X" is not a recommendation; "increase X by 20%, because past that revenue per dollar falls below Y" is.
- **Name the channel whose raw numbers say "cut" but which you would keep**, and quantify what cutting it would have cost.
- **Sensitivity:** re-run your recommendation with a 45% gross margin and with the promotion period excluded. Does it still hold? Say so plainly either way.

### 6) Infrastructure & Monitoring (Short Discussion)

- In 1–2 paragraphs, outline what **tools/data flows** you would set up to run this weekly: ingestion (APIs), storage, notebooks/jobs, BI dashboard.
- Lecture 4 separates **social monitoring** from **social listening**. You found the tracking outage by eye, weeks after the revenue was gone. **Describe one automated check that would have caught it within a day** — what it measures, what threshold fires the alert, and what happens when it does: does the pipeline stop or continue, and who is told?

### 7) Ethics/Privacy

- Identify **one ethical or privacy risk** relevant to your data and propose **one mitigation**. Canadian context (PIPEDA) earns credit.

---

## Justify your choices

Several tasks above have more than one defensible answer. **You are marked on the reasoning, not on matching a model answer.** For each judgement call — missing values, outliers, the outage days, the bot days, your attribution weights — state in your report:

1. what you chose,
2. what you rejected,
3. **a number showing how much the choice mattered**, and
4. what your choice costs you.

A statement with a number in it is worth roughly double one without. "I winsorized the outliers because they looked wrong" is weak. "I winsorized at the 99th percentile because the top 1% of days were single-day spikes, not sustained performance — keeping them raised one channel's CPC by 14% and dropped it a place in my ranking; winsorizing changed overall ROI by only 0.3 points" is strong. *(The numbers in this example are made up — do not look for them in the data.)*

---

## Marking (20% of course)

- ROI analysis & visualizations – **20%**
- Descriptive/diagnostic analysis (including the three findings) – **20%**
- Predictive model & evaluation → **reallocated: 10% data preparation + 10% justification of your choices** (Task 4 is bonus)
- Prescriptive recommendation – **15%**
- Report quality, presentation & discussion – **25%**
- Bonus: predictive model – **up to +5%**

**The Key Findings Table is checked first.** Correct numbers you cannot explain in the presentation score less than wrong numbers you can reason about.

---

## Presentation

You will present for about 10 minutes. **No slides needed** — talk through your report and answer questions. Expect to be asked:

- Show me where you found the bot traffic. What made you sure it was not a real spike in interest?
- A channel loses money in your raw gross-profit numbers. Is that really a channel you would cut?
- Explain the gap between your revenue ROI and your gross-profit ROI to a marketing manager.
- One channel grew followers fastest and has the lowest followers-to-following ratio. Is it popular?
- If gross margin were 45% instead of 62%, how many channels would still be profitable?

---

## Getting started

- Use the **starter notebook**: `Assignment1_Starter.ipynb`.
- Ensure `campaign_data.csv` and `channel_profiles.csv` are in the same folder.
- Keep plots simple and readable. Label axes. Use consistent units.
- Save your notebook as `Assignment1_YourName.ipynb` and export your report to PDF / Markdown.

### Using your own dataset instead

Still allowed, with instructor approval **before you start**. It must include `date`, `channel`, `impressions`, `clicks`, `likes`, `shares`, `comments`, `conversions`, `cost`, `revenue`, at least 500 rows, plus follower/post counts for the SME/SMI/SMP section. Note that the Key Findings Table cannot be awarded on your own data, so those marks are reassessed from your report — it has to be correspondingly stronger.

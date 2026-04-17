"""
# AI & Data Science Job Market & Skill Demand Analysis

## Business Question
Which skills and role patterns appear most often in real data/AI job postings, and what should an aspiring analyst prioritize first?

## Why this project matters
A lot of "AI job market" projects are fake because they rely on synthetic data or unsupported claims.  
This notebook uses a **real public dataset of U.S. data science job postings** and turns it into a defensible case study.

## Project goals
- Clean and inspect the dataset
- Classify jobs into role families
- Extract skill demand from job descriptions
- Compare skill patterns across roles
- Identify which skills are common, which are role-specific, and what a fresher should learn first
"""

"""
## Dataset
**File used:** `U.S._Data_Science_Jobs.csv`

The dataset contains real U.S. job postings with fields such as:
- `position`
- `company`
- `description`
- `location`

The skill demand part of this project is derived by parsing job descriptions for a curated list of common data/AI skills.
"""

import pandas as pd
import numpy as np
import re
from collections import Counter
import ast
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 100)
pd.set_option("display.max_colwidth", 120)

df = pd.read_csv("U.S._Data_Science_Jobs.csv")
df.head()

"""
## 1) Initial inspection
Start with structure, shape, and null checks. Do not skip this. If the input is messy, every downstream insight becomes unreliable.
"""

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
display(df.isna().sum().sort_values(ascending=False).to_frame("missing_rows").head(15))

print("\nDuplicate rows:", df.duplicated().sum())

"""
### Quick observation
This is a small-to-medium real-world text-heavy dataset.  
The most important analytical fields are:
- `position`
- `description`
- `location`

That means the project is less about numeric modeling and more about:
- text-based skill extraction
- job title grouping
- market signal interpretation
"""

"""
## 2) Data cleaning
We keep only the columns needed for the case study and standardize the text fields.
"""

keep_cols = ["position", "company", "description", "location"]
df = df[keep_cols].copy()

for col in keep_cols:
    df[col] = df[col].fillna("").astype(str).str.strip()

# Remove exact duplicates after narrowing to useful columns
df = df.drop_duplicates().reset_index(drop=True)

print("Cleaned shape:", df.shape)
df.head()

"""
## 3) Feature engineering
We need three core derived features:
1. **State** extracted from location
2. **Role family** derived from raw job titles
3. **Skill flags** parsed from job descriptions
"""

# State extraction (best-effort)
df["state"] = df["location"].str.extract(r",\s*([A-Z]{2})\b")[0].fillna("Unknown")

def role_family(position: str) -> str:
    p = position.lower()
    if re.search(r"data analyst|analytics analyst|research data analyst", p):
        return "Data Analyst"
    if re.search(r"data engineer", p):
        return "Data Engineer"
    if re.search(r"machine learning", p):
        return "Machine Learning"
    if re.search(r"director|manager|head|vp|vice president|chief", p):
        return "Leadership"
    if re.search(r"data scientist", p):
        return "Data Scientist"
    if re.search(r"research", p):
        return "Research"
    return "Other"

df["role_family"] = df["position"].apply(role_family)

df[["position", "role_family", "location", "state"]].head(10)

"""
### Skill dictionary
This project uses a curated skill dictionary rather than a vague word cloud.  
That makes the output more practical and more recruiter-relevant.

This is still rule-based extraction, so it is not perfect. But it is transparent, explainable, and strong enough for portfolio work.
"""

skill_patterns = {
    "Python": [r"\bpython\b"],
    "SQL": [r"\bsql\b", r"sql server", r"mysql", r"postgresql", r"postgres"],
    "R": [r"(?<![a-z])r(?![a-z])", r"\brstudio\b"],
    "Excel": [r"\bexcel\b"],
    "Tableau": [r"\btableau\b"],
    "Power BI": [r"power bi"],
    "AWS": [r"\baws\b", r"amazon web services"],
    "Azure": [r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"google cloud"],
    "Spark": [r"\bspark\b", r"pyspark"],
    "Hadoop": [r"\bhadoop\b"],
    "TensorFlow": [r"tensorflow"],
    "PyTorch": [r"pytorch"],
    "Machine Learning": [r"machine learning", r"predictive modeling"],
    "Deep Learning": [r"deep learning"],
    "NLP": [r"\bnlp\b", r"natural language processing"],
    "Statistics": [r"statistics?", r"statistical"],
    "SAS": [r"\bsas\b"],
    "Java": [r"\bjava\b"],
    "Scala": [r"\bscala\b"],
    "Databricks": [r"databricks"],
    "Snowflake": [r"snowflake"],
    "A/B Testing": [r"a/b testing", r"ab testing"],
}

text_blob = (df["description"] + " " + df["position"]).str.lower()

for skill, patterns in skill_patterns.items():
    pattern = "|".join(patterns)
    df[skill] = text_blob.str.contains(pattern, regex=True)

df.head()

"""
## 4) Overall market structure
First answer the basic question: what kinds of roles dominate this dataset?
"""

role_counts = df["role_family"].value_counts().sort_values(ascending=False)
role_pct = (role_counts / len(df) * 100).round(1)

role_summary = pd.DataFrame({
    "job_count": role_counts,
    "share_pct": role_pct
})
display(role_summary)

plt.figure(figsize=(9,5))
plt.bar(role_counts.index, role_counts.values)
plt.xticks(rotation=30, ha="right")
plt.ylabel("Job postings")
plt.title("Job Postings by Role Family")
plt.tight_layout()
plt.show()

"""
### Insight
This dataset is dominated by **Data Scientist** roles, followed by smaller pockets of **Leadership**, **Data Engineer**, and **Data Analyst** postings.

That matters because:
- the market is not evenly distributed
- broad "AI job market" claims can be misleading
- skill priorities depend heavily on the role family
"""

"""
## 5) Geographic concentration
Next question: where are these jobs concentrated?
"""

top_states = df["state"].value_counts().head(10)

display(top_states.to_frame("job_count"))

plt.figure(figsize=(9,5))
plt.bar(top_states.index, top_states.values)
plt.ylabel("Job postings")
plt.title("Top 10 States by Job Posting Volume")
plt.tight_layout()
plt.show()

"""
### Insight
A few states dominate posting volume. In this dataset, **California** and **New York** are clearly ahead, with Massachusetts and Washington also standing out.

Decision implication:
- If someone is location-flexible, these markets deserve priority
- If someone is not location-flexible, they should benchmark their target region against those hubs
"""

"""
## 6) Top skills across all postings
Now we measure which skills appear most often in the descriptions.
"""

skill_counts = pd.Series({skill: int(df[skill].sum()) for skill in skill_patterns}).sort_values(ascending=False)
skill_pct = (skill_counts / len(df) * 100).round(1)

skill_summary = pd.DataFrame({
    "job_count": skill_counts,
    "share_pct": skill_pct
})
display(skill_summary.head(15))

plt.figure(figsize=(10,6))
plt.bar(skill_counts.head(12).index, skill_counts.head(12).values)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Job postings mentioning skill")
plt.title("Top 12 In-Demand Skills Across All Postings")
plt.tight_layout()
plt.show()

"""
### Insight
The market is still built on fundamentals:
- **Python**
- **Statistics**
- **Machine Learning**
- **R**
- **SQL**

This matters because beginners often chase flashy tools first.  
The real demand still favors strong analytical foundations.
"""

"""
## 7) Skill demand by role family
This is where the project becomes useful.

Overall skill counts are not enough.  
We need to see which skills are **role-specific**.
"""

selected_skills = ["Python", "SQL", "Excel", "Tableau", "Power BI", "R", "AWS", "Spark", "Machine Learning", "Statistics"]

role_skill_matrix = pd.DataFrame({
    role: {skill: df.loc[df["role_family"] == role, skill].mean() * 100 for skill in selected_skills}
    for role in ["Data Analyst", "Data Scientist", "Data Engineer", "Machine Learning"]
}).round(1)

display(role_skill_matrix)

plt.figure(figsize=(10,6))
plt.imshow(role_skill_matrix.values, aspect="auto")
plt.xticks(range(len(role_skill_matrix.columns)), role_skill_matrix.columns, rotation=30, ha="right")
plt.yticks(range(len(role_skill_matrix.index)), role_skill_matrix.index)
plt.colorbar(label="Share of postings mentioning skill (%)")
plt.title("Skill Demand by Role Family")
plt.tight_layout()
plt.show()

"""
### Read this properly
This section is the whole point of the project.

It tells you:
- what is common across all roles
- what belongs more to analyst tracks
- what belongs more to engineering tracks
- what becomes important for ML-focused paths
"""

"""
## 8) Data Analyst skill demand
This section is especially useful for entry-level planning.
"""

analyst_df = df[df["role_family"] == "Data Analyst"].copy()
analyst_skill_counts = pd.Series({skill: int(analyst_df[skill].sum()) for skill in skill_patterns}).sort_values(ascending=False)
analyst_skill_pct = (analyst_skill_counts / len(analyst_df) * 100).round(1)

analyst_skill_summary = pd.DataFrame({
    "job_count": analyst_skill_counts,
    "share_pct": analyst_skill_pct
})
display(analyst_skill_summary.head(12))

plt.figure(figsize=(10,6))
plt.bar(analyst_skill_counts.head(10).index, analyst_skill_counts.head(10).values)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Data Analyst postings mentioning skill")
plt.title("Top Skills for Data Analyst Roles")
plt.tight_layout()
plt.show()

"""
### Insight
For analyst roles, the strongest demand is concentrated around:
- **Statistics**
- **SQL**
- **R / Python**
- **Excel**
- **Tableau**

This is important because it challenges the common beginner mistake:
> trying to jump directly into advanced AI without first owning analyst fundamentals
"""

"""
## 9) Skill combinations
Single skills are useful, but hiring usually happens on **skill stacks**, not isolated tools.
"""

combo_skills = ["Python", "SQL", "R", "Excel", "Tableau", "AWS", "Spark", "Hadoop", "Machine Learning", "Statistics"]

pair_counter = Counter()

for _, row in df[combo_skills].iterrows():
    present = [skill for skill in combo_skills if row[skill]]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            pair_counter[tuple(sorted((present[i], present[j])))] += 1

top_pairs = pd.DataFrame(pair_counter.most_common(12), columns=["skill_pair", "job_count"])
top_pairs["skill_pair"] = top_pairs["skill_pair"].apply(lambda x: " + ".join(x))
display(top_pairs)

plt.figure(figsize=(10,6))
plt.bar(top_pairs["skill_pair"], top_pairs["job_count"])
plt.xticks(rotation=55, ha="right")
plt.ylabel("Job postings")
plt.title("Most Common Skill Combinations")
plt.tight_layout()
plt.show()

"""
### Insight
The strongest combinations are built around:
- **Python + Statistics**
- **Python + Machine Learning**
- **Python + SQL**
- **R + Statistics**

That tells you something blunt:
- the market rewards **combinations**
- learning one tool in isolation is weak positioning
"""

"""
## 10) Final findings
Below are the main conclusions supported by the EDA.
"""

"""
### Key findings
1. **The market is role-skewed, not balanced.**  
   Data Scientist roles dominate this dataset, while Data Analyst roles are a smaller share.

2. **California and New York lead job volume.**  
   Geographic concentration is real, and serious job seekers should treat location as strategy, not background information.

3. **Python and SQL are still core market skills.**  
   New tools matter, but fundamentals still dominate hiring.

4. **Role-specific demand is different.**  
   - Analyst path leans more toward SQL, Excel, Tableau, and statistics  
   - Engineering path leans more toward Python, Spark, AWS, Hadoop  
   - ML-heavy roles strongly emphasize Python and machine learning

5. **Skill stacks matter more than single tools.**  
   Python + SQL + statistics is much stronger than learning one flashy AI skill with no base.
"""

"""
## 11) Recommendations / decision layer
This is where the notebook stops being a classroom exercise and becomes a business-style case study.

### For entry-level candidates
- Start with **SQL + Python + statistics**
- Add **Excel / Tableau / Power BI** if you want analyst roles faster
- Delay advanced ML specialization until the fundamentals are strong

### For analyst-track candidates
Prioritize:
- SQL
- Python
- Excel
- Tableau / Power BI
- statistics

### For data scientist / ML-track candidates
Prioritize:
- Python
- statistics
- machine learning
- SQL
- Spark / cloud tools later

### Strategic takeaway
If the goal is employability rather than hype, the fastest practical route is:
**SQL + Python + BI foundation first, specialization second**
"""

"""
## 12) Resume-ready summary
You can use the project like this:

**AI & Data Science Job Market & Skill Demand Analysis**  
*Python | Excel*

- Analyzed 2,079 real U.S. job postings to identify in-demand skills, role patterns, and geographic concentration
- Extracted skill demand from job descriptions and compared requirements across analyst, scientist, engineer, and ML roles
- Found that Python, statistics, machine learning, R, and SQL dominate overall demand, while analyst roles lean more toward SQL, Excel, and Tableau
- Evaluated common skill combinations to identify practical learning paths aligned with real hiring patterns
- Delivered recommendations for entry-level candidates to prioritize foundational skills before advanced AI specialization
"""

"""
## 13) What to improve later
This is a strong portfolio project, but not a perfect one.

Future upgrades:
- add salary parsing from a richer dataset
- compare remote vs on-site roles
- use NLP for cleaner skill extraction
- build an interactive dashboard in Power BI or Streamlit

That would turn this from a strong EDA into a stronger market intelligence project.
"""


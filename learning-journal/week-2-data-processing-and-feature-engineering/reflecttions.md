# Week 2 – Learning Reflections

## Data Preprocessing & Feature Engineering

### 1. General Reflection

Week 2 introduced me to Data Preprocessing and Feature Engineering.

One thing that stood out to me is that building a machine learning model involves much more than selecting an algorithm and training it. Understanding, inspecting and preparing the data are equally important parts of the process.

I am beginning to understand why data quality matters and how preprocessing decisions can influence the results of a machine learning model.

### 2. What I Have Learnt

Some of the important concepts I have covered include:

- Identifying and handling missing values.
- Understanding the differences between mean, median and mode imputation.
- Checking duplicates and inconsistent categorical values.
- Understanding features (X) and targets (y).
- Encoding categorical variables using one-hot encoding.
- Splitting datasets into training and testing sets.
- Understanding data leakage.
- Normalisation and standardisation.
- Feature engineering and feature selection.

I am also becoming more familiar with Pandas and Scikit-learn preprocessing tools.

### 3. Challenges I Encountered

One of my biggest difficulties was knowing which method to use when handling missing values.

Although I understood the different methods individually, deciding which one was appropriate for a particular situation required more thought.

I also encountered a `ValueError` while trying to standardise values because my dataset contained categorical text such as `Yes`.

I initially had to understand why a numerical scaling method could not process those values directly. I eventually resolved the issue by applying one-hot encoding using `pd.get_dummies()`.

Another area I needed to clarify was the difference between normalisation and standardisation and when each technique is appropriate.

These experiences helped me realise that understanding the data types and structure of a dataset should come before applying preprocessing operations.

### 4. What I Understand Better Now

I have a better understanding of why preprocessing is necessary and how different techniques solve different data-related problems.

I particularly understand that:

- Missing values require deliberate handling.
- Categorical encoding and numerical scaling serve different purposes.
- Training and testing data must be handled carefully to prevent data leakage.
- Feature engineering can help extract additional useful information from existing data.

I am still developing my practical confidence, but the concepts are becoming clearer.

### 5. Areas I Need to Improve

I want to become more confident in:

- Choosing appropriate imputation strategies independently.
- Identifying outliers and understanding their effects.
- Deciding when normalisation or standardisation is appropriate.
- Understanding feature selection techniques.
- Applying preprocessing in the correct order.
- Working with Scikit-learn pipelines instead of relying entirely on separate preprocessing operations.

### 6. Next Steps

My next focus is to apply these concepts to actual datasets rather than only understanding their definitions.

I want to become comfortable inspecting data, identifying problems, making preprocessing decisions and explaining why I chose a particular approach.

I will also connect these concepts to my Loan Eligibility and Credit Risk Prediction capstone project.

### 7. Personal Takeaway

One important thing I am taking away from this week is that I should not blindly apply machine learning techniques because I have seen them in a tutorial.

I need to understand the data, the problem I am solving and the reason behind each decision.

I am still learning, and there are concepts I need to practise further, but I am gradually building a better foundation in machine learning.
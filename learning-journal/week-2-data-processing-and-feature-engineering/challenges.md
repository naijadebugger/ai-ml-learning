# Week 2 - Concept Challenges & Troubleshooting

This document records the difficulties, errors and areas of confusion encountered while learning Data Preprocessing and Feature Engineering.

## 1. Difficulty Choosing a Missing-Value Handling Method

**Challenge:** I initially found it difficult to determine which method to use when handling missing values.

I understood that missing values could be handled using mean, median or mode imputation, or by removing affected records. However, I was not immediately sure how to decide which method was appropriate for a particular column.

**What helped me understand it:**

The choice depends on the type and distribution of the data.

- Mean is a possible choice for numerical data without significant skewness or extreme outliers.
- Median is often more suitable for numerical data containing outliers or skewness.
- Mode is commonly used for categorical data.
- Removing records requires considering how much useful information would be lost.

**What I learnt:**

I should inspect the data and understand its distribution before choosing an imputation method. I should not automatically use the same method for every column.

**Still working on:** Developing the ability to examine a dataset and independently justify the most appropriate missing-value strategy.

## 2. ValueError During Standardisation

**Error encountered:**

ValueError: could not convert string to float: 'Yes'

**What I was doing:**

I was attempting to standardise the dataset using `StandardScaler`.

However, some of the feature columns contained categorical text values, including `Yes`.

**Why the error occurred:**

`StandardScaler` performs numerical calculations using the mean and standard deviation of features.

It cannot directly perform these calculations on categorical text values such as `Yes` and `No`.

The dataset therefore needed to be encoded before applying the scaler.

**How I resolved it:**

I used Pandas one-hot encoding:

X = pd.get_dummies(X, drop_first=True)

This converted categorical columns into numerical indicator columns.

After encoding, the features could be processed by numerical preprocessing tools such as `StandardScaler`.

**What I learnt:**

- Encoding and scaling are different preprocessing operations.
- Categorical features need appropriate numerical representations before being passed to numerical scaling tools.
- Understanding the data types of columns is important before applying preprocessing techniques.

**Important improvement to my workflow:**

I should split the dataset before fitting learned preprocessing operations. Encoding and scaling should be handled consistently between training and testing data. A Scikit-learn pipeline can help manage this safely.

## 3. Difficulty Distinguishing Normalisation from Standardisation

**Challenge:** I needed to understand when to use normalisation and when to use standardisation.

Both techniques change the scale of numerical features, which initially made their purposes seem similar.

**What clarified the difference:**

- Normalisation using `MinMaxScaler` commonly transforms values into a range between 0 and 1.
- Standardisation using `StandardScaler` transforms values based on the mean and standard deviation.

**What I learnt:**

The two techniques are not interchangeable in every situation. The appropriate choice depends on the dataset, the algorithm and the requirements of the problem.

**Still working on:** Becoming more confident in choosing between the two methods when working with real datasets.

## Lessons from debugging

1. Read error messages carefully instead of immediately changing code.
2. Inspect column data types before applying numerical operations.
3. Understand why a preprocessing technique is needed before using it.
4. Check the output after every transformation.
5. Ensure preprocessing is fitted on training data and consistently applied to test data.

These challenges are part of my learning process. I am documenting them so I can recognise similar problems and solve them more independently in future projects.
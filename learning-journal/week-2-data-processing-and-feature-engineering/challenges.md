# Week 2 – Concept Challenges and Troubleshooting

This document records the difficulties, errors, questions and areas of confusion I encountered while learning Data Preprocessing and Feature Engineering. It also captures what helped me understand the concepts and what I still need to practise.

## 1. Choosing a Missing-Value Handling Method

**Challenge:** I initially found it difficult to determine which method to use when handling missing values.

I understood that missing values could be handled using mean, median or mode imputation, or by removing affected records. However, I wasn't immediately sure how to decide which method was appropriate for a particular column.

**What helped me understand it:**

The choice depends on the type and distribution of the data, as well as how much information is missing.

- **Mean:** A possible choice for numerical data without significant skewness or extreme outliers.
- **Median:** Often more suitable for numerical data containing outliers or skewness because it is less affected by extreme values.
- **Mode:** Commonly used for categorical data because it replaces missing values with the most frequent category.
- **Dropping rows:** Removes records containing missing values. This may be reasonable when only a small number of records are affected, but I need to consider how much information would be lost.
- **Dropping columns:** Can be considered when a column has too many missing values or is unsuitable for the task. However, I should also consider whether the column could contain useful information.

**What I learnt:**

I should inspect the data and understand its distribution before choosing an imputation method. I shouldn't automatically use the same method for every column or assume that every numerical column should use the mean or median.

**Still working on:** Developing the ability to examine a dataset and independently justify the most appropriate missing-value strategy.

## 2. ValueError During Standardisation

**Error encountered:**

`ValueError: could not convert string to float: 'Yes'`

**What I was doing:**

I was attempting to standardise the dataset using `StandardScaler`, but some feature columns contained categorical text values, including `Yes`.

**Why the error occurred:**

`StandardScaler` performs numerical calculations using the mean and standard deviation of features. It cannot directly perform these calculations on categorical text values such as `Yes` and `No`.

**How I resolved it:**

I used Pandas one-hot encoding:

```python
X = pd.get_dummies(X, drop_first=True)
```

This converted categorical columns into numerical indicator columns.

**What I learnt:**

- Encoding and scaling are different preprocessing operations.
- Categorical features need appropriate numerical representations before being passed to numerical scaling tools.
- I should inspect the data types of columns before applying numerical operations.

**Important improvement to my workflow:**

I should split the dataset before fitting learned preprocessing operations. The transformations must be handled consistently between training and testing data. A Scikit-learn pipeline can help manage this safely.

## 3. Normalisation vs Standardisation

**Challenge:** I needed to understand when to use normalisation and when to use standardisation.

Both techniques change the scale of numerical features, which initially made their purposes seem similar.

**What clarified the difference:**

- **Normalisation:** Using `MinMaxScaler` commonly transforms values into a specified range, often between 0 and 1.
- **Standardisation:** Using `StandardScaler` transforms values based on the mean and standard deviation, commonly giving a mean of 0 and a standard deviation of 1.

**What I learnt:**

The two techniques are not interchangeable in every situation. The appropriate choice depends on the dataset, the algorithm and the requirements of the problem.

**Still working on:** Becoming more confident in choosing between these two methods when working with real datasets.

## 4. Challenges During Loan Prediction Preprocessing

The Loan Prediction practical helped me understand how several preprocessing techniques work together. However, I also noticed some mistakes in the order I was applying them.

### 4.1 Using `dropna()` before filling missing values

One thing I noticed was that I had used `dropna()` before attempting to fill missing Gender values with the mode.

Looking back, this was not a good sequence. Once the rows containing missing values had been removed, there might have been no missing Gender values left to impute.

**What I learnt:** I should inspect missing values first and decide how to handle each affected column instead of immediately removing every row with a missing value.

### 4.2 Removing duplicate records

I worked with `drop_duplicates()` and also considered removing duplicates based on `Loan_ID`.

I needed to understand that checking for completely identical rows is different from checking whether a particular identifier appears more than once.

**What I learnt:** I should inspect duplicate records before removing them. I should also understand what makes a record unique in the dataset rather than automatically deleting repeated values.

### 4.3 Standardising text values

I used:

```python
.str.strip()
.str.upper()
```

I learnt that these operations help make text values consistent.

For example, removing unnecessary spaces and converting values to a common case can prevent values that mean the same thing from being treated as different categories.

### 4.4 Understanding categorical encoding

I worked with mapping and one-hot encoding to convert categorical values into numerical representations.

I also encountered a situation where I created an encoded DataFrame but later continued using the original DataFrame to prepare the features.

This helped me realise that creating a transformed DataFrame does not automatically mean the rest of my code uses it. I need to make sure subsequent operations are performed on the correct DataFrame.

### 4.5 Understanding feature and target separation

I learnt that the features (`X`) are the input variables used to make predictions, while the target (`y`) is the value the model is expected to predict.

This distinction became important when preparing the dataset for model training.

### 4.6 Understanding training and testing data

I also learnt why we split a dataset into training and testing sets.

The model learns from the training data, while the testing data is kept aside to evaluate how well it performs on data it has not trained on.

I encountered the use of `stratify=y` during classification splitting.

I learnt that stratification helps maintain approximately the same class proportions in both training and testing sets. This is useful when the target classes are not evenly distributed.

### 4.7 Understanding `SimpleImputer` and scaling

I worked with `SimpleImputer(strategy="median")` and `MinMaxScaler`.

I needed to understand that imputation and scaling solve different problems:

- Imputation handles missing values.
- Scaling adjusts the numerical ranges of features.

I also learnt an important distinction between fitting and transforming data.

The scaler should learn its statistics from the training data. Those same statistics should then be applied to the testing data. Fitting the scaler separately on the test set would introduce data leakage.

### 4.8 Feature engineering and correlation

I also explored creating additional features such as:

- `Total_Income`
- `Log_Income`

This helped me understand that feature engineering involves creating or transforming features to represent information in a potentially more useful way for a model.

I also explored a correlation heatmap.

I learnt that a heatmap can help reveal relationships between numerical features, but correlation alone should not determine which features I keep or remove.

**What I still need to improve:** Understanding how to judge whether a newly created feature is actually useful and how to interpret correlation results.

## 5. Deciding Which Columns to Drop – Titanic Practical

This was another area I struggled with.

I wasn't always sure how to determine whether a column was useful or whether it should be removed.

The Titanic practical helped me think about this more carefully.

The dataset originally contained 12 columns:

- `PassengerId`
- `Survived`
- `Pclass`
- `Name`
- `Sex`
- `Age`
- `SibSp`
- `Parch`
- `Ticket`
- `Fare`
- `Cabin`
- `Embarked`

I had to consider which columns should be retained, which should be removed and why.

**The decisions we discussed:**

- `PassengerId`: An identifier rather than a meaningful passenger characteristic for our basic model.
- `Name`: Could contain useful information, such as a passenger's title, but would require additional feature extraction.
- `Ticket`: Raw ticket numbers aren't directly useful to our basic model, although patterns could potentially be extracted from them.
- `Cabin`: Had a large proportion of missing values, so we decided to remove it for this practical.

**What I learnt:**

Dropping a column shouldn't just be based on how difficult it is to work with. I should consider whether it contains useful information, how much data is missing and whether I can extract something meaningful from it.

I also realised that dropping a column doesn't necessarily mean the column is useless. Sometimes we're simply choosing not to use it in a particular exercise.

## 6. Understanding the Titanic Missing-Value Decisions

The original Titanic dataset had 891 rows and 12 columns.

During inspection, I found:

- `Age`: 177 missing values.
- `Cabin`: 687 missing values.
- `Embarked`: 2 missing values.

I also checked for duplicate rows and found none.

We discussed what the columns meant, including `SibSp` and `Parch`, which I initially needed clarification on:

- `SibSp` represents the number of siblings and spouses aboard the Titanic.
- `Parch` represents the number of parents and children aboard.

### The missing-value decisions

**Age – Median**

We used:

```python
df["Age"] = df["Age"].fillna(df["Age"].median())
```

We chose the median because Age is numerical and the median is less affected by extreme values than the mean.

**Embarked – Mode**

We used:

```python
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
```

We chose the mode because Embarked contains categories representing boarding ports. The most frequent category was used to fill the two missing entries.

**Cabin – Drop the column**

We used:

```python
df = df.drop(columns=["Cabin"])
```

We removed Cabin because 687 out of 891 values were missing, which is approximately 77% of the column.

For this practical, we decided that dropping it was more straightforward than trying to recover or engineer useful information from the incomplete column.

After these operations, I checked:

```python
df.isnull().sum()
df.shape
```

All columns had zero missing values. The dataset still had 891 rows, but now had 11 columns.

**What I learnt:** Different columns in the same dataset can require different missing-value strategies. I shouldn't assume that one approach will work for everything.

## 7. Understanding Categorical Encoding in Titanic

I needed to understand why we couldn't simply leave categorical values as text.

Machine-learning algorithms generally require numerical inputs, so categorical information needs to be represented numerically.

We discussed two approaches.

### Binary mapping

For `Sex`, we used:

```python
df["Sex"] = df["Sex"].map({"female": 0, "male": 1})
```

I learnt that mapping is useful when converting a small number of known categories into numerical values.

### One-hot encoding

For `Embarked`, we used:

```python
df = pd.get_dummies(
    df,
    columns=["Embarked"],
    drop_first=True,
    dtype=int
)
```

I needed to understand why we used one-hot encoding instead of simply assigning numbers to the different ports.

One-hot encoding creates separate indicator columns for the categories rather than making the model interpret the category numbers as having a numerical order.

I also asked why we used `drop_first=True`.

I learnt that it removes one of the generated dummy columns. The omitted category is represented when all the remaining dummy columns are zero. This can help avoid redundant information in models with an intercept.

## 8. Understanding Feature Scaling and Data Leakage

Feature scaling was another concept I needed to understand better.

I initially saw it as just another preprocessing step, but I now understand that features can have very different numerical ranges.

For example, Age, Fare, SibSp and Pclass do not naturally have comparable scales.

We used `StandardScaler` to standardise numerical features around a mean of zero and a standard deviation of one.

I also learnt the difference between:

- `fit()`: Learns the statistics needed for the transformation.
- `transform()`: Applies the learned transformation.
- `fit_transform()`: Learns the statistics and transforms the data.

One important lesson was that I should fit the scaler using training data and then use it to transform both training and testing data.

The correct idea is:

```python
scaler.fit(X_train[numeric_columns])

X_train[numeric_columns] = scaler.transform(
    X_train[numeric_columns]
)

X_test[numeric_columns] = scaler.transform(
    X_test[numeric_columns]
)
```

I needed clarification on why I shouldn't fit the scaler on the testing data.

I learnt that the test set is supposed to represent unseen data. If I use its statistics when fitting the scaler, information from the test set influences the preprocessing process. This is a form of data leakage.

I also learnt that a more robust workflow is to split the data before fitting learned preprocessing operations, including imputers, encoders and scalers. Scikit-learn pipelines and `ColumnTransformer` can help manage this consistently.

## 9. Understanding `.copy()` in Pandas

I also asked why we needed to use:

```python
X_train = X_train.copy()
X_test = X_test.copy()
```

I learnt that `.copy()` creates independent copies of DataFrames, allowing me to modify them without unintentionally affecting another DataFrame or encountering certain pandas assignment warnings.

It isn't always necessary, but it is useful when working with filtered or selected DataFrames that may be views.

It also doesn't perform any cleaning or scaling by itself. It simply creates a separate copy of the data.

## 10. Lessons from Debugging

These practicals taught me a few things about troubleshooting and working with datasets:

1. Read error messages carefully instead of immediately changing code.
2. Inspect column data types before applying numerical operations.
3. Understand why a preprocessing technique is needed before using it.
4. Check the output after every transformation.
5. Inspect missing values and duplicates before deciding what to remove.
6. Make sure transformations are applied to the correct DataFrame.
7. Understand the difference between encoding, imputation and scaling.
8. Fit learned preprocessing operations on training data and apply them consistently to testing data.
9. Consider the information that might be lost before dropping rows or columns.
10. Don't assume that code running successfully means the preprocessing decisions are necessarily appropriate.

## 11. What I Still Need to Improve

Although I understand more than I did at the beginning, there are still areas I need to practise:

- Knowing how to inspect a dataset and choose an appropriate missing-value strategy independently.
- Understanding when dropping a column is justified.
- Knowing which encoding method is appropriate for different categorical variables.
- Becoming more confident in choosing between normalisation and standardisation.
- Understanding feature scaling and when it is necessary.
- Recognising and avoiding data leakage.
- Understanding how to create useful features rather than just applying transformations.
- Becoming more comfortable with Pandas operations and their effects on a DataFrame.
- Interpreting correlation results and understanding their limitations.

## Final Reflection

One thing I have taken away from these practicals is that preprocessing requires more thinking than I initially expected.

It isn't just about knowing how to use `fillna()`, `drop()`, `get_dummies()` or `StandardScaler`. I need to understand the data first, identify the problem and then choose an appropriate approach.

The Loan Prediction and Titanic practicals helped me see that different datasets can require different decisions, even when we're performing similar preprocessing tasks.

Some of the concepts became clearer after asking questions and working through the reasons behind each step. I could follow the code, but I didn't always understand why we were doing something or why one approach was better than another.

I still need more practice, especially with deciding which features to retain, choosing missing-value strategies and understanding the order of preprocessing operations.

**My main takeaway:** I want to get to a point where I can look at a dataset, understand its problems and make preprocessing decisions myself, rather than just following a set of instructions or copying code.
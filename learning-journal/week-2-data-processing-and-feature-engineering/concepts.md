# Week 2 - Data Preprocessing & Feature Engineering

## 1. Handling Missing Values

Missing values occur when some observations in a dataset have no recorded value.

Common ways of handling missing values include:

- **Mean imputation:** Replaces missing numerical values with the average. It can be suitable for relatively balanced numerical distributions without significant outliers.
- **Median imputation:** Replaces missing numerical values with the middle value. It is often preferable when numerical data is skewed or contains outliers.
- **Mode imputation:** Replaces missing values with the most frequently occurring value. It is commonly used for categorical data.
- **Removing missing records:** Uses methods such as dropna() to remove rows or columns containing missing values. This should be considered carefully because it can result in losing useful information.

### Choosing an appropriate method

There is no single method that works for every dataset.

The decision depends on:
- Whether the column is numerical or categorical.
- The distribution of the data.
- Whether outliers are present.
- How much information is missing.
- Why the information might be missing.

An important lesson is that handling missing values requires understanding the dataset rather than applying an arbitrary method.

## 2. Categorical Encoding

Machine learning algorithms often require numerical inputs. Categorical values such as Yes, No, Male and Female therefore need to be represented numerically.

One-hot encoding creates separate binary columns for categorical values.

X = pd.get_dummies(X, drop_first=True)

pd.get_dummies() converts categorical columns into numerical indicator columns.

drop_first=True removes the first category column generated for each categorical feature. This can help avoid redundant columns in certain statistical models.

For example, a column containing Yes and No can be represented using a single binary column when one category is dropped.

Encoding and scaling are different operations:

- Encoding converts categorical information into numerical representations.
- Scaling adjusts the numerical ranges or distributions of features.

## 3. Normalisation and Standardisation

Both techniques are used to scale numerical features, but they work differently.

### Normalisation

Min-Max normalisation commonly transforms values into a range between 0 and 1.

There is a formula for this. Thanks to abstraction, we don't have to worry about this.

Scikit-learn implementation:

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


### Standardisation

Standardisation transforms numerical values using the mean and standard deviation.

There is a formula for this.

Scikit-learn implementation:

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

The resulting values have a mean of approximately 0 and a standard deviation of approximately 1 on the training data.

### When should each be used?

**Normalisation:**
- Useful when a fixed range is desirable.
- Commonly used with algorithms sensitive to feature magnitudes.
- Can be affected by extreme minimum and maximum values.

**Standardisation:**
- Commonly used with logistic regression, support vector machines and neural networks.
- Useful when features have substantially different scales.
- Does not constrain values to a particular range.

Tree-based algorithms such as decision trees and random forests generally do not require feature scaling.

The choice depends on the dataset and algorithm rather than one technique being universally better.

## 4. Preventing Data Leakage During Preprocessing

Learned preprocessing values must come from the training data, not the entire dataset.

For example, when using StandardScaler, the mean and standard deviation should be calculated from the training data.

The correct approach is:

scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

This prevents information from the test dataset from influencing the preprocessing parameters.

The same principle applies to imputation, encoding strategies that learn categories, and feature selection.

## Current Learning Status

Concepts covered:
- Missing-value handling.
- Mean, median and mode imputation.
- Categorical encoding.
- One-hot encoding.
- Normalisation.
- Standardisation.
- Data leakage during preprocessing.

Practical implementation and further experimentation are still ongoing.
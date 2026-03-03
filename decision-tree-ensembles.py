"""
Title:            Part2-decision-tree-and-ensemble
Author:           Jamie Collingwood
Created on:       27/11/2024
Description:      Implementing Decision Trees Classifiers to the
                  UCI  Breast Cancer dataset to predict
                  recurrence.
Dependencies:     numpy, pandas, sklearn, scipy, csv
"""

# --------------------------------------------------
# Dataset Summary
# Number of cases: 286
# Number of attributes: 9
# Number of classes: 2
# Class Distribution (cases per class): [201  85]
# List attributes and the number of different values
# Attribute[0]: 6
# Attribute[1]: 3
# Attribute[2]: 11
# Attribute[3]: 7
# Attribute[4]: 3
# Attribute[5]: 3
# Attribute[6]: 2
# Attribute[7]: 6
# Attribute[8]: 2

# --------------------------------------------------
# DecisionTreeClassifier
# criterion: entropy
# max_depth: 5
# ramdom_state: 20
# accuracy_score(on training set): 0.83
# accuracy_score(on test set): 0.71
# --------------------------------------------------


# --------------------------------------------------
# Ensemble
# accuracy_score(on test set): 0.67
# --------------------------------------------------

import numpy as np
import math
import pandas
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import mode
import csv

data_import = np.array(pandas.read_csv("../data/breast-cancer.data", header=None))

# Loop through array, remove rows with missing values and append
cleaned_rows = []
for row in data_import:
    if "nan" or "?" not in row:
        cleaned_rows.append(row)

cleaned_rows = np.array(cleaned_rows)
# print(cleaned_rows)
# Split into the type of attribute and features
type_attribute = cleaned_rows[:, :1].astype(str).flatten()
features = cleaned_rows[:, 1:]
label_encoder = LabelEncoder()
ordinal_encoder = OrdinalEncoder()
encode_type = label_encoder.fit_transform(type_attribute)
encode_features = ordinal_encoder.fit_transform(features)   # Encode the data to be read by DecisionTreeClassifier

print(f"""
# --------------------------------------------------
# Dataset Summary
# Number of cases: {encode_features.shape[0]}
# Number of attributes: {encode_features.shape[1]}
# Number of classes: {len(np.unique(encode_type))}
# Class Distribution (cases per class): {np.bincount(encode_type)}
# List attributes and the number of different values
""")
# 100359620
SEED = 20

for i in range(features.shape[1]):
    attribute = np.unique(features[:, i])
    print(f"Attribute[{i}]: {len(attribute)}")
print(f"# --------------------------------------------------")

# Define the Train Test Split for the dataset
features_train, features_test, type_train, type_test = train_test_split(encode_features, encode_type,
                                                                        test_size=0.2, random_state=SEED,
                                                                        stratify=encode_type)

# Define the classifier for the tree
dt_classifier = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=SEED)

dt_classifier.fit(features_train, type_train)

# Make predictions for the training and test sets
training_prediction = dt_classifier.predict(features_train)
test_prediction = dt_classifier.predict(features_test)

# Compute the accuracy score for the training and test predictions vs the actual values
training_accuracy = accuracy_score(type_train, training_prediction)
test_accuracy = accuracy_score(type_test, test_prediction)

print(f"""
# --------------------------------------------------
# DecisionTreeClassifier
# criterion: entropy
# max_depth: 5
# ramdom_state: {SEED}
# accuracy_score(on training set): {training_accuracy:.2f}
# accuracy_score(on test set): {test_accuracy:.2f}
# --------------------------------------------------
""")

num_classifiers = 9
classifiers = []

# Use ensembles to generate 9 classifiers, with the max_depth the same as the iteration number
for i in range (1, num_classifiers + 1):
    dt_classifier_2 = DecisionTreeClassifier(criterion="gini", max_depth=i, max_features = 9, random_state=SEED)
    dt_classifier_2.fit(features_train, type_train)
    classifiers.append(dt_classifier_2)

predictions = []    # For each classifier make a prediction and store
for c in classifiers:
    prediction = c.predict(features_test)
    predictions.append(prediction)

# Convert to a numpy array and transpose to be written into the Ensemble manual
predictions = np.array(predictions)
predictions = predictions.T
ensemble_predictions, _ = mode(predictions, axis=1)
ensemble_predictions = ensemble_predictions.flatten()

# Compute the Ensemble accuracy using majority voting
ensemble_accuracy = accuracy_score(type_test, ensemble_predictions)

print(f"""
# --------------------------------------------------
# Ensemble
# accuracy_score(on test set): {ensemble_accuracy:.2f}
# --------------------------------------------------
""")

# Write the header and data rows to the CSV file
case_id = np.arange(1, len(features_test) + 1)
data_csv = np.column_stack((case_id, predictions, type_test, ensemble_predictions))
header = ["case_id"] + [f"dt{i}" for i in range(1, num_classifiers + 1)] + ["actual_class", "ensemble"]
with open("../output/Part2-ensemble_manual.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(data_csv)



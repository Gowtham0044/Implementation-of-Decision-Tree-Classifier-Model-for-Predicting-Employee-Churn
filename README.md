# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries and load the employee dataset.
2. Preprocess the dataset and split it into training and testing data.
3. Create and train the Decision Tree Classifier model.
4. Predict employee churn and evaluate the model accuracy.

## Program:

```

# Program to implement Decision Tree Classifier for Predicting Employee Churn
# Developed by: Gowtham C
# Register Number:212224240046

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Sample employee dataset
data = {
    'SatisfactionLevel': [0.38, 0.80, 0.11, 0.72, 0.37, 0.41, 0.10, 0.89, 0.45, 0.76,
                          0.20, 0.67, 0.31, 0.92, 0.25, 0.58, 0.15, 0.83, 0.49, 0.70,
                          0.18, 0.61, 0.33, 0.95, 0.29, 0.54, 0.13, 0.86, 0.44, 0.73],
    'LastEvaluation': [0.53, 0.86, 0.88, 0.67, 0.52, 0.50, 0.91, 0.93, 0.49, 0.81,
                       0.78, 0.62, 0.90, 0.96, 0.57, 0.74, 0.85, 0.89, 0.60, 0.69,
                       0.82, 0.65, 0.87, 0.94, 0.55, 0.72, 0.89, 0.91, 0.63, 0.77],
    'Projects': [2, 5, 7, 4, 2, 2, 6, 5, 2, 4, 6, 3, 7, 5, 2, 4, 6, 5, 3, 4, 6, 3, 7, 5, 2, 4, 6, 5, 3, 4],
    'AverageMonthlyHours': [157, 262, 272, 223, 159, 153, 278, 250, 155, 245,
                            265, 210, 290, 255, 160, 225, 275, 248, 190, 230,
                            268, 215, 285, 260, 165, 220, 280, 252, 195, 235],
    'YearsAtCompany': [3, 6, 4, 5, 3, 3, 4, 5, 3, 5, 4, 4, 5, 6, 2, 4, 4, 5, 3, 5, 4, 4, 5, 6, 2, 4, 4, 5, 3, 5],
    'SalaryLevel': ['Low', 'High', 'Medium', 'High', 'Low', 'Low', 'Medium', 'High', 'Low', 'High',
                    'Medium', 'Medium', 'Low', 'High', 'Low', 'Medium', 'Medium', 'High', 'Low', 'High',
                    'Medium', 'Medium', 'Low', 'High', 'Low', 'Medium', 'Medium', 'High', 'Low', 'High'],
    'Churn': [1, 0, 1, 0, 1, 1, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 0, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 0, 0]
}

df = pd.DataFrame(data)
print("Employee Dataset:")
display(df.head(10))

# Convert categorical data into numeric values
df['SalaryLevel'] = df['SalaryLevel'].map({'Low': 0, 'Medium': 1, 'High': 2})

# Separate input features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Create and train the Decision Tree Classifier
model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Predict the test data
y_pred = model.predict(X_test)

# Evaluate the model
print("\nActual values:   ", list(y_test))
print("Predicted values:", list(y_pred))
print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stay (0)', 'Leave (1)'], zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Visualize the decision tree
plt.figure(figsize=(18, 9))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Stay', 'Leave'],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree Classifier - Employee Churn Prediction")
plt.show()

# Predict churn for a new employee
new_employee = pd.DataFrame([{
    'SatisfactionLevel': 0.25,
    'LastEvaluation': 0.82,
    'Projects': 6,
    'AverageMonthlyHours': 270,
    'YearsAtCompany': 4,
    'SalaryLevel': 1
}])

prediction = model.predict(new_employee)[0]
print("\nNew Employee Details:")
display(new_employee)
print("Churn Prediction:", "Employee may LEAVE" if prediction == 1 else "Employee may STAY")
```


## Output:
```
Employee Dataset:
```
<img width="972" height="371" alt="image" src="https://github.com/user-attachments/assets/4cab4f0b-85f7-462b-a7fd-85b05c2c700c" />


```
Actual values:    [0, 1, 0, 1, 0, 1, 0, 0, 1]
Predicted values: [np.int64(0), np.int64(0), np.int64(0), np.int64(1), np.int64(0), np.int64(1), np.int64(0), np.int64(0), np.int64(1)]

Accuracy: 88.89 %

Classification Report:
              precision    recall  f1-score   support

    Stay (0)       0.83      1.00      0.91         5
   Leave (1)       1.00      0.75      0.86         4

    accuracy                           0.89         9
   macro avg       0.92      0.88      0.88         9
weighted avg       0.91      0.89      0.89         9

Confusion Matrix:
[[5 0]
 [1 3]]
```
<img width="1415" height="735" alt="image" src="https://github.com/user-attachments/assets/d5e77389-defe-4e5c-ac26-0fdff75376d9" />


```
New Employee Details:
```
<img width="917" height="81" alt="image" src="https://github.com/user-attachments/assets/8c56cfa6-3952-431f-b5cc-ef0cc06cb3ea" />

```
Churn Prediction: Employee may LEAVE
```

## Result:
Thus the program to implement the  Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.

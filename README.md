# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Start the process and import the required Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

2. Load the Dataset containing employee details such as age, gender, education, experience, job role, department, and salary.

3. Preprocess the Data by handling missing values, removing duplicate records, and converting categorical variables into numerical values.

4. Perform Exploratory Data Analysis (EDA) to understand the dataset and identify the relationship between employee attributes and salary.

5. Select Features and Target Variable, where employee details are considered as input features (X) and salary is considered as the target variable (Y).

6. Split the Dataset into training and testing sets using the `train_test_split()` function.

7. Build the Decision Tree Regressor Model using the `DecisionTreeRegressor()` algorithm and train the model with the training dataset.

8. Predict Employee Salary by applying the trained model to the testing dataset.

9. Evaluate Model Performance using regression metrics such as Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and R² score.

10. Display the Results by comparing actual and predicted salaries and visualizing the decision tree regression model. Finally, stop the process.

## Program:
```
/*
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: Vignesh V
RegisterNumber:  212224040357
*/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn import metrics
import warnings
warnings.filterwarnings("ignore")

# 1) Load dataset
csv_path = "Salary.csv"    # <-- Change path if needed
try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {csv_path}. Update the path.")

print("Dataset Loaded Successfully!\n")

# 2) Data exploration
print("Shape:", data.shape)
display(data.head())
print("\nInfo:")
display(data.info())
print("\nMissing Values:\n", data.isnull().sum())

# 3) Encode categorical column 'Position'
if "Position" in data.columns:
    le = LabelEncoder()
    data["Position"] = le.fit_transform(data["Position"])
    print("\nLabel Encoding Mapping (Position):")
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(mapping)

# 4) Select features and target
X = data[["Position", "Level"]]
y = data["Salary"]

print("\nFeature Sample:")
display(X.head())
print("\nTarget Sample:")
display(y.head())

# 5) Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)
print(f"\nTrain Size: {X_train.shape}, Test Size: {X_test.shape}")

# 6) Initialize and train Decision Tree Regressor
dt = DecisionTreeRegressor(random_state=10)
dt.fit(X_train, Y_train)
print("\nModel Training Completed!")

# 7) Predict on test data
y_pred = dt.predict(X_test)
print("\nPredicted Salaries:", y_pred)

# 8) Evaluate model using R² Score
r2 = metrics.r2_score(Y_test, y_pred)
print(f"\nR² Score: {r2:.4f}")

# 9) Visualize Decision Tree
plt.figure(figsize=(12,8))
plot_tree(dt, feature_names=["Position", "Level"], filled=True)
plt.title("Decision Tree Regressor for Salary Prediction")
plt.show()

# 10) Feature Importances
importances = pd.Series(dt.feature_importances_, index=["Position", "Level"])
print("\nFeature Importances:")
display(importances)

```

## Output:
<img width="1738" height="753" alt="image" src="https://github.com/user-attachments/assets/5c505f42-e6a9-4b67-bcd4-d0d0d61547c9" />
<img width="1671" height="673" alt="image" src="https://github.com/user-attachments/assets/cdcf2da9-4645-46fe-8c97-32ee0716c163" />
<img width="1742" height="975" alt="image" src="https://github.com/user-attachments/assets/16a763f8-b5d1-4faa-bd61-b59c8e4c7c1c" />



## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.

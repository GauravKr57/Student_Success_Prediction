# PROJECT Student Performance prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import seaborn as sns

# Load dataset
data = pd.read_csv('Student_Performance_Dataset.csv')

# Create copy
df = data.copy()

# Drop unnecessary columns
df.drop(columns=['Student_ID', 'Age', 'Gender', 'Class', 'Extracurricular_Activities'],inplace=True)

# Label Encode binary categorical columns
le = LabelEncoder()
df['Internet_Access'] = le.fit_transform(df['Internet_Access'])
df['Pass_Fail'] = le.fit_transform(df['Pass_Fail'])

# One-Hot Encode multi-class categorical columns
df = pd.get_dummies(df,columns=['Parental_Education', 'Performance_Level'],drop_first=True)

# print(df.info())

# Scaling numerical columns
features = ['Study_Hours_Per_Day','Attendance_Percentage','Math_Score','Science_Score','English_Score','Previous_Year_Score','Final_Percentage']
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[features] = scaler.fit_transform(df[features])

print(df_scaled.info())
# print(df_scaled[features])

#Model training

X = df_scaled[['Study_Hours_Per_Day','Attendance_Percentage','Math_Score','Science_Score','English_Score','Previous_Year_Score','Final_Percentage','Internet_Access','Parental_Education_High School','Parental_Education_Postgraduate','Performance_Level_Excellent','Performance_Level_Good','Performance_Level_Poor']]
y = df['Pass_Fail']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LogisticRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Classification Report: ")
print(classification_report(y_test,y_pred))

print("Harmonic mean of precision and recall: ", f1_score(y_test,y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail","Pass"], yticklabels=["Fail","Pass"], )
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
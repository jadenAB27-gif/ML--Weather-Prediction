# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset



## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries such as Pandas, NumPy, Matplotlib and Scikit-learn.
2. Load the weather station dataset and preprocess the data by handling missing values and encoding categorical variables.
3. Split the dataset into training and testing sets.
4. Create, train and evaluate the Random Forest Regressor model to predict temperature, PM2.5 pollution level and solar radiation. 
## Program:
```
/*
Program to implement the Random Forest Algorithm to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data.
Developed by: Jaden Samuel Abraham
RegisterNumber:  212225040138
*/
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv('weather-station-eee-block_2024_07_13 (1).csv')

data['time'] = pd.to_datetime(data['time'])

data['hour'] = data['time'].dt.hour
data['month'] = data['time'].dt.month
data['day'] = data['time'].dt.day

data = data.drop(columns=['time', 'bat'])

data = pd.get_dummies(data, columns=['wind_direction'], drop_first=True)

data = data.dropna()

X = data.drop(['tem', 'pm2_5', 'tsr'], axis=1)
y = data[['tem', 'pm2_5', 'tsr']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

print("Predicted Temperature:", y_pred[:, 0])
print("Predicted PM2.5:", y_pred[:, 1])
print("Predicted Solar Radiation:", y_pred[:, 2])

plt.figure(figsize=(10, 6))
plt.plot(y_test['tem'].values[:50], label='Actual Temperature')
plt.plot(y_pred[:50, 0], label='Predicted Temperature')
plt.xlabel('Samples')
plt.ylabel('Temperature')
plt.title('Random Forest Weather Prediction')
plt.legend()
plt.show()
```

## Output:

<img width="1112" height="807" alt="image" src="https://github.com/user-attachments/assets/a6bb5fd9-9a21-43df-b959-0bb525bb3d1a" />
<img width="1182" height="811" alt="image" src="https://github.com/user-attachments/assets/78c2ddd2-2ef5-4ecf-ad1f-c53656fb9931" />
<img width="1252" height="683" alt="image" src="https://github.com/user-attachments/assets/f6ccea43-700a-4b4d-803e-42901ffc685b" />

## Result:
Thus, the program to implement the Random Forest Algorithm for predicting temperature, PM2.5 pollution level and solar radiation using environmental sensor data is written and verified using Python programming.

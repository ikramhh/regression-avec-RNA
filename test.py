import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import keras 
from keras import layers 


df = pd.read_csv("car_data.csv")
print(df.head())
# Step 2: Load data
X = df[['horsepower', 'age', 'kilometrage']].values
y = df['price'].values

# Step 3: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Scale the data
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}\n")

# Step 5: Build simple neural network
model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(3,)),
    layers.Dense(8, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')
print("Model created\n")

# Step 6: Train the model
print("Training model...")
history = model.fit(
    X_train_scaled, y_train_scaled,
    validation_split=0.2,
    epochs=200,
    batch_size=8,
    verbose=0
)
print("✓ Training complete\n")

# Step 7: Make predictions
y_train_pred_scaled = model.predict(X_train_scaled, verbose=0)
y_test_pred_scaled = model.predict(X_test_scaled, verbose=0)

# Convert back to original scale
y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled).ravel()
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled).ravel()

# Step 8: Evaluate results
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("="*50)
print("RESULTS")
print("="*50)
print(f"Training RMSE: ${train_rmse:,.2f}")
print(f"Test RMSE:     ${test_rmse:,.2f}")
print(f"Training R²:   {train_r2:.3f}")
print(f"Test R²:       {test_r2:.3f}")
print("="*50)

# Step 9: Visualize results
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Training loss
axes[0].plot(history.history['loss'], label='Training')
axes[0].plot(history.history['val_loss'], label='Validation')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Progress')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Predictions vs Actual
axes[1].scatter(y_test, y_test_pred, alpha=0.6)
axes[1].plot([y_test.min(), y_test.max()], 
             [y_test.min(), y_test.max()], 
             'r--', linewidth=2)
axes[1].set_xlabel('Actual Price ($)')
axes[1].set_ylabel('Predicted Price ($)')
axes[1].set_title(f'Test Set Predictions (R² = {test_r2:.3f})')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Step 10: Show sample predictions
print("\nSample Predictions:")
print("-"*70)
for i in range(5):
    print(f"HP: {X_test[i,0]:.0f} | Age: {X_test[i,1]:.1f}yr | "
          f"Kilometrage: {X_test[i,2]:,.0f} | "
          f"Actual: ${y_test[i]:,.0f} | Predicted: ${y_test_pred[i]:,.0f}")

# Save model
model.save('car_price_model.keras')
print("\n✓ Model saved as 'car_price_model.keras'")

# Function to predict new car prices
def predict_price(hp, age, miles):
    new_car = scaler_X.transform([[hp, age, miles]])
    pred_scaled = model.predict(new_car, verbose=0)
    pred_price = scaler_y.inverse_transform(pred_scaled)[0][0]
    return pred_price

# Example prediction
print("\n" + "="*50)
print("Example: 250 HP, 3 years old, 30,000 miles")
print(f"Predicted Price: ${predict_price(250, 3, 30000):,.2f}")
print("="*50)


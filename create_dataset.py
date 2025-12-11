# Set random seed
import numpy as np
import pandas as pd
import tensorflow as tf


np.random.seed(42)
tf.random.set_seed(42)

# Step 1: Create CSV file with 100 rows
print("Creating dataset...")
n_samples = 100

horsepower = np.random.uniform(100, 400, n_samples)
age = np.random.uniform(0, 15, n_samples)
kilometrage = np.random.uniform(5000, 200000, n_samples)

# Generate realistic prices
price = (horsepower * 120 - age * 1800 - kilometrage * 0.08 + 
         np.random.normal(0, 2500, n_samples) + 12000)
price = np.maximum(price, 3000)  # Minimum price $3000

# Create DataFrame
df = pd.DataFrame({
    'horsepower': horsepower.round(0),
    'age': age.round(1),
    'kilometrage': kilometrage.round(0),
    'price': price.round(2)
})

# Save to CSV
df.to_csv('car_data.csv', index=False)
print("✓ Created 'car_data.csv' with 100 rows\n")
print(df.head())
print(f"\nDataset info:\n{df.describe()}\n")
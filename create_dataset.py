import pandas as pd
import random

data = []

for i in range(100):
    voltage = random.randint(220, 240)
    current = round(random.uniform(1.0, 5.0), 2)
    hour = random.randint(0, 23)
    noise = random.uniform(-20, 20)
    power = round((voltage * current) + noise, 2)

    data.append([voltage, current, hour, power])

df = pd.DataFrame(data, columns=["Voltage", "Current", "Hour", "Power"])
df.to_csv("dataset.csv", index=False)

print("Dataset created successfully!")
print(df.head())
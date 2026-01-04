
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load Dataset

df = pd.read_csv("accident.csv")

print("Dataset Preview:")
print(df.head())
print("\nDataset Info:")
print(df.info())


# 2. Accidents by Road Condition

plt.figure()
sns.countplot(x='road_condition', data=df)
plt.title("Accidents by Road Condition")
plt.show()


# 3. Accidents by Weather

plt.figure()
sns.countplot(x='weather', data=df)
plt.title("Accidents by Weather")
plt.show()


# 4. Accidents by Time of Day

plt.figure()
sns.countplot(x='time_of_day', data=df)
plt.title("Accidents by Time of Day")
plt.show()


# 5. Accident Severity Distribution

plt.figure()
sns.countplot(x='severity', data=df)
plt.title("Accident Severity Distribution")
plt.show()


# 6. Accident Hotspots (Location)

plt.figure()
sns.countplot(x='location', data=df)
plt.title("Accident Hotspots by Location")
plt.xticks(rotation=45)
plt.show()


# 7. Vehicles Involved Analysis

plt.figure()
sns.histplot(df['vehicles_involved'], bins=5)
plt.title("Vehicles Involved in Accidents")
plt.show()


# 8. Key Insights

print("\nKey Insights:")
print("- Wet roads show higher accident frequency")
print("- Rainy weather increases major accidents")
print("- Evening and night have more accidents")
print("- Certain cities act as accident hotspots")

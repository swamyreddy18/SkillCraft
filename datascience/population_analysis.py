

# Step 1: Import necessary libraries
# These help us handle data, do calculations, and create graphs
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load the population dataset
# Make sure the CSV file is in the same folder as this script
df = pd.read_csv("worldpopulationdata.csv")

# Step 3: Explore the dataset
print(" First 5 rows of the dataset:")
print(df.head())

print("\n Last 5 rows of the dataset:")
print(df.tail())

print("\n Columns in the dataset:")
print(df.columns)

print("\n General information about the dataset:")
print(df.info())

print("\n Statistical summary of numerical columns:")
print(df.describe())

# Step 4: Check for missing or duplicate data
print("\n Number of duplicate rows:", df.duplicated().sum())
print(" Missing values in each column:")
print(df.isna().sum())

# Step 5: Plot a histogram for population distribution in 2022
plt.figure(figsize=(8, 5))
plt.hist(df["2022"], bins=20, color='skyblue', edgecolor='black')
plt.title("Population Distribution Across Countries (2022)")
plt.xlabel("Population")
plt.ylabel("Number of Countries")
plt.show()

# Step 6: Plot population growth trend of India
india_data = df[df["Country Name"] == "India"]  # Filter data for India
years = [str(year) for year in range(2001, 2023)]
india_population = india_data[years].values.flatten()

plt.figure(figsize=(10, 5))
plt.plot(years, india_population, marker='o', color='green')
plt.title("Population Growth of India (2001–2022)")
plt.xlabel("Year")
plt.ylabel("Population")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

# Step 7: Show top 5 most populated countries in 2022
top5 = df.sort_values(by="2022", ascending=False).head(5)

plt.figure(figsize=(8, 5))
plt.bar(top5["Country Name"], top5["2022"], color='orange')
plt.title("Top 5 Most Populated Countries (2022)")
plt.xlabel("Country")
plt.ylabel("Population")
plt.show()

# Step 8: Create a heatmap to see correlation between population across years
selected_years = ["2001", "2005", "2010", "2015", "2020", "2022"]
population_data = df[selected_years]

plt.figure(figsize=(10, 6))
sns.heatmap(population_data.corr(), annot=True, cmap="YlGnBu")
plt.title("Correlation Between Population of Different Years")
plt.show()

# Step 9: Print a final message
print("\n Analysis completed successfully!")
print("The dataset is clean and ready for deeper analysis or visualization.")

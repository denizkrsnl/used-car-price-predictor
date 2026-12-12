import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Tools.scripts.generate_re_casefix import alpha

from explore_data import numerical_columns

df = pd.read_parquet("data/processed/cleaned_cars.parquet")

print("dataset shape:")
print(df.shape)

print("\nPrice statistics:")
print(df["price_pln"].describe())

#arabalarin fiyatlarina gore sayi dagilimlarini grafiklestirir
price_limit = df["price_pln"].quantile(0.99)
plt.figure(figsize=(10,6))

sns.histplot(df[df["price_pln"]<=price_limit]["price_pln"],bins=50,kde=True)
plt.title("Used Car Price Distribution")
plt.xlabel("Price (PLN)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.show()

#yila gore median degeri grafiklestirir
year_price = df.groupby("year")["price_pln"].median()
plt.figure(figsize=(10,6))
plt.plot(year_price.index, year_price.values, marker='o')
plt.title("Median Car Price by Production Year")
plt.xlabel("Production Year")
plt.ylabel("Median Car Price (PLN)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#kilometre ile arac fiyati arasindaki iliskiyi grafiklestirir
sample_df = df.sample(n=10000, random_state=42)
price_limit = df["price_pln"].quantile(0.99)

plt.figure(figsize=(12,6))

sns.scatterplot(
    data=sample_df[sample_df["price_pln"]<=price_limit],
    x="mileage_km",
    y="price_pln",
    alpha=0.3,
    s=15
)

plt.title("Mileage vs Price")
plt.xlabel("Mileage (km)")
plt.ylabel("Price (PLN)")
plt.ticklabel_format(style='plain', axis='y')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#en fazla ilana sahip 15 aracin medyan fiyatlarini grafiklestirir
top_brands= df["make"].value_counts().head(15).index
brand_df= df[df["make"].isin(top_brands)]

brand_price= brand_df.groupby("make")["price_pln"].median()
brand_price= brand_price.sort_values(ascending=False)

plt.figure(figsize=(12,7))
sns.barplot(
    x=brand_price.values,
    y=brand_price.index,
)
plt.title("Median Car Price By Brand")
plt.xlabel("Median Price (PLN)")
plt.ylabel("Brand")
plt.tight_layout()
plt.show()

#motor gucu ve arac fiyati arasindaki iliskili grafiklestirir
sample_df = df.sample(n=10000, random_state=42)
price_limit = df["price_pln"].quantile(0.99)
plt.figure(figsize=(12,6))

sns.scatterplot(
    data=sample_df[sample_df["price_pln"]<=price_limit],
    x="power_hp",
    y="price_pln",
    alpha=0.3,
    s=15
)
plt.title("Engine Power vs Price")
plt.xlabel("Engine Power")
plt.ylabel("Price (PLN)")
plt.ticklabel_format(style='plain', axis='y')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#yakit turlerine sahip araclarin medyan fiyatlarinin karsilastirilmasini grafiklestirir
fuel_stats= df.groupby("fuel_type")["price_pln"].agg(["median", "count"])
fuel_stats=fuel_stats.sort_values(by=["median"], ascending=False)

print("\n Fuel Type Statistics:")
print(fuel_stats)

plt.figure(figsize=(12,6))
sns.barplot(
    data=fuel_stats.reset_index(),
    x="median",
    y="fuel_type",
)
plt.title("Median Car Price by Fuel Type")
plt.xlabel("Median Car Price (PLN)")
plt.ylabel("Fuel Type")
plt.tight_layout()
plt.show()

#sansizamana gore fiyat karsilastirmasini grafiklestirir
transmission_stats= df.groupby("transmission")["price_pln"].agg(["median", "mean","count"])

print("\n Transmission Statistics:")
print(transmission_stats)

plt.figure(figsize=(12,6))

sns.boxplot(
    data=df,
    x="transmission",
    y="price_pln",
    showfliers=False,
)

plt.title("Car Price Distribution by Transmission ")
plt.xlabel("Transmission Type")
plt.ylabel("Car Price (PLN)")
plt.ticklabel_format(style='plain', axis='y')
plt.grid(axis="y",alpha=0.3)
plt.tight_layout()
plt.show()

#correlation matrix& heatmap sayisal degiskenler arasindaki iliskileri matematiksel olarak grafiklestirir
numerical_columns= [
    "year",
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "price_pln"
]

correlation_matrix = df[numerical_columns].corr()
print("\nCorrelation Matrix:")
print(correlation_matrix.round(3))

plt.figure(figsize=(12,6))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    linewidths=0.5,
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()
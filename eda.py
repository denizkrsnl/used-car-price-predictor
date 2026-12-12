import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
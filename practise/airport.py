import pandas as pd
df=pd.read_json("airports.json")

print(df.to_string())
print(df.loc[6])
print(df["city"].to_string()) 
print(df.columns)

city=input("Enter the city name: ")
try:
    print(df[df["airports"]==city].to_string())
except KeyError:
    print("City not found in the DataFrame.")

df=df.dropna(columns=["code"])

df= df.fillna(value={"code":"N/A"})

df["code"]=df["code"].replace("N/A","Unknown")

df["code"]=df["code"].str.lower()

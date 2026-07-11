import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
df=pd.read_csv("data/superstore_sales.csv")
X=df[["Quantity","Discount","Profit"]]
y=df["Sales"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestRegressor(random_state=42).fit(X_train,y_train)
print(model.predict(X_test))

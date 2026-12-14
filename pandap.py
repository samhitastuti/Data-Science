import pandas as pd

num=[1,2,3,4,5]
series=pd.Series(num,index=['a','b','c','d','e'])
print(series)
series.loc['c'] = 10
print(series)
print(series[series>3])

data={'name':['Alice','Bob','Charlie','David'],
      "age":[25,30,35,40]}
df=pd.DataFrame(data)
print(df.iloc[1])
row=pd.DataFrame({'name':['Eve'],'age':[28]})
df=pd.concat([df,row])
print(df)
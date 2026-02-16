import pandas as pd

data_Btheta = pd.read_csv('/Users/tanabeeito/Desktop/卒業研究/2024/0830/keyence/00$13.csv',encoding='cp932',skiprows=102,header=None)
data_Btheta = data_Btheta.iloc[:20000]
print(data_Btheta)
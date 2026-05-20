import yfinance as yf
import arch
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = open('USD_data.csv',"w")

usd_data = yf.download('USD',start='2010-01-01', end='2020-01-01')
usd_data.to_csv(data)
data.close()

data = pd.read_csv('USD_clean_data.csv')
data = pd.read_csv('USD_clean_data.csv', skiprows=[1, 2])
data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
data.dropna(inplace=True)
data['log_return'] = np.log(data['Close'] / data['Close'].shift(1))
#plt.plot(data['log_return'])
#plt.show()
plt.plot(data['log_return']**2)
plt.show()
#data_test = pd.read_csv('USD_clean_data.csv')
#print(data_test.head())


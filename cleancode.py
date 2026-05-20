import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt

data = open('USD_data.csv',"w")

usd_data = yf.download('USD',start='2010-01-01', end='2020-01-01')
usd_data.to_csv(data)
data.close()

import os
os.chdir(r'E:\serios')


data = pd.read_csv('USD_clean_data.csv')
data = pd.read_csv('USD_clean_data.csv', skiprows=[1, 2])
data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
data.dropna(inplace=True)
data['log_return'] = np.log(data['Close'] / data['Close'].shift(1))
#plt.plot(data['log_return'])
#plt.show()

plt.plot(data['log_return']**2)
plt.show()

from statsmodels.stats.diagnostic import acorr_ljungbox
data.dropna(inplace=True)
result = acorr_ljungbox(data['log_return']**2, lags=10)
print(result)

print(data['log_return'].isna().sum())

data['log_return'] = data['log_return'].dropna()*100

from arch import arch_model
am = arch_model(data['log_return'].dropna(), vol='Garch', p=1, q=1, dist='t')
res = am.fit(update_freq=5)
print(res.summary())

print(data['log_return'].describe())

forecasted_volatility = res.forecast(horizon=1).variance
print(forecasted_volatility)

print(np.sqrt(forecasted_volatility*252)/100)

n = 500
forecasts = []
for i in range(n,len(data)):
    am = arch_model(data['log_return'][:i], vol='Garch', p=1, q=1, dist='t')
    res = am.fit(disp='off')
    forecasted_volatility = res.forecast(horizon=1).variance
    forecasts.append(forecasted_volatility.iloc[-1, 0])

    forecast_series = pd.Series(forecasts, index=data.index[n:])
forecast_vol = np.sqrt(forecast_series * 252) / 100

print(forecast_vol.head())

#print(data['log_return'].describe())
#print(forecast_vol.describe())
print(data['log_return'].std() * np.sqrt(252) / 100)

realized_vol = data['log_return'].rolling(21).std() * np.sqrt(252) / 100
print(realized_vol.iloc[n:].head())

plt.figure(figsize=(12,5))
plt.plot(forecast_vol, label='GARCH Forecast')
plt.plot(realized_vol[500:], label='Realized Vol')
plt.legend()
plt.show()

print(forecast_vol.index)
print(realized_vol[500:].index)

from sklearn.metrics import mean_squared_error
mse = mean_squared_error(realized_vol[500:], forecast_vol)
print(f'Mean Squared Error: {mse}')

qlike = forecast_vol**2 / realized_vol[500:]**2 - np.log(forecast_vol**2 / realized_vol[500:]**2) - 1
print(f'QLIKE Loss: {qlike.mean()}')

naive_forecast = realized_vol.shift(1)
mse_naive = mean_squared_error(realized_vol[500:], naive_forecast[500:])
print(f'Mean Squared Error (Naive): {mse_naive}')
qlike_naive = naive_forecast**2 / realized_vol[500:]**2 - np.log(naive_forecast**2 / realized_vol[500:]**2) - 1 
print(f'QLIKE Loss (Naive): {qlike_naive.mean()}')

def bs_pricing(S,K,T,r,sigma):
    from scipy import stats
    d1 = (np.log(S/K))+((r+0.5*sigma**2)*T/(sigma*np.sqrt(T)))
    d2 = d1 - sigma*np.sqrt(T)
    return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
    
bs_pricing(100, 100, 1, 0.05, 0.2)

S = 100
K = 100
T = 30/252
r = 0.05
dynamic_prices = forecast_vol.apply(lambda sigma: bs_pricing(S, K, T, r, sigma))

static_sigma = data['log_return'].std() * np.sqrt(252) / 100
static_price = bs_pricing(S, K, T, r, static_sigma)


plt.figure(figsize=(12,5))
plt.plot(dynamic_prices, label='Dynamic Price')
plt.axhline(y=static_price, color='r', linestyle='--', label='Static Price')
plt.legend()
plt.show()


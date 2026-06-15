import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import yfinance as yf

import scipy.stats as stats
from scipy.linalg import eigh, cholesky

import torch


################################# Extract Data ##################################
n = 10  # companies number
spy = yf.Ticker("SPY")

top_n_holdings = spy.funds_data.top_holdings.head(n)

tickers = top_n_holdings.index.tolist()
# tickers = ['KO', 'PG', 'JNJ', 'PEP', 'WMT']
# n = len(tickers)
print(f"-> selected Companies: {tickers}\n")

# extract two years, one for calibration, the other for comparison
asset_data = yf.download(tickers, period="2y", progress = False)["Close"]
returns = np.log(asset_data / asset_data.shift(1)).dropna()

# extract the risk-free rate
t_bill = yf.Ticker("^IRX")
r = t_bill.history(period="1d")["Close"].iloc[-1] / 100
r = np.log(1 + r)
print(f"-> risk-free rate (r): {r:.4f} ({r*100}% / year)\n")


################################# Calibrate Parameters ##################################

days = 250

asset_data_y1 = asset_data.iloc[:days]
asset_data_y2 = asset_data.iloc[days:]

returns_y1 = returns.iloc[:days]

correlation_matrix_y1 = returns_y1.corr()
print("\n-> calibrated corelation matrix:")
print(correlation_matrix_y1)

dt = 1.0 / days
window = 20 # whindow length for variance aproximation

params = {'V0': {}, 'theta': {}, 'kappa': {}, 'sigma': {}, 'rho': {}}

for ticker in tickers:
    u_t = returns_y1[ticker]
    
    V_t = u_t.rolling(window=window).var() * days
    V_t = V_t.dropna()
    
    dV_t = V_t.diff().dropna()
    
    u_t_aligned = u_t.loc[dV_t.index]
    
    params['V0'][ticker] = V_t.iloc[-1]
    params['theta'][ticker] = V_t.mean()
    
    params['rho'][ticker] = u_t_aligned.corr(dV_t)
    
    X = V_t.shift(1).dropna()
    Y = dV_t
    
    b, a, r_val, p_val, std_err = stats.linregress(X, Y)
    
    kappa_calc = -b / dt
    params['kappa'][ticker] = max(kappa_calc, 0.01) 
    
    reziduuri = Y - (a + b * X)
    params['sigma'][ticker] = reziduuri.std() / np.sqrt(params['theta'][ticker] * dt)

df_params = pd.DataFrame(params)
print("\n-> calibrated Heston model parameters:")
print(df_params)


################################# Contract European Call (Basket Option) ##################################

S0_y2 = asset_data_y2.iloc[0]
print("\n-> starting prices (S0):")
print(S0_y2)

w = np.ones(n)

basket_initial_value = np.dot(w, S0_y2)

K = basket_initial_value * 1.5 # option price
T = 1.0 # maturity time 
M = len(asset_data_y2) # steps 

print(f"\n-> Contract Values (Basket Call):")
print(f"initial value: {basket_initial_value:.2f} USD")
print(f"strike price (K) {K:.2f} USD")
print(f"maturity time (T): {T} (years)")
print(f"number of steps: {M} (days)")


################################# Sigma Correlation Matrix ##################################
Sigma = np.zeros((2*n, 2*n))

# price-price block
Sigma[:n, :n] = correlation_matrix_y1.values

# variance-variance block - assuming independence
Sigma[n:, n:] = np.eye(n)

# price-variance and variance price blocks with the calibrated \rho value on diagonal
rho_values = df_params['rho'].values
np.fill_diagonal(Sigma[:n, n:], rho_values)
np.fill_diagonal(Sigma[n:, :n], rho_values)

# project Sigma onto the positive semi-definite cone
eigenvalues, eigenvectors = eigh(Sigma)
eigenvalues = np.maximum(eigenvalues, 1e-10)
Sigma_psd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

# normalize diagonal
d = np.sqrt(np.diag(Sigma_psd))
Sigma_psd = Sigma_psd / np.outer(d, d)

# cholesky decomposition computed once at the beginning
L = cholesky(Sigma_psd, lower=True)


################################# Monte Carlo Simulation ##################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"-> selected device: {device}")

N_sim = 10000
dt = T / M

# move variables on gpu
V0_vec = torch.tensor(df_params['V0'].values, dtype=torch.float32, device=device)
theta_vec = torch.tensor(df_params['theta'].values, dtype=torch.float32, device=device)
kappa_vec = torch.tensor(df_params['kappa'].values, dtype=torch.float32, device=device)
sigma_vec = torch.tensor(df_params['sigma'].values, dtype=torch.float32, device=device)
S_start_vec = torch.tensor(S0_y2.values, dtype=torch.float32, device=device)
L_tensor = torch.tensor(L, dtype=torch.float32, device=device)
x = torch.log(S_start_vec).repeat(N_sim, 1)
v = V0_vec.repeat(N_sim, 1)

sqrt_dt = np.sqrt(dt)

# save trajectories for plots
N_plot = min(N_sim, 10000) 
trajectories = torch.zeros((N_plot, M), dtype=torch.float32, device=device)

for t in range(M):
    U = torch.randn((N_sim, 2*n), dtype=torch.float32, device=device)
    
    Z = torch.matmul(U, L_tensor.T)
    
    Z_S = Z[:, :n] 
    Z_V = Z[:, n:]
    
    # full truncation
    v_plus = torch.clamp(v, min=0.0)
    
    # log-returns equation
    x = x + (r - 0.5 * v_plus) * dt + torch.sqrt(v_plus) * sqrt_dt * Z_S
    
    # volatility equation
    v = v + kappa_vec * (theta_vec - v_plus) * dt + sigma_vec * torch.sqrt(v_plus) * sqrt_dt * Z_V

    trajectories[:, t] = torch.sum(torch.exp(x[:N_plot]), dim=1)


################################# Results ##################################

# get returns
S_T_simulated = torch.exp(x)

# basket value at maturity time
basket_T_simulated = torch.sum(S_T_simulated, dim=1)

# payoff
payoffs = torch.clamp(basket_T_simulated - K, min=0.0)

# call price
call_price = np.exp(-r * T) * torch.mean(payoffs).item()

print(f" -> FINAL European Call Value {call_price:.2f} USD")

S_T_real = asset_data_y2.iloc[-1]
basket_T_real = np.dot(w, S_T_real)
payoff_real = max(basket_T_real - K, 0.0)

print(f"\n-> Real Value {basket_T_real:.2f} USD")
print(f"-> Real Payoff:  {payoff_real:.2f} USD")

premium_future_value = call_price * np.exp(r * T)

seller_pnl = premium_future_value - payoff_real

print(f"\n================ UNHEDGED SELLER ANALYSIS ================")
print(f"Premium collected at t=0:                 {call_price:.2f} USD")
print(f"Value of that premium at t=T (with r):    {premium_future_value:.2f} USD")
print(f"Real Payoff forced to pay at t=T:         {payoff_real:.2f} USD")
print(f"----------------------------------------------------------")
if seller_pnl < 0:
    print(f"-> NET SELLER LOSS AT MATURITY:           {abs(seller_pnl):.2f} USD")
else:
    print(f"-> NET SELLER PROFIT AT MATURITY:         {seller_pnl:.2f} USD")
print(f"==========================================================")


# save data
basket_T_np = basket_T_simulated.cpu().numpy()
trajectories_np = trajectories.cpu().numpy()

basket_real_trajectory = np.dot(asset_data_y2.values, w)

np.savez("results.npz", 
         simulations=basket_T_np, 
         K=K, 
         real_value=basket_T_real, 
         call_price=call_price,
         simulated_trajectories=trajectories_np,
         real_trajectory=basket_real_trajectory)

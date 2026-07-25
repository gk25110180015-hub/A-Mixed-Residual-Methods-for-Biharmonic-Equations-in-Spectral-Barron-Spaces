import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('hyperparam_results.csv')

df = df[df['random_seed'].between(40, 49)]
df = df[df['HIDDEN_FEATURES'].between(51, 5000)]

grouped = df.groupby('HIDDEN_FEATURES')['combined_err'].agg(['mean', 'std']).reset_index()
grouped = grouped.sort_values('HIDDEN_FEATURES')

x = grouped['HIDDEN_FEATURES']
y_mean = grouped['mean']
y_std = grouped['std']

y_upper = y_mean + 0.5*y_std
y_lower = y_mean - 0.5*y_std

plt.figure(figsize=(10, 7))

plt.plot(x, y_mean, '-o', label='Mean', color='blue')

plt.plot(x, y_upper, '--', label='Mean + 0.5Std', color='blue', alpha=0.7)
plt.plot(x, y_lower, '--', label='Mean - 0.5Std', color='blue', alpha=0.7)


x_first = x.iloc[0]
x_last = x.iloc[-1]
y_last = y_mean.iloc[-1]

x_ref = np.linspace(x_first, x_last, 100)
y_ref = y_last * (x_ref / x_last)**(-0.5)

plt.plot(x_ref, y_ref, '-.', color='red', label='Slope -1/2 Reference')

plt.xscale('log', base=10)
plt.yscale('log', base=10)


plt.xlabel('Width')
plt.ylabel('Total Error')


plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)


plt.savefig('error-width.png')

import pandas as pd
from scipy.stats import spearmanr
df=pd.read_csv('results_new_bn_newval_test.csv')
print(spearmanr(df['val'],df['test']))
import matplotlib.pyplot as plt
plt.scatter(df['val'],df['test'])
plt.show()
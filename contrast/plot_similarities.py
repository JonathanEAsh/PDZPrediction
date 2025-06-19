import pandas as pd
import os
import matplotlib.pyplot as plt
for files in os.listdir('sim_df/'):
	df = pd.read_csv('sim_df/'+files)
	pos=[]
	neg=[]
	for a, b in zip(df['similarity'], df['bind']):
		if b == 0:
			neg.append(a)
		else:
			pos.append(a)
	plt.hist(pos, alpha=0.5, label='positive', bins=100)
	plt.hist(neg, alpha=0.5, label='negative', bins=100)
	plt.legend()
	plt.show()
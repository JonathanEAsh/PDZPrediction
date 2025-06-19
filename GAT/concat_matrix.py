import pandas as pd
import os
df=pd.read_csv('matrices_bi_4mer_30_tote_sasa_ss/dist_ie_matrix_0.csv')
print(len(df['name']))
for files in os.listdir('matrices_bi_4mer_30_tote_sasa_ss/'):
	if files != 'dist_ie_matrix_0.csv':
		df2=pd.read_csv('matrices_bi_4mer_30_tote_sasa_ss/'+files)
		df=pd.concat([df,df2])
		print(len(df['name']))
df.to_csv('dist_ie_matrix_bi_4mer_30_tote_sasa_ss.csv', index=False)

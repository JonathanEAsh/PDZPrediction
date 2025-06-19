import pandas as pd
import statistics
cats = ['new_pep_pdz','new_pep_pep','new_pdz_pdz','new_pdz_pep','new_j_pdz','new_j_pep']
df=pd.read_csv('all_stats_self_cross_attention_newload_dict.csv')
new_mean_val=[]
for a, b, c, d, e, f in zip(df['new_pep_pdz'], df['new_pep_pep'], df['new_pdz_pdz'], df['new_pdz_pep'],df['new_j_pdz'], df['new_j_pep']):
	new_mean_val.append(statistics.mean([a,b,c,d,e,f]))
df['new_mean_val']=new_mean_val
df=df.sort_values(by=['new_mean_val'], ascending=False)
df.to_csv('all_stats_self_cross_attention_newload_dict_meanval.csv',index=False)
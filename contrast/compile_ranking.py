import os
import pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
names=[]
pep_pdz=[]
pep_pep=[]
pdz_pdz=[]
pdz_pep=[]
j_pdz=[]
j_pep=[]
tr_pdz=[]
tr_pep=[]
for files in os.listdir('ranking_results/'):
	with open('ranking_results/'+files) as f:
		x = f.readlines()[0].strip()
		sp = x.split(',')
		names.append(files.replace('.txt',''))
		pep_pdz.append(float(sp[0]))
		pep_pep.append(float(sp[1]))
		pdz_pdz.append(float(sp[2]))
		pdz_pep.append(float(sp[3]))
		j_pep.append(float(sp[4]))
		j_pdz.append(float(sp[5]))
		tr_pdz.append(float(sp[6]))
		tr_pep.append(float(sp[7]))

base_name='self_attention_multifc_newload_dict_redo'
df=pd.DataFrame(zip(names, pep_pdz, pep_pep, pdz_pdz, pdz_pep, j_pdz, j_pep, tr_pdz, tr_pep),\
 columns=['name','pep_pdz','pep_pep','pdz_pdz','pdz_pep','j_pdz','j_pep','tr_pdz','tr_pep'])
df.to_csv('ranking_stats_'+base_name+'.csv',index=False)
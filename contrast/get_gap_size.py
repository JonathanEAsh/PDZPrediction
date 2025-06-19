import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, roc_curve, auc, roc_auc_score, mean_absolute_error, matthews_corrcoef, balanced_accuracy_score
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
import pickle
import matplotlib.pyplot as plt
import argparse
import statistics
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt
import os

def remove_outliers_robust_zscore(data, threshold=2):
	df2 = pd.DataFrame(zip(data), columns=['n1'])
	z = np.abs(stats.zscore(df2))
	outlier_indices = np.where(z > threshold)[0]
	no_outliers = df2.drop(outlier_indices)
	return list(no_outliers['n1'])
df = pd.read_csv('all_stats_self_attention_multifc_newload_dict.csv')
pep_gap_list=[]
pdz_gap_list=[]
joint_gap_list=[]
train_gap_list=[]
ctr=0
for files in df['name']:
	print('MODEL '+str(ctr)+' OUT OF '+str(len(df['name'])))
	model = files.replace('.pt','')
	# PEPTIDE
	print('PEPTIDE')
	df3=pd.read_csv('sim_df/'+model+'_pep.csv')
	bind_sim=[]
	nonbind_sim=[]
	for a, b in zip(df3['similarity'], df3['bind']):
		if b == 1:
			bind_sim.append(a)
		else:
			nonbind_sim.append(a)

	nonbind_sim = remove_outliers_robust_zscore(nonbind_sim)
	bind_sim = remove_outliers_robust_zscore(bind_sim)
	pep_gap = min(bind_sim) - max(nonbind_sim)
	pep_gap_list.append(pep_gap)
	# PDZ
	print('PDZ')
	df3=pd.read_csv('sim_df/'+model+'_pdz.csv')
	bind_sim=[]
	nonbind_sim=[]
	for a, b in zip(df3['similarity'], df3['bind']):
		if b == 1:
			bind_sim.append(a)
		else:
			nonbind_sim.append(a)

	nonbind_sim = remove_outliers_robust_zscore(nonbind_sim)
	bind_sim = remove_outliers_robust_zscore(bind_sim)
	pdz_gap = min(bind_sim) - max(nonbind_sim)
	pdz_gap_list.append(pdz_gap)
	# JOINT
	print('JOINT')
	df3=pd.read_csv('sim_df/'+model+'_joint.csv')
	bind_sim=[]
	nonbind_sim=[]
	for a, b in zip(df3['similarity'], df3['bind']):
		if b == 1:
			bind_sim.append(a)
		else:
			nonbind_sim.append(a)

	nonbind_sim = remove_outliers_robust_zscore(nonbind_sim)
	bind_sim = remove_outliers_robust_zscore(bind_sim)
	j_gap = min(bind_sim) - max(nonbind_sim)
	joint_gap_list.append(j_gap)
	# TRAIN
	print('TRAIN')
	df3=pd.read_csv('sim_df/'+model+'_train.csv')
	bind_sim=[]
	nonbind_sim=[]
	for a, b in zip(df3['similarity'], df3['bind']):
		if b == 1:
			bind_sim.append(a)
		else:
			nonbind_sim.append(a)

	nonbind_sim = remove_outliers_robust_zscore(nonbind_sim)
	bind_sim = remove_outliers_robust_zscore(bind_sim)
	tr_gap = min(bind_sim) - max(nonbind_sim)
	train_gap_list.append(tr_gap)
	ctr+=1
df['pep_gap']=pep_gap_list
df['pdz_gap']=pdz_gap_list
df['j_gap']=joint_gap_list
df['tr_gap']=train_gap_list
df.to_csv('all_stats_self_attention_multifc_newload_dict_gap.csv',index=False)
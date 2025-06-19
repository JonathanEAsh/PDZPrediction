import os
import pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
names=[]
pep=[]
pdz=[]
joint=[]
mean_val=[]
train=[]
for files in os.listdir('classifier_results/'):
	with open('classifier_results/'+files) as f:
		x = f.readlines()[0].strip()
		sp = x.split(',')
		names.append(files.replace('.txt',''))
		pep.append(float(sp[0]))
		pdz.append(float(sp[1]))
		joint.append(float(sp[2]))
		mean_val.append(round((float(sp[0])+float(sp[1])+float(sp[2]))/3,3))
		train.append(float(sp[3]))
base_name='self_attention_multifc_newload_dict_redo'
df=pd.DataFrame(zip(names, pep, pdz, joint, train, mean_val), columns=['name','pep','pdz','joint','train','mean_val'])
df = df.sort_values(by=['mean_val'], ascending=False)
df.to_csv('classifier_stats_'+base_name+'.csv',index=False)
new_pep_diff=[]
new_pdz_diff=[]
new_j_diff=[]
new_tr_diff=[]
new_mean_diff=[]
df2=pd.read_csv('model_stats_'+base_name+'.csv')
for a in names:
	for b, c, d, e, f, g in zip(df2['name'], df2['val_diff_pep'], df2['val_diff_pdz'], df2['val_diff_j'], df2['train_diff'], df2['mean_val_diff']):
		if b == a:
			new_pep_diff.append(c)
			new_pdz_diff.append(d)
			new_j_diff.append(e)
			new_tr_diff.append(f)
			new_mean_diff.append(g)
			break
new_pep_pdz=[]
new_pep_pep=[]
new_pdz_pdz=[]
new_pdz_pep=[]
new_j_pdz=[]
new_j_pep=[]
new_tr_pdz=[]
new_tr_pep=[]
df2=pd.read_csv('ranking_stats_'+base_name+'.csv')
for a in names:
	for b, c, d, e, f, g, h, i, j in zip(df2['name'], df2['pep_pdz'], df2['pep_pep'], df2['pdz_pdz'], df2['pdz_pep'], \
		df2['j_pdz'], df2['j_pep'], df2['tr_pdz'], df2['tr_pep']):
		if b == a:
			new_pep_pdz.append(c)
			new_pep_pep.append(d)
			new_pdz_pdz.append(e)
			new_pdz_pep.append(f)
			new_j_pdz.append(g)
			new_j_pep.append(h)
			new_tr_pdz.append(i)
			new_tr_pep.append(j)
			break
df3=pd.DataFrame(zip(names, pep, pdz, joint, train, mean_val, new_pep_diff, new_pdz_diff, new_j_diff, new_tr_diff, new_mean_diff, \
	new_pep_pdz, new_pep_pep, new_pdz_pdz, new_pdz_pep, new_j_pdz, new_j_pep, new_tr_pdz, new_tr_pep), \
	columns=['name','pep_acc','pdz_acc','joint_acc','train_acc','mean_val_acc','pep_diff','pdz_diff','joint_diff','train_diff','mean_val_diff',\
	'new_pep_pdz', 'new_pep_pep', 'new_pdz_pdz', 'new_pdz_pep', 'new_j_pdz', 'new_j_pep', 'new_tr_pdz', 'new_tr_pep'])
df3 = df3.sort_values(by=['mean_val_diff'],ascending=False)
df3.to_csv('all_stats_'+base_name+'.csv',index=False)

# import matplotlib.pyplot as plt
# plt.scatter(train, new_tr_diff)
# plt.xlabel('val_mean_diff')
# plt.ylabel('val_mean_acc')
# plt.show()
print('TRAIN')
print(spearmanr(train, new_tr_diff))
print('PEPTIDE')
print(spearmanr(pep, new_pep_diff))
print('PDZ')
print(spearmanr(pdz, new_pdz_diff))
print('JOINT')
print(spearmanr(joint, new_j_diff))
print('MEAN VAL')
print(spearmanr(mean_val, new_mean_diff))
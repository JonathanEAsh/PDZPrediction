import os
import pandas as pd
ep=[]
bs=[]
lr=[]
temp=[]
heads_pdz=[]
heads_pep=[]
names=[]
val_p_pep=[]
val_n_pep=[]
val_diff_pep=[]
val_p_pdz=[]
val_n_pdz=[]
val_diff_pdz=[]
val_p_j=[]
val_n_j=[]
val_diff_j=[]
tr_p=[]
tr_n=[]
tr_diff=[]
mean_val_diff=[]
for files in os.listdir('model_out/'):
	with open('model_out/'+files) as f:
		x=f.readlines()[0].strip()
		hyper=files.split('_')
		stats=x.split(',')
		ep.append(int(hyper[1]))
		bs.append(int(hyper[2]))
		lr.append(float(hyper[3]))
		temp.append(float(hyper[4]))
		heads_pdz.append(int(hyper[5].replace('.txt','')))
		heads_pep.append(int(hyper[6].replace('.txt','')))
		names.append(files.replace('.txt',''))
		val_p_pep.append(float(stats[0]))
		val_n_pep.append(float(stats[1]))
		diff_pep=round(float(stats[0])-float(stats[1]),3)
		val_diff_pep.append(diff_pep)
		val_p_pdz.append(float(stats[2]))
		val_n_pdz.append(float(stats[3]))
		diff_pdz=round(float(stats[2])-float(stats[3]),3)
		val_diff_pdz.append(diff_pdz)
		val_p_j.append(float(stats[4]))
		val_n_j.append(float(stats[5]))
		diff_j=round(float(stats[4])-float(stats[5]),3)
		val_diff_j.append(diff_j)
		tr_p.append(float(stats[6]))
		tr_n.append(float(stats[7]))
		tr_diff.append(round(float(stats[6])-float(stats[7]),3))
		mean_val_diff.append(round((diff_pep + diff_pdz + diff_j)/3,3))
df=pd.DataFrame(zip(names, ep, bs, lr, temp, heads_pdz, heads_pep, val_p_pep, val_n_pep, \
	val_p_pdz, val_n_pdz, val_p_j, val_n_j, tr_p, tr_n, val_diff_pep, val_diff_pdz, val_diff_j, tr_diff, mean_val_diff), \
columns=['name','epochs','bs','lr','loss_temp','attention_heads_pdz','attention_heads_pep','val_pos_pep','val_neg_pep','val_pos_pdz',\
'val_neg_pdz','val_pos_j','val_neg_j','train_pos','train_neg','val_diff_pep','val_diff_pdz','val_diff_j','train_diff','mean_val_diff'])
df = df.sort_values(by=['mean_val_diff'], ascending=False)
df.to_csv('model_stats_self_attention_multifc_newload_dict_redo.csv',index=False)

import pandas as pd
import matplotlib.pyplot as plt
feats = ['pep_acc','pdz_acc','joint_acc','train_acc','mean_val_acc','pep_diff','pdz_diff','joint_diff','train_diff','mean_val_diff',\
'new_pep_pdz','new_pep_pep','new_pdz_pdz','new_pdz_pep','new_j_pdz','new_j_pep','new_tr_pdz','new_tr_pep']
# df1=pd.read_csv('all_stats_self_attention_newload_dict.csv')
# #df2=pd.read_csv('all_stats_self_attention_multifc_newload_dict.csv')
# df2=pd.read_csv('all_stats_cross_attention_newload_dict.csv')
# df3=pd.read_csv('all_stats_self_cross_attention_newload_dict.csv')

# for a in feats:
# 	plt.hist(df1[a], alpha=0.5, label='self attn', bins=30)
# 	plt.hist(df2[a], alpha=0.5, label='self attn multifc', bins=30)
# 	plt.hist(df3[a], alpha=0.5, label='self cross attn', bins=30)
# 	plt.xlabel(a)
# 	plt.ylabel('Model Count')
# 	plt.title(a + ' for matrix and dictionary\ndata loading strategies')
# 	plt.legend()
# 	plt.savefig('model_stat_plots/'+a+'.png')
# 	plt.close()

base_names = ['self_attention','cross_attention','self_cross_attention','self_attention_multifc','self_attention_multifc_relu']
real_names = ['Self Attention','Cross Attention','Self + Cross\nAttention', 'Self Attention\nw/ MLP','Self Attention\nw/ MLP\n+ Activation']
feats = ['new_mean_val']
md={}

# for a in feats:
# 	md={}
# 	for b in base_names:
# 		md[b]=list(pd.read_csv('all_stats_'+b+'_newload_dict.csv')[a])
# 	fig, ax = plt.subplots(layout='constrained')
# 	ax.violinplot(md.values(), showmedians=True)
# 	ax.set_xticks(ticks = [x + 1 for x in range(len(base_names))], labels=md.keys())
# 	plt.xticks(rotation=90)
# 	plt.title(a + ' Attention Mechanism Comparison', size=15)
# 	plt.xlabel('model_name', size=12)
# 	plt.ylabel(a, size=12)
# 	plt.savefig('attention_plots/violin/'+a+'.png')
# 	plt.close()
for a in feats:
	names=[]
	vals=[]
	for b in base_names:
		names.append(real_names[base_names.index(b)])
		if b == 'self_attention_multifc':
			vals.append(round(max(list(pd.read_csv('all_stats_'+b+'_newload_dict_redo_meanval.csv')[a])),2))
		else:
			vals.append(round(max(list(pd.read_csv('all_stats_'+b+'_newload_dict_meanval.csv')[a])),2))
	fig, ax = plt.subplots(layout='constrained')
	rect = ax.bar(names, vals, edgecolor='black',color='blue')
	ax.bar_label(rect, fontsize=15)
	ax.set_ylim((0.55,0.8))
	ax.set_xticks(names)
	ax.set_xticklabels(names, fontsize=15, rotation=90)
	ax.set_yticks([0.6, 0.7])
	ax.set_yticklabels([0.6, 0.7], fontsize=15)
	#plt.title(a + ' Attention Mechanism Comparison', size=15)
	#plt.xlabel('model_name', size=12)
	plt.ylabel('Average Ranking\nAccuracy', size=20)
	plt.savefig('meanval_attention_plot.png')
	plt.show()
# for a, b in zip(df['hamming_distance_last4'], df['noise_factor']):
# 	md[b].append(a/4)
# fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(10,10))
# ax[0][0].boxplot(md.values())
# ax[0][1].violinplot(md.values())
# for a in ax[0]:
# 	a.set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys())
# 	a.set_xlabel('noise_factor')
# 	a.set_ylabel('percent_mutated_last4')
# 	a.set_title('peptide blosum score vs noise factor')
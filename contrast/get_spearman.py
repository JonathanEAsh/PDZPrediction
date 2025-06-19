from scipy.stats import spearmanr
import pandas as pd
import matplotlib.pyplot as plt
all_metrics=['pep_acc','pdz_acc','joint_acc','train_acc','mean_val_acc','pep_diff','pdz_diff','joint_diff','train_diff','mean_val_diff',\
	'new_pep_pdz', 'new_pep_pep', 'new_pdz_pdz', 'new_pdz_pep', 'new_j_pdz', 'new_j_pep', 'new_tr_pdz', 'new_tr_pep',\
	'pep_gap','pdz_gap','joint_gap','train_gap']
base_names = ['self_attention_multifc']
md={}
for b in base_names:
	print('$$$$$$$$$$$$$$$$$$')
	print(b)
	all_corr=[]
	cur_df = pd.read_csv('all_stats_'+b+'_newload_dict_gap.csv')
	tried=[]
	for c in all_metrics:
		if '_diff' in c:
			cur_met1=c
			base = c.split('_')[0]
			for d in all_metrics:
				if '_gap' in d and d.split('_')[0]==base:
					cur_met2=d
					name = c + "_" + d
					if name not in tried:
						tried.append(name)
						tried.append(d+'_'+c)	
						all_corr.append(spearmanr(cur_df[cur_met1], cur_df[cur_met2]).statistic)
	# plt.hist(all_corr, bins=30)
	# plt.title(b+' spearman values')
	# plt.savefig('spearman_plots/'+b+'.png')
	# plt.close()
	md[b] = all_corr
print(tried)
fig, ax = plt.subplots(figsize=(8,8))
ax.violinplot(md.values(), showmedians=True)
ax.set_xticks(ticks = [x + 1 for x in range(len(base_names))], labels=md.keys())
plt.title('Spearman Between Ranking and Difference', size=15)
plt.xlabel('model_name', size=12)
plt.ylabel('Spearman Correlation', size=12)
plt.savefig('spearman_plots/acc_diff.png')
plt.show()

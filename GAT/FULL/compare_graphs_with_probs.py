import pandas as pd
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, accuracy_score, f1_score, average_precision_score, auc, roc_curve
import os
import matplotlib.pyplot as plt
def calc_metric(true, pred, prob):
	#score = round(100 * balanced_accuracy_score(true, pred),1)
	#score = round(matthews_corrcoef(true, pred),2)
	#score = round(100 * accuracy_score(true, pred),1)
	#score = round(f1_score(true, pred), 2)
	#score = round(average_precision_score(true, prob),2)
	fpr, tpr, thresholds = roc_curve(true, prob)
	score = round(auc(fpr, tpr), 2)
	return score


md = {'all':[],'gat':[],'gcn':[],'sage':[]}
sets = ['val','test']
for a in sets:
	for files in os.listdir('prob_df'):
		if a in files:
			cur_type = files.split('_')[-1].replace('.csv','')
			df = pd.read_csv('prob_df/'+files)
			true = df['class']
			pred = df['pred']
			prob = df['b_prob']
			score = calc_metric(true, pred, prob)
			md[cur_type].append(score)
print(md)
# big = []
# for a in sets:
# 	temp = []
# 	for keys, values in md.items():
# 		temp.append(values)
# colors = ['blue','orange','green','grey','red','sienna']

# xpos = [0,1]
# fig, ax = plt.subplots(layout='constrained')
# b1 = ax.bar(xpos, md['all'], width=0.2, color=colors[0], edgecolor='black', label='Ensemble')
# #ax.bar_label(b1, fontsize=12)
# b2 = ax.bar([i+0.2 for i in xpos], md['gat'], width=0.2, color=colors[1], edgecolor='black', label='GAT')
# ax.bar_label(b2, fontsize=18)
# b3 = ax.bar([i+0.4 for i in xpos], md['gcn'], width=0.2, color=colors[2], edgecolor='black', label='GCN')
# #ax.bar_label(b3, fontsize=12)
# b4 = ax.bar([i+0.6 for i in xpos], md['sage'], width=0.2, color=colors[3], edgecolor='black', label='GraphSAGE')
# #ax.bar_label(b4, fontsize=12)

# ax.set_xticks([i+0.3 for i in xpos])
# ax.set_xticklabels(['Validation Set','Test Set'], fontsize=20)
# ax.set_ylim([40,90])
# ax.set_yticks([50,60,70,80])
# ax.set_yticklabels([50,60,70,80], fontsize=18)
# ax.set_ylabel('Balanced Accuracy',fontsize=25)

# plt.legend(fontsize=16)
# plt.savefig('new_ablation.png')
# plt.show()

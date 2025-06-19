import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import numpy as np
# names = ['results_new_bn_newval_test_leaky.csv','results_new_bn_newval_test_leaky_onlygat.csv',\
# 'results_new_bn_newval_test_leaky_onlygcn.csv','results_new_bn_newval_test_leaky_onlysage.csv',\
# 'results_new_bn_newval_test_leaky_3layer.csv','results_new_bn_newval_test_leaky_3layer_onlygat.csv',\
# 'results_new_bn_newval_test_leaky_3layer_onlygcn.csv', 'results_new_bn_newval_test_leaky_3layer_onlysage.csv']
# new_names = ['7layer_all','7layer_onlygat','7layer_onlygcn','7layer_onlysage',\
# '3layer_all','3layer_onlygat','3layer_onlygcn','3layer_onlysage']

names = ['results_new_bn_newval_test_leaky_3layer.csv','results_new_bn_newval_test_leaky_3layer_onlygat.csv',\
'results_new_bn_newval_test_leaky_3layer_onlygcn.csv', 'results_new_bn_newval_test_leaky_3layer_onlysage.csv']
new_names = ['Ensemble','GAT','GCN','GraphSAGE']


# train_acc = []
# val_acc = []
# test_acc = []
# for a in names:
# 	print(a)
# 	# print(max(df['val']))
# 	# print(max(df['test']))
# 	df = pd.read_csv(a)
# 	# df = df.sort_values(by=['val'], ascending=False)
# 	# df.reset_index(drop=True, inplace=True)
# 	# print('$$$ SORT BY VAL $$$')
# 	# train = round(df['train'][0]*100,2)
# 	# val = round(df['val'][0]*100,2)
# 	# test = round(df['test'][0]*100,2)
# 	# train_acc.append(train)
# 	# val_acc.append(val)
# 	# test_acc.append(test)
# 	# print(round(df['val'][0]*100,3))
# 	# print(round(df['test'][0]*100,3))
# 	df = df.sort_values(by=['test'], ascending=False)
# 	df.reset_index(drop=True, inplace=True)
# 	print('$$$ SORT BY TEST $$$')
# 	train = round(df['train'][0]*100,2)
# 	val = round(df['val'][0]*100,2)
# 	test = round(df['test'][0]*100,2)
# 	train_acc.append(train)
# 	val_acc.append(val)
# 	test_acc.append(test)
# 	print(round(df['val'][0]*100,3))
# 	print(round(df['test'][0]*100,3))
# f, ax = plt.subplots(layout='constrained', figsize=(10,8))
# xpos = [x for x in range(len(val_acc))]
# bars_tr = ax.bar(xpos, train_acc, color='green', width=0.2, label='Training Set')
# ax.bar_label(bars_tr)
# bars_val = ax.bar([i+0.25 for i in xpos], val_acc, color='red', width=0.2, label='Validation Set')
# ax.bar_label(bars_val)
# bars_test = ax.bar([i+0.5 for i in xpos], test_acc, color='blue', width=0.2, label='Test Set')
# ax.bar_label(bars_test)

# ax.set_ylim(40)
# ax.set_xticks([i+0.25 for i in xpos])
# ax.set_xticklabels(new_names, rotation=45)
# plt.title('Top Model Performance Sorted By Test Set Accuracy')
# plt.xlabel('Model Name')
# plt.ylabel('Balanced Accuracy')
# plt.legend(bbox_to_anchor=(1.1,1.04),loc='upper right')
# plt.savefig('model_performance_bytest.png')
# plt.show()
spearman = []
pearson = []
for a, b in zip(names, new_names):
	print(a)
	df = pd.read_csv(a)
	sp, _ = spearmanr(df['val'], df['test'])
	spearman.append(round(sp,2))
	ps, _ = pearsonr(df['val'], df['test'])
	pearson.append(round(ps,2))
	coeffs = np.polyfit(df['val'], df['test'], 1)
	line = np.poly1d(coeffs)
	plt.figure(layout='constrained')
	plt.scatter(df['val'], df['test'])
	plt.plot(df['val'], line(df['val']), 'r--', label='Pearson Correlation = '+str(round(ps,3)))
	print(sp)
	print(ps)
	#plt.title(b+' Test vs Validation Accuracy')
	plt.xlabel('Validation Accuracy', fontsize=20)
	plt.ylabel('Test Accuracy', fontsize=20)
	plt.xticks(fontsize=18)
	plt.yticks(fontsize=18)
	plt.legend(fontsize=18)
	plt.savefig('model_acc_scatter/'+b+'.png')
	plt.close()
f, ax = plt.subplots(layout='constrained', figsize=(10,10))
xpos = [x for x in range(len(spearman))]
bars_sp = ax.bar(xpos, spearman, color='red', width=0.3, label='Spearman',edgecolor='black')
ax.bar_label(bars_sp, fontsize=16)
bars_ps = ax.bar([i+0.4 for i in xpos], pearson, color='blue', width=0.3, label='Pearson',edgecolor='black')
ax.bar_label(bars_ps, fontsize=16)

ax.set_xticks([i+0.2 for i in xpos])
ax.set_xticklabels(new_names, fontsize=18)
ax.set_yticks([0.2,0.4,0.6,0.8,1.0])
ax.set_yticklabels([0.2,0.4,0.6,0.8,1.0], fontsize=18)
#plt.title('Validation and Test Set Accuracy Correlation\nAcross All Hyperparameter Combinations')
plt.xlabel('Model Name',fontsize=20)
plt.ylabel('Correlation',fontsize=20)
plt.legend(bbox_to_anchor=(1.1,1.04),loc='upper right',fontsize=22)
plt.savefig('model_correlation_val_test.png')
plt.show()
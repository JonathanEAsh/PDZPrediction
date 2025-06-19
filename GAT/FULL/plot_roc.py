import pandas as pd
import sklearn.metrics as metrics
import matplotlib.pyplot as plt
import os
for files in os.listdir('prob_df/'):

	df = pd.read_csv('prob_df/'+files)
	fpr, tpr, threshold = metrics.roc_curve(df['class'], df['b_prob'])
	roc_auc = metrics.auc(fpr, tpr)

	fig, ax =plt.subplots(layout='constrained')
	ax.set_title(files.replace('.csv','')+' ROC Curve')
	ax.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
	ax.legend(loc = 'lower right', fontsize=20)
	ax.plot([0, 1], [0, 1],'r--')
	# plt.xlim([0, 1])
	# plt.ylim([0, 1])
	ax.set_xticks([0, 0.5, 1.0])
	ax.set_xticklabels([0, 0.5, 1.0], fontsize=20)
	ax.set_yticks([0, 0.5, 1.0])
	ax.set_yticklabels([0, 0.5, 1.0], fontsize=20)
	ax.set_ylabel('True Positive Rate',fontsize=25)
	ax.set_xlabel('False Positive Rate',fontsize=25)
	plt.savefig('roc_plots/'+files.replace('.csv','.png'))
	plt.close()
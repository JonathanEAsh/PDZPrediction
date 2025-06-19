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
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str)
args = parser.parse_args()
model = args.model_name
# PEPTIDE
print('PEPTIDE')
df=pd.read_csv('sim_df/'+model+'_pep.csv')
X=[]
y=[]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for a, b in zip(df['similarity'], df['bind']):
	X.append(float(a))
	y.append(int(b))
X = np.array(X)
y = np.array(y)
X = X.reshape(-1,1)
print(X.shape)
best_pep_acc=0
for train_index, test_index in skf.split(X, y):
	x_train_fold, x_test_fold = X[train_index], X[test_index]
	y_train_fold, y_test_fold = y[train_index], y[test_index]
	clf = RandomForestClassifier()
	clf.fit(x_train_fold, y_train_fold)
	y_pred = clf.predict(x_test_fold)
	#score = matthews_corrcoef(y_test_fold, y_pred)
	score = balanced_accuracy_score(y_test_fold, y_pred)
	#if score > best_pep_acc:
	#	best_pep_acc = score
	best_pep_acc += score
best_pep_acc = best_pep_acc / 10
# PDZ
print('PDZ')
df=pd.read_csv('sim_df/'+model+'_pdz.csv')
X=[]
y=[]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for a, b in zip(df['similarity'], df['bind']):
	X.append(float(a))
	y.append(int(b))
X = np.array(X)
y = np.array(y)
X = X.reshape(-1,1)
print(X.shape)
best_pdz_acc=0
for train_index, test_index in skf.split(X, y):
	x_train_fold, x_test_fold = X[train_index], X[test_index]
	y_train_fold, y_test_fold = y[train_index], y[test_index]
	clf = RandomForestClassifier()
	clf.fit(x_train_fold, y_train_fold)
	y_pred = clf.predict(x_test_fold)
	#score = matthews_corrcoef(y_test_fold, y_pred)
	score = balanced_accuracy_score(y_test_fold, y_pred)
	#if score > best_pdz_acc:
	#	best_pdz_acc = score
	best_pdz_acc += score
best_pdz_acc = best_pdz_acc / 10
# JOINT
print('JOINT')
df=pd.read_csv('sim_df/'+model+'_joint.csv')
X=[]
y=[]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for a, b in zip(df['similarity'], df['bind']):
	X.append(float(a))
	y.append(int(b))
X = np.array(X)
y = np.array(y)
X = X.reshape(-1,1)
print(X.shape)
best_joint_acc=0
for train_index, test_index in skf.split(X, y):
	x_train_fold, x_test_fold = X[train_index], X[test_index]
	y_train_fold, y_test_fold = y[train_index], y[test_index]
	clf = RandomForestClassifier()
	clf.fit(x_train_fold, y_train_fold)
	y_pred = clf.predict(x_test_fold)
	#score = matthews_corrcoef(y_test_fold, y_pred)
	score = balanced_accuracy_score(y_test_fold, y_pred)
	# if score > best_joint_acc:
	# 	best_joint_acc = score
	best_joint_acc += score
best_joint_acc = best_joint_acc / 10
# TRAIN
print('TRAIN')
df=pd.read_csv('sim_df/'+model+'_train.csv')
X=[]
y=[]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for a, b in zip(df['similarity'], df['bind']):
	X.append(float(a))
	y.append(int(b))
X = np.array(X)
y = np.array(y)
X = X.reshape(-1,1)
print(X.shape)
best_train_acc=0
for train_index, test_index in skf.split(X, y):
	x_train_fold, x_test_fold = X[train_index], X[test_index]
	y_train_fold, y_test_fold = y[train_index], y[test_index]
	clf = RandomForestClassifier()
	clf.fit(x_train_fold, y_train_fold)
	y_pred = clf.predict(x_test_fold)
	#score = matthews_corrcoef(y_test_fold, y_pred)
	score = balanced_accuracy_score(y_test_fold, y_pred)
	#if score > best_train_acc:
	#	best_train_acc = score
	best_train_acc += score
best_train_acc = best_train_acc / 10
with open('classifier_results/'+model+'.txt','w') as f:
	f.write(str(round(best_pep_acc,3))+','+str(round(best_pdz_acc,3))+','+str(round(best_joint_acc,3))+','+str(round(best_train_acc,3)))
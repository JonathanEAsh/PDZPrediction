import pandas as pd
import random
df = pd.read_csv('../structure_database_stats_binder_kd_nodupe.csv')
pdz_list = []
with open('all_pdz_seqs_nr.fa') as f:
	for x in f:
		if '>' in x:
			if x.replace('>','').strip() not in pdz_list:
				pdz_list.append(x.replace('>','').strip())
pep_list=[]
with open('all_pep_seqs_nr.fa') as f:
	for x in f:
		if '>' in x:
			if x.replace('>','').strip() not in pep_list:
				pep_list.append(x.replace('>','').strip())
# print(pdz_list)
# print(pep_list)
print(len(pdz_list))
print(len(pep_list))
random.shuffle(pdz_list)
random.shuffle(pep_list)
pdz_test=pdz_list[0:round(len(pdz_list)/10)]
pep_test=pep_list[0:round(len(pep_list)/10)]
print(len(pep_test))
full_names=[]
full_bind=[]
train_names=[]
train_bind=[]
test_names_pep=[]
test_bind_pep=[]
test_names_pdz=[]
test_bind_pdz=[]
test_names_joint=[]
test_bind_joint=[]
for a, b in zip(df['ID'], df['binder']):
	cur_pep = a.split('_')[2]
	cur_pdz = a.split('_')[0]+'_'+a.split('_')[1]
	full_names.append(a)
	full_bind.append(b)
	if cur_pep in pep_test and cur_pdz in pdz_test:
		test_names_joint.append(a)
		test_bind_joint.append(b)
	elif cur_pep in pep_test:
		test_names_pep.append(a)
		test_bind_pep.append(b)
	elif cur_pdz in pdz_test:
		test_names_pdz.append(a)
		test_bind_pdz.append(b)
	else:
		train_names.append(a)
		train_bind.append(b)
print(len(train_names))
print(len(test_names_pep))
print(len(test_names_pdz))
print(len(test_names_joint))
ctr=0
for a in train_names:
	if int(a.split('_')[3])==1:
		ctr+=1
print('Train Set Positives')
print(ctr/len(train_names))
ctr=0
for a in test_names_pep:
	if int(a.split('_')[3])==1:
		ctr+=1
print('Test Pep Set Positives')
print(ctr/len(test_names_pep))
ctr=0
for a in test_names_pdz:
	if int(a.split('_')[3])==1:
		ctr+=1
print('Test PDZ Set Positives')
print(ctr/len(test_names_pdz))
ctr=0
for a in test_names_joint:
	if int(a.split('_')[3])==1:
		ctr+=1
print('Test Joint Set Positives')
print(ctr/len(test_names_joint))

# df_tr = pd.DataFrame(zip(train_names, train_bind), columns=['ID','binder'])
# df_tr.to_csv('profaff_train.csv',index=False)
# df_te_p = pd.DataFrame(zip(test_names_pep, test_bind_pep), columns=['ID','binder'])
# df_te_p.to_csv('profaff_test_pep.csv',index=False)
# df_te_pdz = pd.DataFrame(zip(test_names_pdz, test_bind_pdz), columns=['ID','binder'])
# df_te_pdz.to_csv('profaff_test_pdz.csv',index=False)
# df_te_j = pd.DataFrame(zip(test_names_joint, test_bind_joint), columns=['ID','binder'])
# df_te_j.to_csv('profaff_test_joint.csv',index=False)
df_te_j = pd.DataFrame(zip(full_names, full_bind), columns=['ID','binder'])
df_te_j.to_csv('profaff_full.csv',index=False)
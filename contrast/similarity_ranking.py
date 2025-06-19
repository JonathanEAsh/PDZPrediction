import pandas as pd
import argparse
import statistics
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str)
args = parser.parse_args()
model = args.model_name

def compute_rankings(df):
	pdz_list=[]
	pep_list=[]
	for a in df['name']:
		cur_pdz = a.split('_')[0]+'_'+a.split('_')[1]
		cur_pep = a.split('_')[2]
		if cur_pdz not in pdz_list:
			pdz_list.append(cur_pdz)
		if cur_pep not in pep_list:
			pep_list.append(cur_pep)
	#ORIENT INTERACTIONS PDZ-WISE
	pdz_ranks=[]
	for pdzs in pdz_list:
		#print(pdzs)
		sims=[]
		pos_ind=[]
		neg_ind=[]
		ctr=0
		for a, b, c in zip(df['name'], df['similarity'], df['bind']):
			cur_pdz = a.split('_')[0]+'_'+a.split('_')[1]
			#print(cur_pdz)
			if cur_pdz == pdzs:
				sims.append(b)
				if int(c) == 1:
					pos_ind.append(ctr)
				else:
					neg_ind.append(ctr)
				ctr+=1
		if len(pos_ind) > 0 and len(neg_ind) > 0:
			#print(pos_ind)
			#print(neg_ind)
			good_ctr=0
			bad_ctr=0
			for i in pos_ind:
				for j in neg_ind:
					sim_pos = sims[i]
					sim_neg = sims[j]
					if sim_pos > sim_neg:
						good_ctr+=1
					else:
						bad_ctr+=1
			pdz_ranks.append(good_ctr / (good_ctr + bad_ctr))
	pdz_acc = statistics.mean(pdz_ranks)

	#ORIENT INTERACTIONS PEPTIDE-WISE
	pep_ranks=[]
	for peps in pep_list:
		#print(pdzs)
		sims=[]
		pos_ind=[]
		neg_ind=[]
		ctr=0
		for a, b, c in zip(df['name'], df['similarity'], df['bind']):
			cur_pep = a.split('_')[2]
			#print(cur_pdz)
			if cur_pep == peps:
				sims.append(b)
				if int(c) == 1:
					pos_ind.append(ctr)
				else:
					neg_ind.append(ctr)
				ctr+=1
		if len(pos_ind) > 0 and len(neg_ind) > 0:
			#print(pos_ind)
			#print(neg_ind)
			good_ctr=0
			bad_ctr=0
			for i in pos_ind:
				for j in neg_ind:
					sim_pos = sims[i]
					sim_neg = sims[j]
					if sim_pos > sim_neg:
						good_ctr+=1
					else:
						bad_ctr+=1
			pep_ranks.append(good_ctr / (good_ctr + bad_ctr))
	pep_acc = statistics.mean(pep_ranks)
	return pdz_acc, pep_acc

# PEPTIDE
print('PEPTIDE')
df=pd.read_csv('sim_df/'+model+'_pep.csv')
pep_acc_pdz, pep_acc_pep = compute_rankings(df)
print(pep_acc_pdz)
print(pep_acc_pep)
# PDZ
print('PDZ')
df=pd.read_csv('sim_df/'+model+'_pdz.csv')
pdz_acc_pdz, pdz_acc_pep = compute_rankings(df)
print(pdz_acc_pdz)
print(pdz_acc_pep)
# JOINT
print('JOINT')
df=pd.read_csv('sim_df/'+model+'_joint.csv')
j_acc_pdz, j_acc_pep = compute_rankings(df)
print(j_acc_pdz)
print(j_acc_pep)
# TRAIN
print('TRAIN')
df=pd.read_csv('sim_df/'+model+'_train.csv')
tr_acc_pdz, tr_acc_pep = compute_rankings(df)
print(tr_acc_pdz)
print(tr_acc_pep)
with open('ranking_results/'+model+'.txt','w') as f:
	f.write(str(round(pep_acc_pdz,3))+','+str(round(pep_acc_pep,3))+','+str(round(pdz_acc_pdz,3))+','+str(round(pdz_acc_pep,3))\
		+','+str(round(j_acc_pdz,3))+','+str(round(j_acc_pep,3))+','+str(round(tr_acc_pdz,3))+','+str(round(tr_acc_pep,3)))
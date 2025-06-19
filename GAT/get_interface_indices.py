import os
import pandas as pd
from pyrosetta import *
init()
from joey_utils import chain_selector, intergroup_selector, selector_intersection, find_atom_coords, get_distance
def get_distance_matrix(pose):
	matrix=[]
	for i in range(len(pose.chain_sequence(1))):
		temp=[]
		ref_coord=find_atom_coords(pose, i+1)
		for j in range(len(pose.chain_sequence(1)),len(pose.chain_sequence(1))+len(pose.chain_sequence(2))):
			target_coord=find_atom_coords(pose, j+1)
			temp.append(get_distance(ref_coord, target_coord))
		matrix.append([i+1,min(temp)])
	return matrix


df=pd.read_csv('../structure_database_stats_binder_kd.csv')
pdz_list=[]
for a in df['ID']:
	base=a.split('_')[0]+'_'+a.split('_')[1]
	if base not in pdz_list:
		pdz_list.append(base)
# print(len(pdz_list))
best_files={}
for a in pdz_list:
	temp=[]
	for b, c, d in zip(df['ID'],df['avg_pae'],df['binder']):
		if a in b and d == 1:
			temp.append([b, c])
	if len(temp)==0:
		for b, c, d in zip(df['ID'],df['avg_pae'],df['binder']):
			if a in b:
				temp.append([b, c])
	temp.sort(key=lambda x:x[1])
	
	# print(temp[0:5])
	print(a)
	best_files[a]=temp[0][0]
# print(best_files)
names=[]
seqs=[]
indices=[]
for a, b in best_files.items():
	pose=pose_from_pdb('../structure_database/'+b)
	seqs.append(pose.chain_sequence(1))
	matrix=get_distance_matrix(pose)
	matrix.sort(key=lambda x:x[1])
	ind=''
	for c in matrix[:30]:
		ind+=str(c[0])+","
	names.append(a)
	indices.append(ind[:-1])
df2=pd.read_csv('msa/conserved_indices_full.csv')
percentsbig=[]
for a, b in zip(names, indices):
	indices_to_check=[]
	for c in b.split(','):
		indices_to_check.append(int(c))
	percents=[]
	for c, d in zip(df2['name'],df2['percents']):
		if c==a:
			for e in indices_to_check:
				percents.append(float(d.split(',')[e-1]))
	pers=''
	for c in percents:
		pers+=str(c)+','
	percentsbig.append(pers[:-1])
df=pd.DataFrame(zip(names,indices,percentsbig, seqs),columns=['name','indices','percents','seqs'])
df.to_csv('interface_indices.csv',index=False)
	
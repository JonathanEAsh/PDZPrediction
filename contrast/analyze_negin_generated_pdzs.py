import pandas as pd
import os
from Bio import Align
from Bio.Align import substitution_matrices
aligner = Align.PairwiseAligner()
substitution_matrices.load()  
matrix = substitution_matrices.load("BLOSUM62")
aligner.substitution_matrix = matrix
# from pyrosetta import *
# from joey_utils import chain_selector, intergroup_selector, selector_intersection, find_atom_coords, get_distance
# init()
# import blosum as bl
# matrix = bl.BLOSUM(62)
df_pred = pd.read_csv('negin_pdz_generation_nr.csv')
df_og = pd.read_csv('profaff_test_pdz.csv')
md_prof = {}
bad = []
for a in df_og['ID']:
	sp = a.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	cur_pep = sp[2]
	cur_bind = int(sp[3])
	if not os.path.isfile('../GOLD_relax/'+cur_pdz+'.pdb'):
		bad.append(cur_pdz)
	if cur_bind == 1:
		if cur_pep not in md_prof.keys():
			md_prof[cur_pep] = [cur_pdz]
		else:
			md_prof[cur_pep].append(cur_pdz)
print(md_prof)
pdz_seqs={}
df_interface = pd.read_csv('all_pdz_interface_seqs.csv')
for a, b, c in zip(df_interface['name'], df_interface['seq'], df_interface['interface']):
	pdz_seqs[a]=[b, c]
# with open('all_pdz_seqs_nr.fa') as f:
# 	for x in f:
# 		if '>' in x:
# 			cur_pdz = x.strip().replace('>','')
# 		else:
# 			cur_seq = x.strip()
# 			if os.path.isfile('../GOLD_relax/'+cur_pdz+'.pdb'):
# 				pose = pose_from_pdb('../GOLD_relax/'+cur_pdz+'.pdb')
# 				cha = chain_selector('A')
# 				chb = chain_selector('B')
# 				interface_sel = selector_intersection(intergroup_selector(cha, chb),cha)
# 				interface = [i for i, x in enumerate(interface_sel.apply(pose)) if x == 1]
# 				print(interface)
# 				pdz_seqs[cur_pdz]=[cur_seq, interface]
# 			else:
# 				bad.append(cur_pdz)
md_pred = {}
for a, b, c in zip(df_pred['gen_pep_seq'], df_pred['seed_interaction'], df_pred['similarity']):
	sp = b.split('_')
	cur_pdz_name = sp[0]+'_'+sp[1]
	if cur_pdz_name not in bad:
		cur_pep = sp[2]
		cur_pdz = a
		cur_sim = c
		if cur_pep not in md_pred.keys():
			md_pred[cur_pep] = [[cur_pdz, cur_sim, cur_pdz_name]] #seed pdz
		else:
			md_pred[cur_pep].append([cur_pdz, cur_sim, cur_pdz_name])
print(len(md_pred['PDGEMMEVLI']))
md_pred_top = {}
for keys, values in md_pred.items():
	values.sort(key=lambda x:x[1], reverse=True)
	md_pred_top[keys]=values[:50]
print(len(md_pred_top['PDGEMMEVLI']))
print(len(md_prof['PDGEMMEVLI']))
print(md_prof['PDGEMMEVLI'])
print(bad)
md_pred_hamming = {}
for keys, values in md_pred_top.items():
	if keys in list(md_prof.keys()):
		temp = []
		prof_vals = md_prof[keys] #contains the binding pdzs (values) to the peptide (key)
		for a in values: # contains top-ranking de novo generated pdz seqs wrt the current peptide
			cur_gen_seq = a[0]
			# retrieve indices to compare at: 1 - get name 2 - get interface indices
			# 3 - iterate through native binding pdzs 4 - compare gen seq to native seqs at interface
			cur_pdz_name = a[2]
			if keys == 'PDGEMMEVLI':
				print(cur_pdz_name)
			if cur_pdz_name not in bad:
				cur_pdz_indices = pdz_seqs[cur_pdz_name][1]
				cur_pdz_interface_seq = ''.join([cur_gen_seq[int(i)] for i in cur_pdz_indices.split(',')])
				mut_list = []
				for b in prof_vals:
					if b not in bad and b != cur_pdz_name:
						nat_pdz_seq = pdz_seqs[b][0]
						nat_pdz_indices = pdz_seqs[b][1]
						nat_pdz_interface_seq = ''.join([nat_pdz_seq[int(i)] for i in nat_pdz_indices.split(',')])
						#score = aligner.score(cur_pdz_interface_seq, nat_pdz_interface_seq)
						score = aligner.score(cur_gen_seq, nat_pdz_seq)
						#best_score = aligner.score(nat_pdz_interface_seq, nat_pdz_interface_seq)
						best_score = aligner.score(nat_pdz_seq, nat_pdz_seq)
						mut_list.append([round(score/best_score,3), b, nat_pdz_interface_seq])
				if len(mut_list) > 0:
					mut_list.sort(key=lambda x:x[1], reverse=True)
					temp.append([cur_gen_seq, cur_pdz_name, mut_list[0][0], mut_list[0][1], mut_list[0][2], cur_pdz_interface_seq])
		temp.sort(key=lambda x:x[2], reverse=True)
		md_pred_hamming[keys]=temp
print(len(md_pred_hamming['PDGEMMEVLI']))
pep=[]
og_pdz=[]
gen_pdz=[]
scores=[]
prof_pdz=[]
nat_interface=[]
gen_interface=[]
b = []
for keys, values in md_pred_hamming.items():
	#print(keys)
	#print(len(values))
	if len(values) == 0:
		b.append(keys)
	for a in values:
		interaction = a[1]+'_'+keys+'_1_afd.pdb'
		if interaction in list(df_og['ID']): 
			pep.append(keys)
			gen_pdz.append(a[0])
			og_pdz.append(a[1])
			scores.append(a[2])
			prof_pdz.append(a[3])
			nat_interface.append(a[4])
			gen_interface.append(a[5])
print(b)
df=pd.DataFrame(zip(pep, og_pdz, gen_pdz, scores, prof_pdz, nat_interface, gen_interface), columns=['profaff_peptide','seed_pdz','gen_pdz','top_blosum_score','most_similar_profaff_pdz','nat_interface','gen_interface'])
df=df.sort_values(by=['top_blosum_score'], ascending=False)
#df.to_csv('negin_pdz_generation_profaff_similarity_fullscore.csv',index=False)
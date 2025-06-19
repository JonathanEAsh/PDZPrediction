import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
aligner = Align.PairwiseAligner()
substitution_matrices.load()  
matrix = substitution_matrices.load("BLOSUM62")
aligner.substitution_matrix = matrix
# import blosum as bl
# matrix = bl.BLOSUM(62)
md_prof = {}
df_og = pd.read_csv('profaff_test_pep.csv')
for a in df_og['ID']:
	sp = a.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	cur_pep = sp[2]
	cur_bind = int(sp[3])
	if cur_bind == 1:
		if cur_pdz not in md_prof.keys():
			md_prof[cur_pdz] = [cur_pep]
		else:
			md_prof[cur_pdz].append(cur_pep)
#print(md_prof)
df_pred = pd.read_csv('negin_peptide_generation_nr.csv')
md_pred = {}
for a, b, c in zip(df_pred['gen_pep_seq'], df_pred['seed_interaction'], df_pred['similarity']):
	sp = b.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	cur_pep = a
	cur_sim = c
	if cur_pdz not in md_pred.keys():
		md_pred[cur_pdz] = [[cur_pep, cur_sim]]
	else:
		md_pred[cur_pdz].append([cur_pep, cur_sim])
md_pred_top = {}
for keys, values in md_pred.items():
	values.sort(key=lambda x:x[1], reverse=True)
	md_pred_top[keys]=values[:50]
#print(md_pred_top)
# print(list(md_pred.keys())[0])
# print(list(md_pred_top.keys())[0])
# print(len(md_pred.keys()))
# print(len(md_pred_top.keys()))
# print(len(list(md_pred.values())[0]))
# print(len(list(md_pred_top.values())[0]))
md_pred_hamming = {}
for keys, values in md_pred_top.items():
	if keys in md_prof.keys():
		temp = []
		prof_vals = md_prof[keys]
		for a in values:
			cur_gen_seq = a[0]
			mut_list = []
			for b in prof_vals:
				nat_seq = b[-7:]
				score = aligner.score(cur_gen_seq, nat_seq)
				best_score = aligner.score(nat_seq, nat_seq)
				# score = 0
				# best_score = 0
				# for c, d in zip(b[-7:], cur_gen_seq):
				# 	score += matrix[c][d]
				# 	best_score += matrix[c][c]
				mut_list.append([round(score/best_score,3), b])
			mut_list.sort(key=lambda x:x[1], reverse=True)
			temp.append([cur_gen_seq, mut_list[0][0], mut_list[0][1]])
		temp.sort(key=lambda x:x[1], reverse=True)
		md_pred_hamming[keys]=temp
#print(md_pred_hamming)
pdz=[]
gen_pep=[]
scores=[]
prof_pep=[]
for keys, values in md_pred_hamming.items():
	print(keys)
	print(len(values))
	for a in values:
		pdz.append(keys)
		gen_pep.append(a[0])
		scores.append(a[1])
		prof_pep.append(a[2])
df=pd.DataFrame(zip(pdz, gen_pep, scores, prof_pep), columns=['PDZ','gen_pep','top_blosum_score','most_similar_profaff_pep'])
df=df.sort_values(by=['top_blosum_score'], ascending=False)
#df.to_csv('negin_peptide_generation_profaff_similarity.csv',index=False)
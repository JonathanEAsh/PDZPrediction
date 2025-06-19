import pandas as pd
# df_negin = pd.read_csv('negin_dataset.csv')
# df_pep = pd.read_csv('profaff_test_pep.csv')
# pdzs_negin=[]
# for a in df_negin['PDZ_peptide']:
# 	pdzs_negin.append(a.split('_')[0]+'_'+a.split('_')[1])
# pdzs_pep=[]
# for a in df_pep['ID']:
# 	pdzs_pep.append(a.split('_')[0]+'_'+a.split('_')[1])
# pdzs_filtered=[]
# for a in pdzs_negin:
# 	if a in pdzs_pep:
# 		pdzs_filtered.append(a)
# filtered_seqs=[]
# for a in df_negin['PDZ_peptide']:
# 	pdz_name = a.split('_')[0]+'_'+a.split('_')[1]
# 	if pdz_name in pdzs_filtered:
# 		filtered_seqs.append(a)
# df_negin_filter = pd.DataFrame(zip(filtered_seqs),columns=['PDZ_peptide'])
# df_negin_filter.to_csv('negin_dataset_filter.csv',index=False)
df_negin = pd.read_csv('negin_dataset.csv')
df_pdz = pd.read_csv('profaff_test_pdz.csv')
peps_negin=[]
for a in df_negin['PDZ_peptide']:
	peps_negin.append(a.split('_')[2])
pdzs_pep=[]
for a in df_pdz['ID']:
	pdzs_pep.append(a.split('_')[2])
peps_filtered=[]
for a in peps_negin:
	if a in pdzs_pep:
		peps_filtered.append(a)
filtered_seqs=[]
for a in df_negin['PDZ_peptide']:
	pep_name = a.split('_')[2]
	if pep_name in peps_filtered:
		filtered_seqs.append(a)
df_negin_filter = pd.DataFrame(zip(filtered_seqs),columns=['PDZ_peptide'])
df_negin_filter.to_csv('negin_dataset_filter_pdz.csv',index=False)
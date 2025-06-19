import pandas as pd
df=pd.read_csv('../structure_database_stats_binder_kd.csv')
peps=[]
for a in df['ID']:
	p=a.split('_')[2]
	if p not in peps:
		peps.append(p)
print(peps)
print(len(peps))
with open('all_pep_seqs_nr.fa','w') as f:
	for a in peps:
		f.write('>'+a+'\n')
		f.write(a+'\n')

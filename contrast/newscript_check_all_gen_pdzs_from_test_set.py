import pandas as pd
df_gen = pd.read_csv('negin_pdz_generation_nr.csv')
df_prof = pd.read_csv('profaff_test_pdz.csv')
gen_pdzs = []
prof_pdzs = []
for a in df_gen['seed_pep']:
	if a not in gen_pdzs:
		gen_pdzs.append(a)
for a in df_prof['ID']:
	temp = a.split('_')[0]+'_'+a.split('_')[1]
	if temp not in prof_pdzs:
		prof_pdzs.append(temp)
ctr=0
for a in gen_pdzs:
	if a in prof_pdzs:
		print(a)
		ctr+=1
print(ctr)
print(len(gen_pdzs))
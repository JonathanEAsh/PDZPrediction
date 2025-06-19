import pandas as pd
df=pd.read_csv('profaff_test_joint.csv')
present = [x.replace('_0_afd.pdb','').replace('_1_afd.pdb','') for x in df['ID']]
md = {}
pdz_list = []
pep_list = []
for a in present:
	sp = a.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	if cur_pdz not in md.keys():
		md[cur_pdz] = [sp[2]]
	else:
		md[cur_pdz].append(sp[2])
	if cur_pdz not in pdz_list:
		pdz_list.append(cur_pdz)
	if sp[2] not in pep_list:	
		pep_list.append(sp[2])
print(md)
out = []
for i in pdz_list:
	for j in pep_list:
		temp = i + '_' + j
		if j not in md[i]:
			out.append(temp)
print(len(out))
print(len(present))
print(len(pdz_list) * len(pep_list))
print(out)
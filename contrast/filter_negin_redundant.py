import pandas as pd
df=pd.read_csv('negin_pdz_generation.csv')
# tested = []
# indices = []
# ctr=0
# for a, b in zip(df['gen_pep_seq'], df['seed_interaction']):
# 	name = a+'_'+b
# 	if name not in tested:
# 		tested.append(name)
# 	else:
# 		indices.append(ctr)
# 	ctr+=1
# 	if ctr % 1000 == 0:
# 		print(ctr)
# df = df.drop(indices)
df2 = df.drop_duplicates(subset = ['gen_pep_seq', 'seed_interaction'])
df2.to_csv('negin_pdz_generation_nr.csv',index=False)
import torch
import pandas as pd
import os

col_names=['name']
for i in range(2560):
	col_names.append('v'+str(i))
df=pd.DataFrame(columns=col_names)

# names=[]
# for files in os.listdir('test_2/'):
# 	names.append(files.split('.')[0])
# df['name']=names

# for i in range(1280):
# 	col=[]
# 	for files in os.listdir('test_2/'):
# 		mydict=torch.load('test_2/'+files)
# 		for keys, values in mydict.items():
# 			if keys== 'mean_representations':
# 				for x, y in values.items():
# 					col.append(round(float(y[i]),3))
# 	df['v'+str(i)]=col

ctr=1
path='embed/pep/'
for files in os.listdir(path):
	if len(files.split('.')[0]) == 7:
		row=[files.split('.')[0]]
		mydict=torch.load(path+files)
		for keys, values in mydict.items():
			if keys== 'mean_representations':
				for x, y in values.items():
					for a in y:
						row.append(round(float(a),3))
		# print(row)
		# print(len(row))
		df.loc[ctr]=row
		ctr+=1
		if ctr%10==0:
			print(ctr)
df.to_csv('negin_esm_embed.csv',index=False)

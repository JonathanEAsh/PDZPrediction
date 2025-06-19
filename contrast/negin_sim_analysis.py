import pandas as pd
df=pd.read_csv('negin_sims_pep.csv')
md={}
for a, b in zip(df['name'],df['sim']):
	sp = a.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	cur_pep = sp[2]+'_'+sp[3]
	if cur_pdz not in md.keys():
		md[cur_pdz] = [[cur_pep,b]]
	else:
		md[cur_pdz].append([cur_pep,b])
names=[]
bind_pred=[]
rank=[]
cut=[]
for i, j in md.items():
	j.sort(key=lambda x:x[1], reverse=True)
	cutoff=len(j)/2
	ctr=0
	for k in j:
		if int(k[0].split('_')[-1])==1:
			names.append(i+'_'+k[0])
			rank.append(ctr)
			cut.append(cutoff)
			if ctr < cutoff:
				bind_pred.append(1)
			else:
				bind_pred.append(0)
		ctr+=1
df2=pd.DataFrame(zip(names, bind_pred, rank, cut),columns=['name','bind_pred','rank','cutoff'])
df2.to_csv('negin_bind_pred.csv',index=False)
ctr=0
for a in bind_pred:
	if a == 1:
		ctr+=1
print(ctr/len(bind_pred))
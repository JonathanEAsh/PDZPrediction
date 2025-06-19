import matplotlib.pyplot as plt
model_name = 'model_300_1000_1e-05_1.0_8'
losses=[]
ctrs=[]
ctr=0
with open('loss/'+model_name+'.txt') as f:
	for x in f:
		if 'MeanBackward0' in x:
			val = float(x.split(',')[0].replace('tensor(',''))
			losses.append(val)
			ctrs.append(ctr)
			ctr+=1
plt.scatter(ctrs, losses)
plt.title(model_name)
plt.ylabel('loss value')
plt.show()
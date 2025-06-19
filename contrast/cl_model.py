import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import random
from torch.nn.utils.rnn import pad_sequence
#torch.set_printoptions(threshold=10_000)
import time
import argparse
from torch import linalg as LA
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser()
#parser.add_argument("--drop", type=float, default=0.2)
parser.add_argument('--heads_pdz', type=int, default=1)
parser.add_argument('--heads_pep', type=int, default=1)
parser.add_argument('--temp', type=float, default=0.1)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--bs', type=int, default=500)
args = parser.parse_args()
torch.autograd.set_detect_anomaly(True)
class Net(torch.nn.Module):
	def __init__(self):
		super().__init__()
		# self.f10=torch.nn.Linear(2560,2560)
		# self.bn11=torch.nn.BatchNorm1d(2560)
		# self.f11=torch.nn.Linear(2560, 1280)
		# self.bn12=torch.nn.BatchNorm1d(1280)
		# self.f12=torch.nn.Linear(1280, 640)
		# self.bn13=torch.nn.BatchNorm1d(640)
		# self.f13=torch.nn.Linear(640, 320)
		
		# self.f20=torch.nn.Linear(2560,2560)
		# self.bn21=torch.nn.BatchNorm1d(2560)
		# self.f21=torch.nn.Linear(2560, 1280)
		# self.bn22=torch.nn.BatchNorm1d(1280)
		# self.f22=torch.nn.Linear(1280, 640)
		# self.bn23=torch.nn.BatchNorm1d(640)
		# self.f23=torch.nn.Linear(640, 320)


		self.lnorm11=torch.nn.LayerNorm(2560)
		self.lnorm12=torch.nn.LayerNorm(2560)
		self.lnorm21=torch.nn.LayerNorm(2560)
		self.lnorm22=torch.nn.LayerNorm(2560)
		self.f1=torch.nn.Linear(2560, 320)
		self.f2=torch.nn.Linear(2560, 320)
		self.att1=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads_pdz, add_bias_kv=True)
		self.att2=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads_pep, add_bias_kv=True)
	def forward(self, x1, x2):
		# print(x1.shape)
		# print(x2.shape)
		# tensors = [x1, x2]
		# padded_tensors = pad_sequence(tensors, batch_first=True)
		# x1 = padded_tensors[0]
		# x2 = padded_tensors[1]
		# print(x1.shape)
		# print(x2.shape)
		# print(x1)
		# x1 = self.f10(x1)
		# x1_og = x1.clone()
		#x1 = self.bn11(x1)
		x1 = self.lnorm11(x1)
		x1, _ = self.att1(x1, x1, x1)
		x1 = self.lnorm12(x1)
		x1 = self.f1(x1)
		# x1 = self.bn11(x1)
		# x1 = F.relu(x1)
		# x1 = self.f11(x1)
		# x1 = self.bn12(x1)
		# x1 = F.relu(x1)
		# x1 = self.f12(x1)
		# x1 = self.bn13(x1)
		# x1 = F.relu(x1)
		# x1 = F.dropout(x1, training=self.training)
		# x1 = self.f13(x1)

		# x2 = self.f20(x2)
		#x2 = self.bn21(x2)
		x2 = self.lnorm21(x2)
		x2, _ = self.att2(x2, x2, x2)
		x2 = self.lnorm22(x2)
		x2 = self.f2(x2)
		# x2 = self.bn21(x2)
		# x2 = F.relu(x2)
		# x2 = self.f21(x2)
		# x2 = self.bn22(x2)
		# x2 = F.relu(x2)
		# x2 = self.f22(x2)
		# x2 = self.bn23(x2)
		# x2 = F.relu(x2)
		# x2 = F.dropout(x2, training=self.training)
		# x2 = self.f23(x2)
		
		return x1, x2

def reset_weights(m):
    for layer in m.children():
        if hasattr(layer, 'reset_parameters'):
            #print(f'Reset trainable parameters of layer = {layer}')
            layer.reset_parameters()

def load_data(names, device):
	Y_temp = []
	X_temp_pdz = []
	X_temp_pep = []
	all_pdz = []
	all_pep = []
	for samples in names:
		sp = samples.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		cur_pep = sp[2]
		if cur_pdz not in all_pdz:
			all_pdz.append(cur_pdz)
			pdz_data = torch.load('embed/pdz/'+cur_pdz+'.pt')['mean_representations'][33]
			X_temp_pdz.append(pdz_data)
		if cur_pep not in all_pep:
			all_pep.append(cur_pep)
			pep_data = torch.load('embed/pep/'+cur_pep+'.pt')['mean_representations'][33]
			X_temp_pep.append(pep_data)
		Y_temp.append(int(sp[3]))	
	Y = torch.tensor(Y_temp).to(device=device)
	X_pdz = torch.stack(X_temp_pdz).to(device=device)
	X_pep = torch.stack(X_temp_pep).to(device=device)
	return X_pdz, X_pep, Y, all_pdz, all_pep

def nt_bxent_loss(x1, x2, pos_indices, not_real_indices, temperature, device):
	assert len(x1.size()) == 2
    # Add indexes of the principal diagonal elements to pos_indices
    #pos_indices = torch.cat([pos_indices, torch.arange(x.size(0)).reshape(x.size(0), 1).expand(-1, 2),], dim=0)
    #print(pos_indices)
    # Ground truth labels
	target = torch.zeros(x1.size(0), x2.size(0)).to(device=device)
	target[pos_indices[:,0], pos_indices[:,1]] = 1.0
    # print(target.shape)
    # ctr0=0
    # ctr1=0
    # for i in target:
    # 	for j in i:
    # 		if j == 1.0:
    # 			print(str(ctr0)+', '+str(ctr1))
    # 		ctr1+=1
    # 	ctr0+=1
    # 	ctr1=0
    # Cosine similarity
    # print(x2.shape)
    # print(x2[None,:,:].shape)
    # print(x1.shape)
    # print(x1[:,None,:].shape)
	# print('------')
	# print(torch.max(x1))
	# print(torch.min(x1))
	# print(torch.max(x2))
	# print(torch.min(x2))
	# print(pos_indices.shape)
	xcs = F.cosine_similarity(x2[None,:,:], x1[:,None,:], dim=-1).to(device=device)
	xcs[not_real_indices[:,0], not_real_indices[:,1]] = float("inf")
	# print(torch.max(xcs))
	# print(torch.min(xcs))
	# print('------')
    # Set logit of diagonal element to "inf" signifying complete
    # correlation. sigmoid(inf) = 1.0 so this will work out nicely
    # when computing the Binary cross-entropy Loss.
    #xcs[torch.eye(x.size(0)).bool()] = float("inf")

    # Standard binary cross-entropy loss. We use binary_cross_entropy() here and not
    # binary_cross_entropy_with_logits() because of
    # https://github.com/pytorch/pytorch/issues/102894
    # The method *_with_logits() uses the log-sum-exp-trick, which causes inf and -inf values
    # to result in a NaN result.
	# print(xcs.min())
	# print(xcs.max())
	loss = F.binary_cross_entropy((xcs/temperature).sigmoid(), target, reduction="none").to(device=device)
	target_pos = target.bool().to(device=device)
	target_neg = ~target_pos.to(device=device)
    # loss_pos and loss_neg below contain non-zero values only for those elements
	# that are positive pairs and negative pairs respectively.
	loss_pos = torch.zeros(x1.size(0), x2.size(0)).to(device=device)
	loss_pos = loss_pos.masked_scatter(target_pos, loss[target_pos])
	loss_neg = torch.zeros(x1.size(0), x2.size(0)).to(device=device)
	loss_neg = loss_neg.masked_scatter(target_neg, loss[target_neg])
    # loss_pos and loss_neg now contain the sum of positive and negative pair losses
	# as computed relative to the i'th input.
	#print('$$$$$$$$$')
	loss_pos = loss_pos.sum(dim=1)
	# print(loss_pos)
	loss_neg = loss_neg.sum(dim=1)
	# print(loss_neg)
    # num_pos and num_neg below contain the number of positive and negative pairs
	# computed relative to the i'th input. In an actual setting, this number should
	# be the same for every input element, but we let it vary here for maximum
	# flexibility.
	#print('QQQQQQQQ')
	num_pos = target.sum(dim=1)
	num_neg = target.size(0) - num_pos
	#print(num_pos)
	# print(target.shape)
	big_mask = []
	for a, b in zip(num_pos, num_neg):
		if a == 0 or b == 0:
			big_mask.append(False)
		else:
			big_mask.append(True)
	big_mask = torch.tensor(big_mask)
	#print(torch.isnan(big_mask))
	# pos_mask = (num_pos == 0).nonzero()
	# neg_mask = (num_neg == 0).nonzero()
	# big_mask = torch.unique(torch.cat((pos_mask, neg_mask)))
	#print(big_mask)
	#print(pos_mask)
	#print(loss_pos)
	#print(big_mask)
	#print(num_pos)
	num_pos = torch.flatten(num_pos[big_mask])
	#print(num_pos)
	loss_pos = torch.flatten(loss_pos[big_mask])

	num_neg = torch.flatten(num_neg[big_mask])
	loss_neg = torch.flatten(loss_neg[big_mask])
	#print(loss_pos)
	#print('QQQQQQQQ')
	
	# print(num_pos)
	# print(loss_pos)
	# print(loss_pos)
	# print(num_pos)
	# print(num_neg)
	# print(loss_neg)
	loss_pos_mat = loss_pos / num_pos
	loss_neg_mat = loss_neg / num_neg
	# print(loss_pos_mat)
	# print(loss_neg_mat)
	# mask_pos = torch.isnan(loss_pos_mat)
	# loss_pos_mat[mask_pos] = 0
	# mask_neg = torch.isnan(loss_neg_mat)
	# loss_neg_mat[mask_neg] = 0
	# mask_pos = torch.isinf(loss_pos_mat)
	# loss_pos_mat[mask_pos] = 0
	# mask_neg = torch.isinf(loss_neg_mat)
	# loss_neg_mat[mask_neg] = 0
	# print(loss_pos_mat)
	# print(loss_neg_mat)
	cos_pos = xcs[target_pos]
	cos_neg = xcs[target_neg]
	#print(cos_pos.mean()-cos_neg.mean())
	#time.sleep(2)
	# print('------')
	# print(torch.max(loss_pos_mat))
	# print(torch.min(loss_pos_mat))
	# print(torch.max(loss_neg_mat))
	# print(torch.min(loss_neg_mat))
	# print('------')
	return (loss_pos_mat + loss_neg_mat).mean()

def test_alt(data, model, bind_dict, device):
	all_pos=[]
	all_neg=[]
	bs = args.bs
	for k in range(len(data)//bs):
		temp_names = list(data[k*bs:(k+1)*bs])
		#print(((k+1)*bs)/len(train_dataset))
		pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
		#print(pdz.shape)
		#print(pep.shape)
		pos_ind = []
		neg_ind = []
		for pdzs in pdz_names:
			for peps in pep_names:
				cur_name = pdzs+'_'+peps
				if cur_name in bind_dict.keys():
					if bind_dict[cur_name]:
						pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
					else:
						neg_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
		pos_indices = torch.tensor(pos_ind)
		neg_indices = torch.tensor(neg_ind)
		pdz_out, pep_out = model(pdz, pep)

		target_pos = torch.zeros(pdz_out.size(0), pep_out.size(0)).to(device=device)
		target_pos[pos_indices[:,0], pos_indices[:,1]] = 1.0
		target_pos_ind = target_pos.bool().to(device=device)
		
		target_neg = torch.zeros(pdz_out.size(0), pep_out.size(0)).to(device=device)
		target_neg[neg_indices[:,0], neg_indices[:,1]] = 1.0
		target_neg_ind = target_neg.bool().to(device=device)
		#print(pos_indices.shape)
		xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
		cos_pos = xcs[target_pos_ind]
		cos_neg = xcs[target_neg_ind]
		all_pos.append(cos_pos.mean())
		all_neg.append(cos_neg.mean())
	all_pos = torch.stack(all_pos)
	all_neg = torch.stack(all_neg)
	return all_pos.mean(), all_neg.mean()

def test(data, model, bind_dict, device):
	all_pos=[]
	all_neg=[]
	bs = args.bs
	md = {}
	for a in data:
		sp = a.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		cur_pep = sp[2]+'_'+sp[3]
		if cur_pdz not in md.keys():
			md[cur_pdz] = [cur_pep]
		else:
			md[cur_pdz].append(cur_pep)
	for j, k in md.items():
		temp_names = [j+'_'+cpep for cpep in k]
		num_pos = 0
		for a in temp_names:
			if a.split('_')[3] == '1':
				num_pos+=1
		num_neg = len(temp_names) - num_pos
		if num_pos > 0 and num_neg > 0:
			pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
			pos_ind = []
			for pdzs in pdz_names:
				for peps in pep_names:
					cur_name = pdzs+'_'+peps
					if cur_name in bind_dict.keys():
						if bind_dict[cur_name]:
							pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
			pos_indices = torch.tensor(pos_ind)
			#print(pos_indices)
			pdz_out, pep_out = model(pdz, pep)
			target = torch.zeros(pdz_out.size(0), pep_out.size(0)).to(device=device)
			target[pos_indices[:,0], pos_indices[:,1]] = 1.0
			xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
			target_pos = target.bool().to(device=device)
			target_neg = ~target_pos.to(device=device)
			cos_pos = xcs[target_pos]
			cos_neg = xcs[target_neg]
			# print(pdz.shape)
			# print(pep.shape)
			# print(cos_pos.shape)
			# print(cos_neg.shape)
			# print(pos_indices.shape)
			all_pos.append(cos_pos.mean())
			all_neg.append(cos_neg.mean())
			# print(cos_neg.mean())
	all_pos=torch.stack(all_pos)
	all_neg=torch.stack(all_neg)
	return all_pos.mean(), all_neg.mean()
    	# cos_pos = torch.zeros(pdz.size(0), pep.size(0)).to(device=device)
	    # cos_pos = loss_pos.masked_scatter(target_pos, xcs[target_pos])
	    # cos_neg = torch.zeros(pdz.size(0), pep.size(0)).to(device=device)
	    # cos_neg = loss_neg.masked_scatter(target_neg, xcs[target_neg])
def test_classifier(data, model, device):
	all_names=[]
	all_similarities=[]
	md={}
	for a in data:
		sp = a.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		cur_pep = sp[2]+'_'+sp[3]
		if cur_pdz not in md.keys():
			md[cur_pdz] = [cur_pep]
		else:
			md[cur_pdz].append(cur_pep)
	for j, k in md.items():
		temp_names = [j+'_'+cpep for cpep in k]
		pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
		#print(pdz_names)
		#print(pep_names)
		#print(temp_names)
		pdz_out, pep_out = model(pdz, pep)
		xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
		#print(xcs.shape)
		#print(len(k))
		for l, m in zip(xcs[0], temp_names):
			all_similarities.append(round(float(l),5))
			all_names.append(m)
	return all_names, all_similarities
#df=pd.read_csv('../structure_database_stats_binder_kd.csv')
# df = pd.read_csv('profaff_train.csv')
# num_folds=10
# skf = StratifiedKFold(n_splits=num_folds, shuffle=True)
# skf.get_n_splits(df['ID'], df['binder'])
# #train_indices, test_indices = kfold(df, num_folds)
# device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = Net()
# optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
# num_epochs=args.epochs
# bs=args.bs
# model.to(device=device)
# for i, (train_index, test_index) in enumerate(skf.split(df['ID'], df['binder'])):
# 	train_dataset = []
# 	bind_dict_train = {}
# 	test_dataset = []
# 	bind_dict_test = {}
# 	for a in train_index:
# 		name = df['ID'][int(a)]
# 		train_dataset.append(name)
# 		name_split = name.split('_')
# 		bind_dict_train[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# 	for a in test_index:
# 		name = df['ID'][int(a)]
# 		test_dataset.append(name)
# 		name_split = name.split('_')
# 		bind_dict_test[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# 	print(len(train_dataset))
# 	print(len(test_dataset))
# 	# Train
# 	model.train()
# 	print('FOLD '+str(i+1))
# 	for j in range(num_epochs):
# 		print('EPOCH '+str(j+1))
# 		# df_temp = df.sample(frac=1).values
# 		# df_new = pd.DataFrame(df_temp, columns=df.columns)
# 		random.shuffle(train_dataset)
# 		for k in range(len(train_dataset)//bs):
# 			optimizer.zero_grad()
# 			temp_names = list(train_dataset[k*bs:(k+1)*bs])
# 			pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
# 			#print(pdz.shape)
# 			#print(pep.shape)
# 			pos_ind = []
# 			for pdzs in pdz_names:
# 				for peps in pep_names:
# 					cur_name = pdzs+'_'+peps
# 					if cur_name in bind_dict_train.keys():
# 						if bind_dict_train[cur_name]:
# 							pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))

# 			# for a in temp_names:
# 			# 	sp = a.split('_')
# 			# 	cur_pdz = sp[0]+'_'+sp[1]
# 			# 	cur_pep = sp[2]
# 			# 	cur_bind = int(sp[3])
# 			# 	if cur_bind == 1:
# 			# 		#print(cur_pdz+'_'+cur_pep)
# 			# 		pos_ind.append((pdz_names.index(cur_pdz),pep_names.index(cur_pep)))
# 			# 		#print(pos_ind[-1])
# 			pos_indices = torch.tensor(pos_ind)
# 			#print(pos_indices.shape)
# 			pdz_out, pep_out = model(pdz, pep)
# 			loss = nt_bxent_loss(pdz_out, pep_out, pos_indices, temperature=args.temp, device=device)
# 			#if k % 10 == 0:
# 			print(loss)
# 			print('$$$$$$$$$$')
# 			loss.backward()
# 			optimizer.step()
# 			# for name, param in model.named_parameters():
# 			# 	if "weight" in name: #replace the layer name with layer name of your choice
# 			# 		print(name, param.grad.norm())
	
# 	# Test
# 	# Holdout Performance
# 	model.eval()
# 	pos_cos_val, neg_cos_val = test(test_dataset, model, bind_dict_test)
# 	# Training Performance
# 	pos_cos_train, neg_cos_train = test(train_dataset, model, bind_dict_train)
# 	model_name = 'model_'+str(num_epochs)+'_'+str(args.bs)+'_'+str(args.lr)+'_'+str(args.temp)+'_'+str(args.heads)+'_'+str(i)
# 	with open('model_out/'+model_name+'.txt','w') as f:
# 		f.write(str(round(float(pos_cos_val),3))+','+str(round(float(neg_cos_val),3))+','+str(round(float(pos_cos_train),3))+','+str(round(float(neg_cos_train),3)))
# 	print('VALIDATION SET')
# 	print('POSITIVE PAIR SIMILARITY: '+str(round(float(pos_cos_val),3))+', NEGATIVE PAIR SIMILARITY: '+str(round(float(neg_cos_val),3)))
# 	print('TRAINING SET')
# 	print('POSITIVE PAIR SIMILARITY: '+str(round(float(pos_cos_train),3))+', NEGATIVE PAIR SIMILARITY: '+str(round(float(neg_cos_train),3)))
# 	torch.save(model.state_dict(),'saved_models/'+model_name+'.pt')
# 	model.apply(reset_weights)
def main():
	# NEW PROTOCOL, NO CV, AVOID LEAKAGE
	# TRAIN
	df_train = pd.read_csv('profaff_train.csv')
	device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	model = Net()
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
	num_epochs=args.epochs
	bs=args.bs
	model.to(device=device)
	train_dataset = list(df_train['ID'])
	bind_dict_train = {}
	for a in train_dataset:
		name_split = a.split('_')
		bind_dict_train[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
	model.train()
	loss_values=[]
	for i in range(num_epochs):
		running_loss=0
		random.shuffle(train_dataset)
		for k in range(len(train_dataset)//bs):
			temp_names = list(train_dataset[k*bs:(k+1)*bs])
			#print(((k+1)*bs)/len(train_dataset))
			pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
			#print(pdz.shape)
			#print(pep.shape)
			not_real_ind = []
			pos_ind = []
			for pdzs in pdz_names:
				for peps in pep_names:
					cur_name = pdzs+'_'+peps
					if cur_name in bind_dict_train.keys():
						if bind_dict_train[cur_name]:
							pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
					else:
						not_real_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
						pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))

			# for a in temp_names:
			# 	sp = a.split('_')
			# 	cur_pdz = sp[0]+'_'+sp[1]
			# 	cur_pep = sp[2]
			# 	cur_bind = int(sp[3])
			# 	if cur_bind == 1:
			# 		#print(cur_pdz+'_'+cur_pep)
			# 		pos_ind.append((pdz_names.index(cur_pdz),pep_names.index(cur_pep)))
			# 		#print(pos_ind[-1])
			pos_indices = torch.tensor(pos_ind)
			not_real_indices = torch.tensor(not_real_ind)
			#print(pos_indices.shape)
			pdz_out, pep_out = model(pdz, pep)
			loss = nt_bxent_loss(pdz_out, pep_out, pos_indices, not_real_indices, temperature=args.temp, device=device)
			running_loss += loss.item() * len(temp_names)
			loss_values.append(running_loss / len(train_dataset))
			#if k % 10 == 0:
			print(loss)
			print('$$$$$$$$$$')
			loss.backward()
			optimizer.step()
			optimizer.zero_grad()
		# GET REMAINDER OF DATASET
		temp_names = list(train_dataset[(k+1)*bs:])
		#print(len(temp_names))
		#print(len(train_dataset))
		pdz, pep, bind, pdz_names, pep_names = load_data(temp_names, device)
		not_real_ind=[]
		pos_ind = []
		for pdzs in pdz_names:
			for peps in pep_names:
				cur_name = pdzs+'_'+peps
				if cur_name in bind_dict_train.keys():
					if bind_dict_train[cur_name]:
						pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
				else:
					not_real_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
					pos_ind.append((pdz_names.index(pdzs),pep_names.index(peps)))
		pos_indices = torch.tensor(pos_ind)
		#print(pos_indices.shape)
		not_real_indices = torch.tensor(not_real_ind)
		#print(pos_indices.shape)
		pdz_out, pep_out = model(pdz, pep)
		loss = nt_bxent_loss(pdz_out, pep_out, pos_indices, not_real_indices, temperature=args.temp, device=device)
		running_loss += loss.item() * len(temp_names)
		loss_values.append(running_loss / len(train_dataset))
		#if k % 10 == 0:
		print(loss)
		print('$$$$$$$$$$')
		loss.backward()
		optimizer.step()
		optimizer.zero_grad()
		if (i + 1) % 100 == 0:
			#TEST
			model.eval()
			model_name = 'model_'+str(i+1)+'_'+str(args.bs)+'_'+str(args.lr)+'_'+str(args.temp)+'_'+str(args.heads_pdz)+'_'+str(args.heads_pep)
			#Unknown Peps
			print('PEPTIDE TESTING')
			df_test_pep = pd.read_csv('profaff_test_pep.csv')
			test_dataset_pep = list(df_test_pep['ID'])
			bind_dict_test_pep = {}
			for a in test_dataset_pep:
				name_split = a.split('_')
				bind_dict_test_pep[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
			pos_cos_val_pep, neg_cos_val_pep = test(test_dataset_pep, model, bind_dict_test_pep, device)
			pep_sample_names, pep_similarities = test_classifier(test_dataset_pep, model, device)
			bind_list_pep = [int(x.split('_')[3]) for x in pep_sample_names]
			df_test_pep_sim = pd.DataFrame(zip(pep_sample_names, pep_similarities, bind_list_pep), columns=['name','similarity','bind'])
			df_test_pep_sim.to_csv('sim_df/'+model_name+'_pep.csv',index=False)
			print(len(test_dataset_pep))
			print(len(pep_sample_names))
			print(len(pep_similarities))
			#Unknown PDZ
			print('PDZ TESTING')
			df_test_pdz = pd.read_csv('profaff_test_pdz.csv')
			test_dataset_pdz = list(df_test_pdz['ID'])
			bind_dict_test_pdz = {}
			for a in test_dataset_pdz:
				name_split = a.split('_')
				bind_dict_test_pdz[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
			pos_cos_val_pdz, neg_cos_val_pdz = test(test_dataset_pdz, model, bind_dict_test_pdz, device)
			pdz_sample_names, pdz_similarities = test_classifier(test_dataset_pdz, model, device)
			bind_list_pdz = [int(x.split('_')[3]) for x in pdz_sample_names]
			df_test_pdz_sim = pd.DataFrame(zip(pdz_sample_names, pdz_similarities, bind_list_pdz), columns=['name','similarity','bind'])
			df_test_pdz_sim.to_csv('sim_df/'+model_name+'_pdz.csv',index=False)
			print(len(test_dataset_pdz))
			print(len(pdz_sample_names))
			print(len(pdz_similarities))
			#Unknown Peps and PDZs
			print('JOINT TESTING')
			df_test_j = pd.read_csv('profaff_test_joint.csv')
			test_dataset_j = list(df_test_j['ID'])
			bind_dict_test_j = {}
			for a in test_dataset_j:
				name_split = a.split('_')
				bind_dict_test_j[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
			pos_cos_val_joint, neg_cos_val_joint = test(test_dataset_j, model, bind_dict_test_j, device)
			j_sample_names, j_similarities = test_classifier(test_dataset_j, model, device)
			bind_list_j = [int(x.split('_')[3]) for x in j_sample_names]
			df_test_j_sim = pd.DataFrame(zip(j_sample_names, j_similarities, bind_list_j), columns=['name','similarity','bind'])
			df_test_j_sim.to_csv('sim_df/'+model_name+'_joint.csv',index=False)
			print(len(test_dataset_j))
			print(len(j_sample_names))
			print(len(j_similarities))
			# Training Performance
			print('TRAINING SET')
			pos_cos_train, neg_cos_train = test(train_dataset, model, bind_dict_train, device)
			tr_sample_names, tr_similarities = test_classifier(train_dataset, model, device)
			bind_list_tr = [int(x.split('_')[3]) for x in tr_sample_names]
			df_tr_sim = pd.DataFrame(zip(tr_sample_names, tr_similarities, bind_list_tr), columns=['name','similarity','bind'])
			df_tr_sim.to_csv('sim_df/'+model_name+'_train.csv',index=False)
			print(len(train_dataset))
			print(len(tr_sample_names))
			print(len(tr_similarities))
			with open('model_out/'+model_name+'.txt','w') as f:
				f.write(str(round(float(pos_cos_val_pep),3))+','+str(round(float(neg_cos_val_pep),3))\
					+','+str(round(float(pos_cos_val_pdz),3))+','+str(round(float(neg_cos_val_pdz),3))\
					+','+str(round(float(pos_cos_val_joint),3))+','+str(round(float(neg_cos_val_joint),3))\
					+','+str(round(float(pos_cos_train),3))+','+str(round(float(neg_cos_train),3)))
			torch.save(model.state_dict(),'saved_models/'+model_name+'.pt')
			model.train()
		loss_values.append(running_loss / len(train_dataset))
	# print('VALIDATION SET')
	# print('POSITIVE PAIR SIMILARITY: '+str(round(float(pos_cos_val),3))+', NEGATIVE PAIR SIMILARITY: '+str(round(float(neg_cos_val),3)))
	# print('TRAINING SET')
	# print('POSITIVE PAIR SIMILARITY: '+str(round(float(pos_cos_train),3))+', NEGATIVE PAIR SIMILARITY: '+str(round(float(neg_cos_train),3)))
	ctrs = []
	ctr=0
	for a in loss_values:
		ctrs.append(ctr)
		ctr+=1
	plt.plot(ctrs, loss_values)
	plt.title(model_name)
	plt.ylabel('loss values')
	plt.savefig('loss_plots/'+model_name+'.png')
	# 		pos_indices = torch.tensor([
	#     (0, 0), (0, 2), (0, 4),
	#     (1, 4), (1, 6), (1, 1),
	#     (2, 3),
	#     (3, 7),
	#     (4, 3),
	#     (7, 6),
	# ])
	# for t in (0.01, 0.1, 1.0, 10.0, 20.0):
	#     print(f"Temperature: {t:5.2f}, Loss: {nt_bxent_loss(x, pos_indices, temperature=t)}")
if __name__ == '__main__':
	main()
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import random
from torch.nn.utils.rnn import pad_sequence
#torch.set_printoptions(threshold=10_000)
import time
from torch import linalg as LA
import matplotlib.pyplot as plt
import argparse
import random
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default='model_400_2000_1e-05_0.1_8_16')
args = parser.parse_args()
model_name = args.model_name
heads_pdz = int(model_name.split('_')[-1])
heads_pep = int(model_name.split('_')[-2])
class Net(torch.nn.Module):
	def __init__(self):
		super().__init__()
		self.lnorm11=torch.nn.LayerNorm(2560)
		self.lnorm12=torch.nn.LayerNorm(2560)
		#self.lnorm13=torch.nn.LayerNorm(2560)
		self.lnorm21=torch.nn.LayerNorm(2560)
		self.lnorm22=torch.nn.LayerNorm(2560)
		#self.lnorm23=torch.nn.LayerNorm(2560)
		self.f11=torch.nn.Linear(2560, 1280)
		self.f12=torch.nn.Linear(1280, 640)
		self.f13=torch.nn.Linear(640, 320)
		self.f21=torch.nn.Linear(2560, 1280)
		self.f22=torch.nn.Linear(1280, 640)
		self.f23=torch.nn.Linear(640, 320)
		self.att1=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=heads_pdz, add_bias_kv=True)
		#self.att12=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads_pdz, add_bias_kv=True)
		self.att2=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=heads_pep, add_bias_kv=True)
		#self.att22=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads_pep, add_bias_kv=True)
	def forward(self, x1, x2):
		x1 = self.lnorm11(x1)
		x1, _ = self.att1(x1, x1, x1)
		x1 = self.lnorm12(x1)
		x1 = self.f11(x1)
		#x1 = F.relu(x1)
		x1 = self.f12(x1)
		#x1 = F.relu(x1)
		x1 = self.f13(x1)

		x2 = self.lnorm21(x2)
		x2, _ = self.att2(x2, x2, x2)
		x2 = self.lnorm22(x2)
		x2 = self.f21(x2)
		#x2 = F.relu(x2)
		x2 = self.f22(x2)
		#x2 = F.relu(x2)
		x2 = self.f23(x2)
		
		return x1, x2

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
		#if cur_pdz not in all_pdz:
		all_pdz.append(cur_pdz)
		pdz_data = torch.load('embed/pdz/'+cur_pdz+'.pt')['mean_representations'][33]
		X_temp_pdz.append(pdz_data)
		#if cur_pep not in all_pep:
		all_pep.append(cur_pep)
		pep_data = torch.load('embed/pep/'+cur_pep+'.pt')['mean_representations'][33]
		X_temp_pep.append(pep_data)
		Y_temp.append(int(sp[3]))	
	Y = torch.tensor(Y_temp).to(device=device)
	X_pdz = torch.stack(X_temp_pdz).to(device=device)
	X_pep = torch.stack(X_temp_pep).to(device=device)
	return X_pdz, X_pep, Y, all_pdz, all_pep

def test_classifier(data, data_prof, model, device):
	all_names=[]
	all_similarities=[]
	md={}
	for a in data:
		sp = a.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		cur_pep = sp[2]+'_1'
		if cur_pdz not in md.keys():
			md[cur_pdz] = [cur_pep]
		else:
			md[cur_pdz].append(cur_pep)
	for j, k in md.items():
		print(j)
		temp_names = [j+'_'+cpep for cpep in k]
		print(len(temp_names))
		target_num = 2 * len(temp_names)
		extra = []
		for x in data_prof:
			if x.split('_')[0]+'_'+x.split('_')[1] == j and int(x.split('_')[3]) == 0:
				extra.append(x)
		while len(temp_names) != target_num:
			temp_names.append(extra[random.randrange(len(extra))])
		if len(temp_names) != target_num:
			print('error')
		print(len(temp_names))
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

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('saved_models/'+model_name+'.pt')
model = Net()
print(checkpoint.keys())
model.load_state_dict(checkpoint)
model.to(device=device)
#TEST
model.eval()
df_test = pd.read_csv('negin_dataset_filter_pep.csv')
test_dataset = df_test['PDZ_peptide']
df_pep = pd.read_csv('profaff_test_pep.csv')
pep_dataset = df_pep['ID']
names, sims = test_classifier(test_dataset, pep_dataset, model, device)
df = pd.DataFrame(zip(names, sims), columns=['name','sim'])
df.to_csv('negin_sims.csv',index=False)
# #Unknown Peps
# print('PEPTIDE TESTING')
# df_test_pep = pd.read_csv('profaff_test_pep.csv')
# test_dataset_pep = list(df_test_pep['ID'])
# bind_dict_test_pep = {}
# for a in test_dataset_pep:
# 	name_split = a.split('_')
# 	bind_dict_test_pep[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# pos_cos_val_pep, neg_cos_val_pep = test(test_dataset_pep, model, bind_dict_test_pep, device)
# pep_similarities = test_classifier(test_dataset_pep, model, device)
# bind_list_pep = [int(x.split('_')[3]) for x in test_dataset_pep]
# df_test_pep_sim = pd.DataFrame(zip(test_dataset_pep, pep_similarities, bind_list_pep), columns=['name','similarity','bind'])
# df_test_pep_sim.to_csv('sim_df/'+model_name+'_pep.csv',index=False)
# print(len(test_dataset_pep))
# print(len(pep_similarities))
# #Unknown PDZ
# print('PDZ TESTING')
# df_test_pdz = pd.read_csv('profaff_test_pdz.csv')
# test_dataset_pdz = list(df_test_pdz['ID'])
# bind_dict_test_pdz = {}
# for a in test_dataset_pdz:
# 	name_split = a.split('_')
# 	bind_dict_test_pdz[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# pos_cos_val_pdz, neg_cos_val_pdz = test(test_dataset_pdz, model, bind_dict_test_pdz, device)
# pdz_similarities = test_classifier(test_dataset_pdz, model, device)
# bind_list_pdz = [int(x.split('_')[3]) for x in test_dataset_pdz]
# df_test_pdz_sim = pd.DataFrame(zip(test_dataset_pdz, pdz_similarities, bind_list_pdz), columns=['name','similarity','bind'])
# df_test_pdz_sim.to_csv('sim_df/'+model_name+'_pdz.csv',index=False)
# print(len(test_dataset_pdz))
# print(len(pdz_similarities))
# #Unknown Peps and PDZs
# print('JOINT TESTING')
# df_test_j = pd.read_csv('profaff_test_joint.csv')
# test_dataset_j = list(df_test_j['ID'])
# bind_dict_test_j = {}
# for a in test_dataset_j:
# 	name_split = a.split('_')
# 	bind_dict_test_j[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# pos_cos_val_joint, neg_cos_val_joint = test(test_dataset_j, model, bind_dict_test_j, device)
# j_similarities = test_classifier(test_dataset_j, model, device)
# bind_list_j = [int(x.split('_')[3]) for x in test_dataset_j]
# df_test_j_sim = pd.DataFrame(zip(test_dataset_j, j_similarities, bind_list_j), columns=['name','similarity','bind'])
# df_test_j_sim.to_csv('sim_df/'+model_name+'_joint.csv',index=False)
# print(len(test_dataset_j))
# print(len(j_similarities))
# # Training Performance
# print('TRAINING SET')
# df_train = pd.read_csv('profaff_train.csv')
# train_dataset = list(df_train['ID'])
# bind_dict_train = {}
# for a in train_dataset:
# 	name_split = a.split('_')
# 	bind_dict_train[name_split[0]+'_'+name_split[1]+'_'+name_split[2]]=int(name_split[3])
# pos_cos_train, neg_cos_train = test(train_dataset, model, bind_dict_train, device)
# tr_similarities = test_classifier(train_dataset, model, device)
# bind_list_tr = [int(x.split('_')[3]) for x in train_dataset]
# df_tr_sim = pd.DataFrame(zip(train_dataset, tr_similarities, bind_list_tr), columns=['name','similarity','bind'])
# df_tr_sim.to_csv('sim_df/'+model_name+'_train.csv',index=False)
# print(len(train_dataset))
# print(len(tr_similarities))
# with open('model_out/'+model_name+'.txt','w') as f:
# 	f.write(str(round(float(pos_cos_val_pep),3))+','+str(round(float(neg_cos_val_pep),3))\
# 		+','+str(round(float(pos_cos_val_pdz),3))+','+str(round(float(neg_cos_val_pdz),3))\
# 		+','+str(round(float(pos_cos_val_joint),3))+','+str(round(float(neg_cos_val_joint),3))\
# 		+','+str(round(float(pos_cos_train),3))+','+str(round(float(neg_cos_train),3)))
# # torch.save(model.state_dict(),'saved_models/'+model_name+'.pt')
# # model.train()

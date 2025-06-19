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

def test_classifier(data, model, device):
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
model.eval()
#PEPTIDE GENERATION
df=pd.read_csv('negin_peptide_generation.csv')
dataset=[]
for a, b in zip(df['gen_pep_name'], df['seed_interaction']):
	dataset.append(a+'-'+b)
for i in range(len(dataset)//100):
	temp_names = list(dataset[i*100:(j+1)*100])
temp_names = list(dataset[(i+1)*100:])
names, sims = test_classifier(test_dataset, pep_dataset, model, device)
df = pd.DataFrame(zip(names, sims), columns=['name','sim'])
df.to_csv('negin_sims.csv',index=False)

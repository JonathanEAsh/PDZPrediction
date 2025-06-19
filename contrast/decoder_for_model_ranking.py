import pickle
import torch
import esm
import numpy as np
import os
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import blosum as bl
import numpy as np
from sklearn.model_selection import StratifiedKFold
from torch.nn.utils.rnn import pad_sequence
#torch.set_printoptions(threshold=10_000)
import time
from torch import linalg as LA
import matplotlib.pyplot as plt
import argparse
import random
matrix = bl.BLOSUM(62)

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

def load_data_pdz(names, device):
	X_temp_pdz = []
	all_pdz = []
	for samples in names:
		sp = samples.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		if cur_pdz not in all_pdz:
			pdz_data = torch.load('embed/pdz/'+cur_pdz+'.pt')['mean_representations'][33]
			all_pdz.append(cur_pdz)
			X_temp_pdz.append(pdz_data)
	X_pdz = torch.stack(X_temp_pdz).to(device=device)
	return X_pdz, all_pdz

def load_data_pep(names, device):
	X_temp_pep = []
	all_pep = []
	for samples in names:
		sp = samples.split('_')
		cur_pep = sp[2]
		if cur_pep not in all_pep:
			pep_data = torch.load('embed/pep/'+cur_pep+'.pt')['mean_representations'][33]
			all_pep.append(cur_pep)
			X_temp_pep.append(pep_data)
	X_pep = torch.stack(X_temp_pep).to(device=device)
	return X_pep, all_pep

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

def generate_peptides(base_seqs, pep_bool, sample_variances = range(5,22,4)):
	
	##embed with ESM, add random Gaussian noise on the order of
	#5, 9, 13, 17, and 21 standard deviations
	base_peptides = []
	generated_peptides = []
	noise_levels = []
	pep_names = []
	full_interaction = []
	embed = []
	pep_ctr =0
	if pep_bool:
		for seqs_full in base_seqs:
			##GET ESM EMBEDDING
			seqs = seqs_full.split('_')[2]
			token_representations = torch.load('embed/pep/'+seqs+'.pt')["representations"][33]

			num_samples_per_base = 100

			for i in sample_variances:
				noise = i / 100
				for j in range(num_samples_per_base):
					gen_pep = token_representations + torch.randn(token_representations.shape) * noise * token_representations.var()
					#gen_pep = token_representations + (i * token_representations.var())
					aa_toks = list("ARNDCEQGHILKMFPSTWYV")
					aa_idxs = [alphabet.get_idx(aa) for aa in aa_toks]
					aa_logits = model.lm_head(gen_pep.cuda())[:, aa_idxs]
					predictions = torch.argmax(aa_logits, dim=1).tolist()
					generated_pep_seq = "".join([aa_toks[k] for k in predictions])
					generated_peptides.append(generated_pep_seq)
					noise_levels.append(noise)
					base_peptides.append(seqs)
					pep_names.append(seqs+'_'+str(noise)+'_'+str(j))
					full_interaction.append(seqs_full)
					embed.append(torch.mean(gen_pep, dim=0))
					#result = {}
					#result["mean_representations"] = {33: torch.mean(gen_pep, dim=0)}
					#result["representations"] = {33: gen_pep.clone()}
					#torch.save(result, 'embed_noise/pep/'+seqs+'_'+str(noise)+'_'+str(j)+'.pt')
			pep_ctr += 1
			if pep_ctr % 10 == 0:
				print(pep_ctr)
	else:
		for seqs_full in base_seqs:
			##GET ESM EMBEDDING
			seqs = seqs_full.split('_')[0]+'_'+seqs_full.split('_')[1]
			token_representations = torch.load('embed/pdz/'+seqs+'.pt')["representations"][33]
			#print(seqs_full)
			num_samples_per_base = 100

			for i in sample_variances:
				noise = i / 100
				for j in range(num_samples_per_base):
					gen_pep = token_representations + torch.randn(token_representations.shape) * noise * token_representations.var()
					#gen_pep = token_representations + (i * token_representations.var())
					aa_toks = list("ARNDCEQGHILKMFPSTWYV")
					aa_idxs = [alphabet.get_idx(aa) for aa in aa_toks]
					aa_logits = model.lm_head(gen_pep.cuda())[:, aa_idxs]
					predictions = torch.argmax(aa_logits, dim=1).tolist()
					generated_pep_seq = "".join([aa_toks[k] for k in predictions])
					generated_peptides.append(generated_pep_seq)
					noise_levels.append(noise)
					base_peptides.append(seqs)
					pep_names.append(seqs+'_'+str(noise)+'_'+str(j))
					full_interaction.append(seqs_full)
					embed.append(torch.mean(gen_pep, dim=0))
					#result = {}
					#result["mean_representations"] = {33: torch.mean(gen_pep, dim=0)}
					#result["representations"] = {33: gen_pep.clone()}
					#torch.save(result, 'embed_noise/pdz/'+seqs+'_'+str(noise)+'_'+str(j)+'.pt')
			pep_ctr += 1
			if pep_ctr % 10 == 0:
				print(pep_ctr)
	return embed, pep_names, generated_peptides, noise_levels, base_peptides, full_interaction
# import torch
# from transformers import EsmModel, EsmConfig, AutoTokenizer
# tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t36_3B_UR50D")
# config = EsmConfig(is_decoder=True).from_pretrained("facebook/esm2_t36_3B_UR50D")
# model = EsmModel(config)
model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
batch_converter = alphabet.get_batch_converter()
aa_toks = list("ARNDCEQGHILKMFPSTWYV")
aa_idxs = [alphabet.get_idx(aa) for aa in aa_toks]
model.eval()  # disables dropout for deterministic results
model.cuda() #push model to gpu
#print(generate_peptides(['AEDEEIQTKM']))

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('saved_models/'+model_name+'.pt')
cl_model = Net()
print(checkpoint.keys())
cl_model.load_state_dict(checkpoint)
cl_model.to(device=device)
cl_model.eval()

df=pd.read_csv('profaff_test_pdz.csv')
dataset = list(df['ID'])
full_pep_names=[]
full_pep_gen=[]
full_pep_noise=[]
full_pep_og=[]
full_pep_interact=[]
full_sim=[]
bs = 10
# PDZ WISE
# for i in range(len(dataset)//bs):
# 	temp_names = list(dataset[i*bs:(i+1)*bs])
# 	#print(temp_names)
# 	md={}
# 	for a in temp_names:
# 		sp = a.split('_')
# 		cur_pdz = sp[0]+'_'+sp[1]
# 		cur_pep = sp[2]
# 		if cur_pdz not in md.keys():
# 			md[cur_pdz] = [cur_pep]
# 		else:
# 			md[cur_pdz].append(cur_pep)
# 	for j, k in md.items():
# 		target_peptides = [j+'_'+cpep for cpep in k]
# 		pdz_in, pdz_names = load_data_pdz(target_peptides, device)
# 		pep_embed, pep_names, pep_gen, pep_noise, pep_og, all_interact = generate_peptides(target_peptides, 1, range(1,6))
# 		pep_in = torch.stack(pep_embed).to(device=device)
# 		# print(pdz_in.shape)
# 		# print(pep_in.shape)
# 		pdz_out, pep_out = cl_model(pdz_in, pep_in)
# 		xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
# 		#print(xcs.shape)
# 		#print(len(k))
# 		all_similarities = []
# 		for l in xcs[0]:
# 			all_similarities.append(round(float(l),5))
# 		full_pep_names += pep_names
# 		full_pep_gen += pep_gen
# 		full_pep_noise += pep_noise
# 		full_pep_og += pep_og
# 		full_pep_interact += all_interact
# 		full_sim += all_similarities
# 	print('$$$$$$$')
# 	print((i+1)*bs)
			
# temp_names = list(dataset[(i+1)*bs:])
# md={}
# for a in temp_names:
# 	sp = a.split('_')
# 	cur_pdz = sp[0]+'_'+sp[1]
# 	cur_pep = sp[2]
# 	if cur_pdz not in md.keys():
# 		md[cur_pdz] = [cur_pep]
# 	else:
# 		md[cur_pdz].append(cur_pep)
# for j, k in md.items():
# 	target_peptides = [j+'_'+cpep for cpep in k]
# 	pdz_in, pdz_names = load_data_pdz(target_peptides, device)
# 	pep_embed, pep_names, pep_gen, pep_noise, pep_og, all_interact = generate_peptides(target_peptides, 1, range(1,6))
# 	pep_in = torch.stack(pep_embed).to(device=device)
# 	pdz_out, pep_out = cl_model(pdz_in, pep_in)
# 	xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
# 	#print(xcs.shape)
# 	#print(len(k))
# 	all_similarities = []
# 	for l in xcs[0]:
# 		all_similarities.append(round(float(l),5))
# 	full_pep_names += pep_names
# 	full_pep_gen += pep_gen
# 	full_pep_noise += pep_noise
# 	full_pep_og += pep_og
# 	full_pep_interact += all_interact
# 	full_sim += all_similarities
# print('$$$$$$$')
# print((i+1)*bs)

# df = pd.DataFrame(zip(full_pep_names, full_pep_gen, full_pep_noise, full_pep_og, full_pep_interact, full_sim), columns=['gen_pep_name','gen_pep_seq','noise_factor','seed_pep','seed_interaction','similarity'])
# df.to_csv('negin_peptide_generation.csv',index=False)

## PEPTIDE WISE
for i in range(len(dataset)//bs):
	temp_names = list(dataset[i*bs:(i+1)*bs])
	#print(temp_names)
	md={}
	for a in temp_names:
		sp = a.split('_')
		cur_pdz = sp[0]+'_'+sp[1]
		cur_pep = sp[2]
		if cur_pep not in md.keys():
			md[cur_pep] = [cur_pdz]
		else:
			md[cur_pep].append(cur_pdz)
	#print(md)
	for j, k in md.items():
		target_pdzs = [cpep +'_'+j for cpep in k]
		pep_in, pep_names = load_data_pep(target_pdzs, device)
		pdz_embed, pdz_names, pdz_gen, pdz_noise, pdz_og, all_interact = generate_peptides(target_pdzs, 0, range(1,6))
		pdz_in = torch.stack(pdz_embed).to(device=device)
		#print(all_interact)
		# print(pdz_in.shape)
		# print(pep_in.shape)
		pdz_out, pep_out = cl_model(pdz_in, pep_in)
		xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
		#print(xcs.shape)
		#print(len(k))
		all_similarities = []
		for l in xcs:
			all_similarities.append(round(float(l[0]),5))
		full_pep_names += pdz_names
		full_pep_gen += pdz_gen
		full_pep_noise += pdz_noise
		full_pep_og += pdz_og
		full_pep_interact += all_interact
		full_sim += all_similarities
	print('$$$$$$$')
	print((i+1)*bs)
			
temp_names = list(dataset[(i+1)*bs:])
md={}
for a in temp_names:
	sp = a.split('_')
	cur_pdz = sp[0]+'_'+sp[1]
	cur_pep = sp[2]
	if cur_pep not in md.keys():
		md[cur_pep] = [cur_pdz]
	else:
		md[cur_pep].append(cur_pdz)
for j, k in md.items():
	target_pdzs = [cpep +'_'+j for cpep in k]
	pep_in, pep_names = load_data_pep(target_pdzs, device)
	pdz_embed, pdz_names, pdz_gen, pdz_noise, pdz_og, all_interact = generate_peptides(target_pdzs, 0, range(1,6))
	pdz_in = torch.stack(pdz_embed).to(device=device)
	# print(pdz_in.shape)
	# print(pep_in.shape)
	pdz_out, pep_out = cl_model(pdz_in, pep_in)
	xcs = F.cosine_similarity(pep_out[None,:,:], pdz_out[:,None,:], dim=-1).to(device=device)
	# print(xcs.shape)
	# print(len(k))
	all_similarities = []
	for l in xcs:
		all_similarities.append(round(float(l[0]),5))
	# print(len(all_similarities))
	full_pep_names += pdz_names
	full_pep_gen += pdz_gen
	full_pep_noise += pdz_noise
	full_pep_og += pdz_og
	full_pep_interact += all_interact
	full_sim += all_similarities
print('$$$$$$$')
print((i+1)*bs)
print(len(full_pep_names))
print(len(full_pep_gen))
print(len(full_pep_noise))
print(len(full_pep_og))
print(len(full_pep_interact))
print(len(full_sim))
df = pd.DataFrame(zip(full_pep_names, full_pep_gen, full_pep_noise, full_pep_og, full_pep_interact, full_sim), columns=['gen_pep_name','gen_pep_seq','noise_factor','seed_pep','seed_interaction','similarity'])
df.to_csv('negin_pdz_generation.csv',index=False)
# md = {}
# target_pdzs = []
# for files in os.listdir('embed/pdz/'):
# 	cur_name = files.split('_')[0]+'_'+files.split('_')[1].replace('.pt','')
# 	target_pdzs.append(cur_name)
# 	with open('all_pdz_seqs_nr.fa') as f:
# 		accept=0
# 		for x in f:
# 			if '>' in x:
# 				if cur_name in x:
# 					accept=1
# 			elif accept == 1:
# 				found=1
# 				cur_seq=x.strip()
# 				md[cur_name] = cur_seq
# 				break
# pdz_gen, pdz_noise, pdz_ogs = generate_peptides(target_pdzs, 0, range(5))
# pdz_muts = []
# pdz_scores = []
# for a, b in zip(pdz_gen, pdz_ogs):
# 	ctr=0
# 	score=0
# 	for c, d in zip(a, md[b]):
# 		if c != d:
# 			ctr+=1
# 		score += matrix[c][d]
# 	pdz_muts.append(round(ctr/len(a),3))
# 	pdz_scores.append(round(score/len(a),3))
# df = pd.DataFrame(zip(pdz_ogs, pdz_noise, pdz_gen, pdz_muts, pdz_scores), columns=['native_pdz','noise_factor','generated_pdz','percent_mutated','norm_blosum_score'])
# df.to_csv('pdz_generation.csv',index=False)

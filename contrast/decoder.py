import pandas as pd
#from tqdm import tqdm
import pickle
import torch
import esm
import numpy as np
import random
import os
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import blosum as bl
matrix = bl.BLOSUM(62)
def generate_peptides(base_seqs, pep_bool, sample_variances = range(5,22,4)):
	
	##embed with ESM, add random Gaussian noise on the order of
	#5, 9, 13, 17, and 21 standard deviations
	base_peptides = []
	generated_peptides = []
	noise_levels = []
	pep_ctr =0
	if pep_bool:
		for seqs in base_seqs:
			##GET ESM EMBEDDING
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
			pep_ctr += 1
			if pep_ctr % 10 == 0:
				print(pep_ctr)
	else:
		for seqs in base_seqs:
			##GET ESM EMBEDDING
			token_representations = torch.load('embed/pdz/'+seqs+'.pt')["representations"][33]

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
			pep_ctr += 1
			if pep_ctr % 10 == 0:
				print(pep_ctr)
	return generated_peptides, noise_levels, base_peptides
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
target_peptides = []
for files in os.listdir('embed/pep/'):
	target_peptides.append(files.replace('.pt',''))
pep_gen, pep_noise, pep_ogs = generate_peptides(target_peptides, 1, range(5))
pep_muts = []
pep_scores = []
for a, b in zip(pep_gen, pep_ogs):
	ctr=0
	score=0
	for c, d in zip(a, b):
		if c != d:
			ctr+=1
		score += matrix[c][d]
	pep_muts.append(round(ctr/len(a),3))
	pep_scores.append(round(score/len(a),3))
df = pd.DataFrame(zip(pep_ogs, pep_noise, pep_gen, pep_muts, pep_scores), columns=['native_peptide','noise_factor','generated_peptide','avg_hamming_distance','avg_blosum_score'])
df.to_csv('peptide_generation_new.csv',index=False)
md = {}
target_pdzs = []
for files in os.listdir('embed/pdz/'):
	cur_name = files.split('_')[0]+'_'+files.split('_')[1].replace('.pt','')
	target_pdzs.append(cur_name)
	with open('all_pdz_seqs_nr.fa') as f:
		accept=0
		for x in f:
			if '>' in x:
				if cur_name in x:
					accept=1
			elif accept == 1:
				found=1
				cur_seq=x.strip()
				md[cur_name] = cur_seq
				break
pdz_gen, pdz_noise, pdz_ogs = generate_peptides(target_pdzs, 0, range(5))
pdz_muts = []
pdz_scores = []
for a, b in zip(pdz_gen, pdz_ogs):
	ctr=0
	score=0
	for c, d in zip(a, md[b]):
		if c != d:
			ctr+=1
		score += matrix[c][d]
	pdz_muts.append(round(ctr/len(a),3))
	pdz_scores.append(round(score/len(a),3))
df = pd.DataFrame(zip(pdz_ogs, pdz_noise, pdz_gen, pdz_muts, pdz_scores), columns=['native_pdz','noise_factor','generated_pdz','avg_hamming_distance','avg_blosum_score'])
df.to_csv('pdz_generation_new.csv',index=False)
# names=[]
# true_seq=[]
# decoded_seq=[]
# dist=[]
# norm_dist=[]
# for files in os.listdir('embed/pdz/'):
# 	cur_pdz=files.replace('.pt','')
# 	found=0
# 	with open('all_pdz_seqs_nr.fa') as f:
# 		accept=0
# 		for x in f:
# 			if '>' in x:
# 				if cur_pdz in x:
# 					accept=1
# 			elif accept == 1:
# 				found=1
# 				cur_seq=x.strip()
# 				break
# 	if found:
# 		data = torch.load('embed/pdz/'+files)
# 		token_representations = data["representations"][33].cpu()
# 		aa_logits = model.lm_head(token_representations.cuda())[:, aa_idxs]
# 		predictions = torch.argmax(aa_logits, dim=1).tolist()
# 		gen_seq = "".join([aa_toks[i] for i in predictions])
# 		ctr=0
# 		for a, b in zip(cur_seq, gen_seq):
# 			if a != b:
# 				ctr+=1
# 		names.append(cur_pdz)
# 		true_seq.append(cur_seq)
# 		decoded_seq.append(gen_seq)
# 		dist.append(ctr)
# 		norm_dist.append(ctr/len(cur_seq))
# 	else:
# 		print('error')
# df=pd.DataFrame(zip(names,true_seq,decoded_seq,dist,norm_dist),columns=['name','true_seq','decode_seq','distance','norm_distance'])
# df=df.sort_values(by=['norm_distance'],ascending=False)
# df.to_csv('pdz_decoder.csv',index=False)

# names=[]
# true_seq=[]
# decoded_seq=[]
# dist=[]
# norm_dist=[]

# for files in os.listdir('embed/pep/'):
# 	cur_pep=files.replace('.pt','')
# 	cur_seq=cur_pep
# 	data = torch.load('embed/pep/'+files)
# 	token_representations = data["representations"][33].cpu()
# 	aa_logits = model.lm_head(token_representations.cuda())[:, aa_idxs]
# 	predictions = torch.argmax(aa_logits, dim=1).tolist()
# 	gen_seq = "".join([aa_toks[i] for i in predictions])
# 	ctr=0
# 	for a, b in zip(cur_seq, gen_seq):
# 		if a != b:
# 			ctr+=1
# 	names.append(cur_pep)
# 	true_seq.append(cur_seq)
# 	decoded_seq.append(gen_seq)
# 	dist.append(ctr)
# 	norm_dist.append(ctr/len(cur_seq))
# df=pd.DataFrame(zip(names,true_seq,decoded_seq,dist,norm_dist),columns=['name','true_seq','decode_seq','distance','norm_distance'])
# df=df.sort_values(by=['norm_distance'],ascending=False)
# df.to_csv('pep_decoder.csv',index=False)






# data = torch.load('embed/test/EVVHTPETSV.pt')
# print(data['representations'][33].shape)
# print(data['mean_representations'][33].shape)
# inputs = data['representations'][33]
# inputs = tokenizer(data['representations'][33])
# outputs = model(inputs)
# print(outputs)

# esm2_t36_3B_UR50D


# noisy_prot_pep_df_path = '/content/drive/MyDrive/PepPrCLIP/data/Noisy_Dataset.csv'
# strict_prot_pep_df_path = '/content/drive/MyDrive/PepPrCLIP/data/Strict_Dataset.csv'

# noisy_df = pd.read_csv(noisy_prot_pep_df_path)
# strict_df = pd.read_csv(strict_prot_pep_df_path)

# import torch
# import esm

# model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
# batch_converter = alphabet.get_batch_converter()
# model.eval()  # disables dropout for deterministic results
# model.cuda() #push model to gpu
# token_representations = data["representations"][33].cpu()
# aa_toks = list("ARNDCEQGHILKMFPSTWYV")
# aa_idxs = [alphabet.get_idx(aa) for aa in aa_toks]
# gen_pep = token_representations + torch.randn(token_representations.shape) * 4 * token_representations.var()
# print(token_representations.shape)
# print(gen_pep.shape)
# aa_logits = model.lm_head(token_representations.cuda())[:, aa_idxs]
# print(aa_logits.shape)
# predictions = torch.argmax(aa_logits, dim=1).tolist()
# print(predictions)
# generated_pep_seq = "".join([aa_toks[i] for i in predictions])
# print(generated_pep_seq)
# pep_dict = {}
# prot_dict = {}

# for i in tqdm(range(len(noisy_df))):
#   pep_seq, prot_seq = noisy_df.loc[i][['pep_seq', 'prot_seq']]
#   batch_labels, batch_strs, batch_tokens = batch_converter([("pep_seq", pep_seq), ("prot_seq", prot_seq)])
#   batch_tokens = batch_tokens.cuda()
#   batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

#   with torch.no_grad():
#     results = model(batch_tokens, repr_layers=[33], return_contacts=False)
#   token_representations = results["representations"][33].cpu()
#   del batch_tokens

#   sequence_representations = []
#   for j, tokens_len in enumerate(batch_lens):
#     sequence_representations.append(token_representations[j, 1 : tokens_len - 1].mean(0))

#   pep_dict.update({i:sequence_representations[0]})
#   prot_dict.update({i:sequence_representations[1]})

# with open('Pep_ESM_Embeddings.pickle', 'wb') as handle:
#     pickle.dump(pep_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

# with open('Prot_ESM_Embeddings.pickle', 'wb') as handle:
#     pickle.dump(prot_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)



# def generate_peptides(min_length = 15, max_length = 18, n = 5000, num_base_peps = 100, df = noisy_df, sample_variances = range(5,22, 4)):

#   base_peptides = df.loc[(df['pep_len'] <= max_length) & (df['pep_len'] >= min_length)].pep_seq.to_list()

#   ##randomly sample 100 of these to use as base points
#   sampled_peptides = random.sample(base_peptides, num_base_peps)

#   ##embed with ESM, add random Gaussian noise on the order of
#   #5, 9, 13, 17, and 21 standard deviations

#   generated_peptides = []
#   for pep in tqdm(sampled_peptides):
#     ##GET ESM EMBEDDING
#     target_seq = pep

#     batch_labels, batch_strs, batch_tokens = batch_converter([("target_seq", target_seq)])
#     batch_tokens = batch_tokens.cuda()
#     batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

#     with torch.no_grad():
#       results = model(batch_tokens, repr_layers=[33], return_contacts=False)

#     token_representations = results["representations"][33].cpu()
#     del batch_tokens

#     num_samples_per_base = int(int(n / num_base_peps) / 5)

#     for i in sample_variances:
#       for j in range(num_samples_per_base):
#         gen_pep = token_representations + torch.randn(token_representations.shape) * i * token_representations.var()
#         aa_toks = list("ARNDCEQGHILKMFPSTWYV")
#         aa_idxs = [alphabet.get_idx(aa) for aa in aa_toks]
#         aa_logits = model.lm_head(gen_pep.cuda())[:, :, aa_idxs]
#         predictions = torch.argmax(aa_logits, dim=2).tolist()[0]
#         generated_pep_seq = "".join([aa_toks[i] for i in predictions])
#         generated_peptides.append(generated_pep_seq[1:-1])

#   return generated_peptides
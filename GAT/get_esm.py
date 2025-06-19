import pandas as pd
from transformers import AutoTokenizer, EsmForMaskedLM
import esm
import os
import torch
tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
model = EsmForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D")
model_2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
df=pd.read_csv('msa/conserved_indices.csv')
def esm_embeddings(sequence):
	model_2.eval()
	data = [('seq',sequence)]
	batch_labels, batch_strs, batch_tokens = batch_converter(data)
	batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)
	with torch.no_grad():
	    results = model_2(batch_tokens, repr_layers=[33], return_contacts=True)
	token_representations = results["representations"][33]
	return token_representations[0].tolist()
def esm_scoring(sequence):
    inputs = tokenizer(sequence, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    log_list=[]
    ctr=0
    for aas in sequence:
        position_logits = logits[0, ctr]
        probabilities = torch.nn.functional.softmax(position_logits, dim=-1)
        log_probabilities = torch.log(probabilities)
        wt_token_id = tokenizer.convert_tokens_to_ids(aas)
        wt_log_prob = log_probabilities[wt_token_id].item()
        log_list.append(wt_log_prob)
        ctr+=1
    return log_list
names=[]
avgs=[]
logps=[]
big_ctr=0
for files in os.listdir('../structure_database/'):
	if '.pdb' in files:
		base=files.split('_')[0]+'_'+files.split('_')[1]
		ctr=0
		for a in df['name']:
			if a == base:
				seq=df['seqs'][ctr]
			ctr+=1
		pep_seq=files.split('_')[2]
		full_seq=seq+pep_seq
		embeddings=esm_embeddings(full_seq)
		temp_embed=''
		for i in range(1, len(full_seq)+1):
			temp_embed+=str(sum(embeddings[i])/len(embeddings[i]))+','
		logs=esm_scoring(full_seq)
		temp_logs=''
		for a in logs:
			temp_logs+=str(a)+','
		# print(len(full_seq))
		# print(temp_embed.count(','))
		# print(temp_logs.count(','))
		names.append(files.split('.')[0])
		avgs.append(temp_embed[:-1])
		logps.append(temp_logs[:-1])
		big_ctr+=1
	if big_ctr % 100 == 0:
		print(big_ctr)
df2=pd.DataFrame(zip(names, avgs, logps),columns=['name','avgs','logps'])
df2.to_csv('pdz_esm_stats.csv',index=False)

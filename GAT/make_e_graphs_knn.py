import os
import os.path as osp
import torch
from torch_geometric.data import Data, Dataset
import torch_geometric.transforms as T
import pandas as pd
import esm
from torch_geometric.utils import to_networkx, to_undirected, degree
import networkx as nx
import matplotlib.pyplot as plt
import math
#T.NormalizeFeatures()
class PDZDataset(Dataset):
	def __init__(self, root, transform=None, pre_transform=None, pre_filter=None):
		super().__init__(root, transform, pre_transform, pre_filter)
	
	@property
	def raw_file_names(self):
		return ['file.pt']

	@property
	def processed_file_names(self):
		return ['file.pt']
    
	def process(self):
		idx = 0
		#for raw_path in self.raw_paths:
		for files in os.listdir('profaff_graphs/raw/'):
			# Read data from `raw_path`.
			if osp.isfile(osp.join(self.processed_dir, f'data_{idx}.pt'))==False:
				data = torch.load('profaff_graphs/raw/'+files)
				if self.pre_filter is not None and not self.pre_filter(data):
					continue
				if self.pre_transform is not None:
					data = self.pre_transform(data)
				torch.save([data,files], osp.join(self.processed_dir, f'data_{idx}.pt'))
			idx += 1

	def len(self):
		ctr=0
		for files in os.listdir('profaff_graphs/raw/'):
			ctr+=1
		return ctr

	def get(self, idx):
		data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
		return data

class PDZDatasetTest(Dataset):
	def __init__(self, root, transform=None, pre_transform=None, pre_filter=None):
		super().__init__(root, transform, pre_transform, pre_filter)
	
	@property
	def raw_file_names(self):
		return ['file.pt']

	@property
	def processed_file_names(self):
		return ['file.pt']
    
	def process(self):
		idx = 0
		#for raw_path in self.raw_paths:
		for files in os.listdir('profaff_graphs_test/raw/'):
			# Read data from `raw_path`.
			if osp.isfile(osp.join(self.processed_dir, f'data_{idx}.pt'))==False:
				data = torch.load('profaff_graphs_test/raw/'+files)
				if self.pre_filter is not None and not self.pre_filter(data):
					continue
				if self.pre_transform is not None:
					data = self.pre_transform(data)
				torch.save([data,files], osp.join(self.processed_dir, f'data_{idx}.pt'))
			idx += 1

	def len(self):
		ctr=0
		for files in os.listdir('profaff_graphs_test/raw/'):
			ctr+=1
		return ctr

	def get(self, idx):
		data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
		return data

def esm_embeddings(sequence):
	model.eval()
	data = [('seq',sequence)]
	batch_labels, batch_strs, batch_tokens = batch_converter(data)
	batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)
	with torch.no_grad():
	    results = model(batch_tokens, repr_layers=[33], return_contacts=True)
	token_representations = results["representations"][33]
	return token_representations[0].tolist()

# def get_indices(pose,cutoff):
# 	pep_coords=[]
# 	for i in range(10):
# 		pep_coords.append(find_atom_coords(pose, len(pose.sequence())-i))
# 	#cterm_coords=find_atom_coords(pose, len(pose.sequence()))
# 	distances=[]
# 	for i in range(len(pose.chain_sequence(1))):
# 		temp=[]
# 		for j in pep_coords:
# 			temp.append(get_distance(j, find_atom_coords(pose, i+1)))
# 		distances.append([i+1,min(temp)])
# 	distances.sort(key=lambda x:x[1])
# 	index_list=[]
# 	for a in distances[:cutoff]:
# 		index_list.append(a[0])
# 	ctr=1
# 	for b in chain_selector('B').apply(pose):
# 		if b == 1:
# 			index_list.append(ctr)
# 		ctr+=1
# 	return index_list

# def get_distance_matrix(pose):
# 	matrix=[]
# 	for i in range(len(pose.sequence())):
# 		temp=[]
# 		ref_coord=find_atom_coords(pose, i+1)
# 		for j in range(len(pose.sequence())):
# 			target_coord=find_atom_coords(pose, j+1)
# 			temp.append(get_distance(ref_coord, target_coord))
# 		matrix.append(temp)
# 	return matrix

def visualize_graph(G, color):
    plt.figure(figsize=(7,7))
    plt.xticks([])
    plt.yticks([])
    nx.draw_networkx(G, pos=nx.spring_layout(G, seed=42), with_labels=True,
                     node_color=color, cmap="Set1")
    plt.show()

def generate_graph(file,sequence,indices,class_,connections,dist_matrix, energy_matrix):	
	edge_attr=[]
	edge_index=[]
	x=[]
	alphabet_dict = {'A': 0,'C': 1,'D': 2,'E': 3,'F': 4,'G': 5,'H': 6,'I': 7,'K': 8,'L': 9,'M': 10,'N': 11,'P': 12,'Q': 13,'R': 14,'S': 15,'T': 16,'V': 17,'W': 18,'Y': 19}
	ss_dict = {'E': 0, 'L': 1, 'H': 2}
	pi_dict = {'A': 6.11,'C': 5.15,'D': 2.98,'E': 3.08,'F': 5.76,'G': 6.06,'H': 7.64,'I': 6.04,'K': 9.47,'L': 6.04,'M': 5.71,'N': 5.43,'P': 6.30,'Q': 5.65,'R': 10.76,'S': 5.70,'T': 5.60,'V': 6.02,'W': 5.88,'Y': 5.63}
	for i, j, k in zip(df_esm['name'],df_esm['avgs'],df_esm['logps']):
		if i == file.replace('.pdb',''):
			esm_avgs=j
			esm_logps=k
			break
	esm_avgs_list=esm_avgs.split(',')
	esm_logps_list=esm_logps.split(',')
	# print(len(esm_avgs_list))
	# esm_rep=esm_embeddings(sequence+pep)
	# print(len(esm_rep))
	# print(len(esm_rep[0]))
	# print(len(sequence+pep))
	# print(pep_indices)
	# pose=pose_from_pdb('../GOLD_decoys/'+file)
	new_indices=[]
	for i in indices.split(','):
		new_indices.append(int(i))
	new_indices.sort()
	mapping={}
	ctr=0
	for a in new_indices:
		mapping[a]=ctr
		ctr+=1
	ctr=0
	for i in indices.split(','):
		cur_connections=connections.split(';')[ctr]
		cur_distances=dist_matrix.split(';')[ctr]
		cur_energies=energy_matrix.split(';')[ctr]
		ref_index=mapping[int(i)]
		connect_ctr=0
		for j, k, l in zip(cur_connections.split(','), cur_distances.split(','), cur_energies.split(',')):
			target_index=mapping[int(j)]
			if [ref_index, target_index] not in edge_index: #and [target_index, ref_index] not in edge_index and target_index != ref_index:
				edge_index.append([ref_index, target_index])
				#edge_index.append([target_index, ref_index])
				seq_dist=abs(int(i)-int(j))
				# edge_attr_list=[seq_dist,float(k)]
				# for m in l.split(':'):
				# 	edge_attr_list.append(float(m))
				# edge_attr.append(edge_attr_list)
				#edge_attr.append([seq_dist, float(k), math.exp(-1*float(l))])
				#edge_attr.append([float(l), seq_dist])
				edge_attr.append([seq_dist, float(k), float(l)])
				connect_ctr+=1
		ctr+=1
	# d={}
	# for i in range(58):
	# 	d[str(i)]=0
	# for j in edge_index:
	# 	d[str(j[0])]+=1
	# 	#d[str(j[1])]+=1
	# print(d)
	for i in indices.split(','):
		if int(i) in range(max(new_indices)-10, max(new_indices)+1):
			temp=[1]
		else:
			temp=[0]
		curr_avg=float(esm_avgs_list[int(i)])
		temp.append(curr_avg)
		curr_logp=float(esm_logps_list[int(i)])
		
		# for k in range(9):
		# 	temp.append(float(j.split(':')[k]))
		#print(j)
		#print(math.exp(-1 * float(j)))
		#temp.append(float(j))
		#temp.append(float(k))
		#temp.append(curr_logp)
		curr_aa=sequence[int(i)]
		#curr_ss=str(sec[int(i)])
		#frr='ELH'
		#temp.append(pi_dict[curr_aa])
		#temp.append(alphabet_dict[curr_aa])
		#print(cur_ss)
		for keys, values in alphabet_dict.items():
			if keys==curr_aa:
				temp.append(1)
			else:
				temp.append(0)
		# for z in range(3):
		#  	if z == frr.index(curr_ss):
		#  		temp.append(1)
		#  	else:
		#  		temp.append(0)
		x.append(temp)
		#print(temp)
	# print(x)
	# print(len(x))
	# print(len(x[0]))
	x=torch.tensor(x, dtype=torch.float)
	edge_index=torch.tensor(edge_index, dtype=torch.long)
	edge_attr=torch.tensor(edge_attr, dtype=torch.float)
	# edge_index_nodir=to_undirected(edge_index)
	# print(len(edge_index.t().contiguous()))
	# print(len(edge_index_nodir))
	# ind_og=[]
	# ind_new=[]
	# for a, b in zip(edge_index_nodir[0], edge_index_nodir[1]):
	# 	ind_new.append(str(a)+','+str(b))
		
	# for c, d in zip(edge_index.t().contiguous()[0], edge_index.t().contiguous()[1]):
	# 	ind_og.append(str(c)+','+str(d))
	# print('here')
	# for a in ind_new:
	# 	if a not in ind_og:
	# 		print(a)
	if class_=='1':
		y=torch.tensor([1])
	else:
		y=torch.tensor([0])
	data=Data(x=x, edge_index=edge_index.t().contiguous(), edge_attr=edge_attr, y=y)
	# print(data.is_directed())
	# data2=Data(x=x, edge_index=edge_index_nodir, edge_attr=edge_attr, y=y)
	# print(data2.is_directed())
	return data

big_ctr=0
ctr1=0
ctr0=0
ctr0_cut=5
ctr1_cut=5
# model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
# batch_converter = alphabet.get_batch_converter()
#df=pd.read_csv('pm_conserved_indices_full.csv')
#df_pep=pd.read_csv('msa/conserved_indices_peptide.csv')
df_esm=pd.read_csv('pdz_esm_stats.csv')
df_interface=pd.read_csv('dist_ie_matrix_bi_4mer_30_tote_sasa_ss.csv')
df_test=pd.read_csv('msa/profaff_test_pep.csv')
test_list=list(df_test['ID'])
file_list=[]
name_list=[]
test_ctr=0
train_ctr=0
for files in os.listdir('../GOLD_decoys/'):
	#if '.pdb' in files and 'HTRA' in files:
	#base=files.split('_')[0]+'_'+files.split('_')[1]
	# ctr=0
	# #if big_ctr >= 58900:
	# #print(files)
	# for a in df_interface['name']:
	# 	if a == files.replace('.pdb',''):
	# 		nodes=df_interface['interface'][ctr]
	# 		edges=df_interface['connect'][ctr]
	# 		seq=df_interface['seq'][ctr]
	# 		dist_mat=df_interface['dist'][ctr]
	# 		int_mat=df_interface['ie'][ctr]
	# 		#tote=df_interface['total_e_split'][ctr]
	# 		# tote=df_interface['total_e'][ctr]
	# 		# cur_sasa=df_interface['sasa'][ctr]
	# 		# cur_ss=df_interface['ss'][ctr]
	# 		#print(seq)
	# 		#print(cur_ss)
	# 	ctr+=1
	# indices=[]
	# percents=[]
	# for a, b in zip(inds.split(','), pers.split(',')):
	# 	indices.append(int(a))
	# 	percents.append(float(b))
	# pep_seq=files.split('_')[2]
	# #print(pep_seq)
	# ctr=0
	# for a in df_pep['name']:
	# 	if a == pep_seq:
	# 		pep_inds=df_pep['indices'][ctr]
	# 		pep_pers=df_pep['percents'][ctr]
	# 	ctr+=1
	# pep_indices=[]
	# pep_percents=[]
	# for a, b in zip(pep_inds.split(','), pep_pers.split(',')):
	# 	if int(a) > 5:
	# 		pep_indices.append(int(a)-1)
	# 		pep_percents.append(float(b))
	if '_0_afd' in files:
		# if ctr0<ctr0_cut:
		ctr0+=1
		# indices=get_indices(pose, 20)
		# matrix=get_distance_matrix(pose)
		#curr_graph=generate_graph(files,seq,nodes,'0',edges,dist_mat,int_mat)
		# print(curr_graph.num_nodes)
		#curr_graph=generate_graph(pose.sequence(), indices,'0', matrix, model, alphabet, batch_converter)
		# print(curr_graph.validate(raise_on_error=True))
		# print(curr_graph.num_nodes)
		# print(curr_graph.num_edges)
		# print(curr_graph.num_node_features)
		# print(curr_graph.has_isolated_nodes())
		# print(curr_graph.has_self_loops())
		# print(curr_graph.is_directed())
		# print(curr_graph['x'])
		# print(curr_graph['edge_index'])
		# print(curr_graph)
		cur_name = 'data_0_'+str(big_ctr)+'.pt'
		if files in test_list:
			#torch.save(curr_graph, 'profaff_graphs_test/raw/data_0_'+str(big_ctr)+'.pt')
			test_ctr+=1
		else:
			#torch.save(curr_graph, 'profaff_graphs/raw/data_0_'+str(big_ctr)+'.pt')
			train_ctr+=1
	elif '_1_afd' in files:
		# if ctr0<ctr0_cut:
		ctr1+=1
		# indices=get_indices(pose, 20)
		# matrix=get_distance_matrix(pose)
		#curr_graph=generate_graph(files,seq,nodes,'1',edges,dist_mat,int_mat)
		# print(curr_graph.num_nodes)
		#curr_graph=generate_graph(pose.sequence(), indices,'0', matrix, model, alphabet, batch_converter)
		# print(curr_graph.validate(raise_on_error=True))
		# print(curr_graph.num_nodes)
		# print(curr_graph.num_edges)
		# print(curr_graph.num_node_features)
		# print(curr_graph.has_isolated_nodes())
		# print(curr_graph.has_self_loops())
		# print(curr_graph.is_directed())
		# print(curr_graph['x'])
		# print(curr_graph['edge_index'])
		# print(curr_graph)
		cur_name = 'data_1_'+str(big_ctr)+'.pt'
		if files in test_list:
			#torch.save(curr_graph, 'profaff_graphs_test/raw/data_1_'+str(big_ctr)+'.pt')
			test_ctr+=1
		else:
			#torch.save(curr_graph, 'profaff_graphs/raw/data_1_'+str(big_ctr)+'.pt')
			train_ctr+=1
	file_list.append(files)
	name_list.append(cur_name)
	#torch.save(curr_graph, 'graphs/raw/'+files.replace('.pdb','')+'.pt')
	#print(indices)
	#file_list.append('data_0_'+str(big_ctr)+'.pt')
	# elif '_1_afd' in files:
	# 	# if ctr1<ctr1_cut:
	# 	ctr1+=1
	# 	# pose=pose_from_pdb('../structure_database/'+files)
	# 	# indices=get_indices(pose, 20)
	# 	# matrix=get_distance_matrix(pose)
	# 	curr_graph=generate_graph(files,seq,nodes,'1',edges,dist_mat,int_mat,tote, cur_sasa, cur_ss)
	# 	# print(curr_graph.num_nodes)
	# 	# curr_graph=generate_graph(pose.sequence(), indices, '1', matrix, model, alphabet, batch_converter)
	# 	# curr_graph.validate(raise_on_error=True)
	# 	#print(indices)
	# 	# print(curr_graph.validate(raise_on_error=True))
	# 	# print(curr_graph.num_nodes)
	# 	# print(curr_graph.num_edges)
	# 	# print(curr_graph.num_node_features)
	# 	# print(curr_graph.has_isolated_nodes())
	# 	# print(curr_graph.has_self_loops())
	# 	# print(curr_graph.is_directed())
	# 	# print(curr_graph['x'])
	# 	# print(curr_graph['edge_index'])
	# 	# print(curr_graph)
	# 	# if files in test_list:
	# 	# 	torch.save(curr_graph, 'knn_test_4mer/raw/data_1_'+str(big_ctr)+'.pt')
	# 	# 	test_ctr+=1
	# 	# else:
	# 	# 	torch.save(curr_graph, 'knn_4mer/raw/data_1_'+str(big_ctr)+'.pt')
	# 	# 	train_ctr+=1
	# 	torch.save(curr_graph, 'HTRA/graphs/raw/data_1_'+str(big_ctr)+'.pt')
	# 	file_list.append('data_1_'+str(big_ctr)+'.pt')
	big_ctr+=1
	if (big_ctr)%100==0:
		print('-----')
		print('Total: '+str(big_ctr))
		print('Negatives: '+str(ctr0))
		print('Positives: '+str(ctr1))
		print('Train/Val: '+str(train_ctr))
		print('Test: '+str(test_ctr))
		print('-----')
	# if big_ctr == 1:
	# 	break
	
	# if ctr0>=ctr0_cut and ctr1>=ctr1_cut:
	# 	break
df = pd.DataFrame(zip(file_list, name_list), columns=['file','name'])
df.to_csv('files_names.csv',index=False)
# set_=PDZDataset(root='profaff_graphs/')
# set_.process()
# set_test=PDZDatasetTest(root='profaff_graphs_test/')
# set_test.process()
# print(set_.len())
# print(set_test.len())
# curr_graph=set_.get(0)[0]
# print(curr_graph.validate(raise_on_error=True))
# print(curr_graph.num_nodes)
# print(curr_graph.num_edges)
# print(curr_graph.num_node_features)
# print(curr_graph.has_isolated_nodes())
# print(curr_graph.has_self_loops())
# #print(curr_graph.is_directed())
#print(curr_graph['x'])
# print(curr_graph['y'])
# print(curr_graph['edge_index'])
# print(set_.num_features)
# print(set_.num_classes)
# print(curr_graph)
# G = to_networkx(curr_graph, to_undirected=True)
# visualize_graph(G, color=curr_graph.x)
# deg=degree(curr_graph.edge_index[0],curr_graph.num_nodes)
# print(deg)
# print(len(deg))
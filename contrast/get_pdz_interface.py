import os
import pandas as pd
from pyrosetta import *
init()
from joey_utils import chain_selector, intergroup_selector, selector_intersection, find_atom_coords, get_distance
names=[]
seqs=[]
inidices=[]
for files in os.listdir('../GOLD_relax/'):
	pose=pose_from_pdb('../GOLD_relax/'+files)
	md = []
	cha = chain_selector('A')
	chb = chain_selector('B')
	# interface_sel = selector_intersection(intergroup_selector(cha, chb),cha)
	# interface = ''.join([str(i)+',' for i, x in enumerate(interface_sel.apply(pose)) if x == 1])[:-1]
	# print(interface)
	cha_ind = [i+1 for i, x in enumerate(cha.apply(pose)) if x == 1]
	chb_ind = [i+1 for i, x in enumerate(chb.apply(pose)) if x == 1]
	for a in cha_ind:
		temp = []
		cha_coord = find_atom_coords(pose, a)
		for b in chb_ind:
			chb_coord = find_atom_coords(pose, b)
			cur_dist = get_distance(cha_coord, chb_coord)
			temp.append([b, cur_dist])
		temp.sort(key = lambda x:x[1])
		md.append([a, temp[0][1]])
	md.sort(key = lambda x:x[1])
	print(md)
	index_str = ''
	for i in range(30):
		index_str+=str(md[i][0])+','
	names.append(files.replace('.pdb',''))
	seqs.append(pose.chain_sequence(1))
	inidices.append(index_str[:-1])
	#inidices.append(interface)
df = pd.DataFrame(zip(names, seqs, inidices), columns=['name','seq','interface'])
df.to_csv('all_pdz_interface_seqs_closest30.csv',index=False)
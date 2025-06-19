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
from cl_model import Net
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=float, default=0.2)
args = parser.parse_args()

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
		self.att1=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads, add_bias_kv=True)
		self.att2=torch.nn.MultiheadAttention(embed_dim=2560, num_heads=args.heads, add_bias_kv=True)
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

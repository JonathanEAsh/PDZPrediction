import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset
import os
import os.path as osp
from torch.nn import Linear, LeakyReLU, BatchNorm1d, AvgPool2d, Sigmoid
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool, global_add_pool, GATConv, GATv2Conv, TransformerConv, MFConv, SAGEConv, EdgeConv, EdgePooling
import torch_geometric.transforms as T
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score
import math
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default='model_0.2_layers_3_epochs_150_lr_0.001_bs_50_acc_0.595_train_0.857')
args = parser.parse_args()
model_name = args.model_name
sp = model_name.split('_')
drop=float(sp[1])
#chn=int(args.chn)
act1=LeakyReLU(0.1)
act2=Sigmoid()
#print('CHANNELS: '+str(chn))
# os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
# ALL model_0.2_layers_3_epochs_200_lr_0.001_bs_50_acc_0.537_train_0.914 xx
# GCN model_0.1_layers_3_epochs_175_lr_0.001_bs_50_acc_0.485_train_0.846 x
# GAT model_0.2_layers_3_epochs_150_lr_0.001_bs_50_acc_0.595_train_0.857 xx
# SAGE model_0.2_layers_3_epochs_150_lr_0.0001_bs_50_acc_0.494_train_0.796 xx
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
		for files in os.listdir('../profaff_graphs/raw/'):
			# Read data from `raw_path`.
			# data = torch.load('knn/raw/'+files)
			# if self.pre_filter is not None and not self.pre_filter(data):
			# 	continue
			# if self.pre_transform is not None:
			# 	data = self.pre_transform(data)
			# torch.save(data, osp.join(self.processed_dir, f'data_{idx}.pt'))
			idx += 1

	def len(self):
		ctr=0
		for files in os.listdir('../profaff_graphs/raw/'):
			ctr+=1

		return ctr

	def get(self, idx):
		data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
		return data

class PDZDatasetVal(Dataset):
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
        for files in os.listdir('../profaff_graphs_test/raw/'):
            # Read data from `raw_path`.
            # data = torch.load('knn/raw/'+files)
            # if self.pre_filter is not None and not self.pre_filter(data):
            #   continue
            # if self.pre_transform is not None:
            #   data = self.pre_transform(data)
            # torch.save(data, osp.join(self.processed_dir, f'data_{idx}.pt'))
            idx += 1

    def len(self):
        ctr=0
        for files in os.listdir('../profaff_graphs_test/raw/'):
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
        for files in os.listdir('../../negin/graphs/raw/'):
            # Read data from `raw_path`.
            # data = torch.load('knn/raw/'+files)
            # if self.pre_filter is not None and not self.pre_filter(data):
            #   continue
            # if self.pre_transform is not None:
            #   data = self.pre_transform(data)
            # torch.save(data, osp.join(self.processed_dir, f'data_{idx}.pt'))
            idx += 1

    def len(self):
        ctr=0
        for files in os.listdir('../../negin/graphs/raw/'):
            ctr+=1

        return ctr

    def get(self, idx):
        data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
        return data

class GCN(torch.nn.Module):
    def __init__(self, hidden_channels):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GATv2Conv(22, 20, edge_dim=3, heads=2)
        self.conv2 = GATv2Conv(40, 40, edge_dim=3, heads=2)
        self.conv3 = GATv2Conv(80, 80, edge_dim=3, heads=2)
        # self.conv4 = GATv2Conv(160, 160, edge_dim=3, heads=2)
        # self.conv5 = GATv2Conv(320, 320, edge_dim=3, heads=2)
        # self.conv6 = GATv2Conv(640, 640, edge_dim=3, heads=2)
        # self.conv7 = GATv2Conv(1280, 1280, edge_dim=3, heads=2)
        
        # self.conv31 = GCNConv(22, 40)
        # self.conv32 = GCNConv(40, 80)
        # self.conv33 = GCNConv(80, 160)
        # self.conv34 = GCNConv(160, 320)
        # self.conv35 = GCNConv(320, 640)
        # self.conv36 = GCNConv(640, 1280)
        # self.conv37 = GCNConv(1280, 2560)
        
        # self.conv41 = SAGEConv(22, 40, project = True)
        # self.conv42 = SAGEConv(40, 80, project = True)
        # self.conv43 = SAGEConv(80, 160, project = True)
        # self.conv44 = SAGEConv(160, 320, project = True)
        # self.conv45 = SAGEConv(320, 640, project = True)
        # self.conv46 = SAGEConv(640, 1280, project = True)
        # self.conv47 = SAGEConv(1280, 2560, project = True)
        
        self.bn1 = BatchNorm1d(40)
        self.bn2 = BatchNorm1d(80)
        self.bn3 = BatchNorm1d(160)
        # self.bn4 = BatchNorm1d(320)
        # self.bn5 = BatchNorm1d(640)
        # self.bn6 = BatchNorm1d(1280)
        # self.bn7 = BatchNorm1d(2560)

        # self.bnc1 = BatchNorm1d(1280)
        # self.bnc2 = BatchNorm1d(640)
        
        # self.lin1 = Linear(2560, 1280)
        # self.lin2 = Linear(1280, 640)
        # self.lin3 = Linear(640, 2)

        self.bnc1 = BatchNorm1d(80)
        self.bnc2 = BatchNorm1d(40)

        self.lin1 = Linear(160, 80)
        self.lin2 = Linear(80, 40)
        self.lin3 = Linear(40, 2)

    def forward(self, x, edge_index, edge_attr, batch):
        x11 = self.conv1(x, edge_index, edge_attr)
        #x12 = self.conv31(x, edge_index)
        # x13 = self.conv41(x, edge_index)
        # x1 = self.bn1(x11 + x12 + x13)
        x1 = self.bn1(x11)
        x1 = act1(x1)
        x1 = F.dropout(x1, p=drop, training=self.training)
        
        x21 = self.conv2(x1, edge_index, edge_attr)
        #x22 = self.conv32(x1, edge_index)
        # x23 = self.conv42(x1, edge_index)
        # x2 = self.bn2(x21 + x22 + x23)
        x2 = self.bn2(x21)
        x2 = act1(x2)
        x2 = F.dropout(x2, p=drop, training=self.training)

        x31 = self.conv3(x2, edge_index, edge_attr)
        #x32 = self.conv33(x2, edge_index)
        # x33 = self.conv43(x2, edge_index)
        # x3 = self.bn3(x31 + x32 + x33)
        x3 = self.bn3(x31)
        x3 = act1(x3)
        x3 = F.dropout(x3, p=drop, training=self.training)

        # x41 = self.conv4(x3, edge_index, edge_attr)
        # x42 = self.conv34(x3, edge_index)
        # x43 = self.conv44(x3, edge_index)
        # x4 = self.bn4(x41 + x42 + x43)
        # # x4 = self.bn4(x43)
        # x4 = act1(x4)
        # x4 = F.dropout(x4, p=drop, training=self.training)

        # x51 = self.conv5(x4, edge_index, edge_attr)
        # x52 = self.conv35(x4, edge_index)
        # x53 = self.conv45(x4, edge_index)
        # x5 = self.bn5(x51 + x52 + x53)
        # # x5 = self.bn5(x53)
        # x5 = act1(x5)
        # x5 = F.dropout(x5, p=drop, training=self.training)

        # x61 = self.conv6(x5, edge_index, edge_attr)
        # x62 = self.conv36(x5, edge_index)
        # x63 = self.conv46(x5, edge_index)
        # x6 = self.bn6(x61 + x62 + x63)
        # # x6 = self.bn6(x63)
        # x6 = act1(x6)
        # x6 = F.dropout(x6, p=drop, training=self.training)

        # x71 = self.conv7(x6, edge_index, edge_attr)
        # x72 = self.conv37(x6, edge_index)
        # x73 = self.conv47(x6, edge_index)
        # x7 = self.bn7(x71 + x72 + x73)
        # # x7 = self.bn7(x73)
        # x7 = act1(x7)
        # x7 = F.dropout(x7, p=drop, training=self.training)
        
        xfinal = global_mean_pool(x3, batch)
        xfinal = act1(xfinal)
        xfinal = F.dropout(xfinal, p=drop, training=self.training)
        xclass = self.lin1(xfinal)
        xclass = self.bnc1(xclass)
        xclass = act1(xclass)
        xclass = F.dropout(xclass, p=drop, training=self.training)
        xclass2 = self.lin2(xclass)
        xclass2 = self.bnc2(xclass2)
        xclass2 = act1(xclass2)
        xclass2 = F.dropout(xclass2, p=0.5, training=self.training)
        xclass3 = self.lin3(xclass2)
        
        return xclass3

def test(loader):
    names=[]
    prob_b=[]
    prob_nb=[]
    true=[]
    pred=[]
    for data in loader:  # Iterate in batches over the training/test dataset.
        g = data[0]
        name = data[1]
        g = g.to(device=device)
        out = model(g.x, g.edge_index, g.edge_attr, g.batch)
        out = F.softmax(out, dim=1)
        names = names + list(name)
        true = true + g.y.tolist()
        prob_nb = prob_nb + out[:,0].tolist()
        prob_b = prob_b + out[:,1].tolist()
        pred = pred + out.argmax(dim=1).tolist()
    return names, true, prob_b, prob_nb, pred

#def main():
print(torch.cuda.is_available())
set_=PDZDataset(root='../profaff_graphs/')
set_val=PDZDatasetVal(root='../profaff_graphs_test/')
set_test = PDZDatasetTest(root='../../negin/graphs/')

model = torch.load('saved_models_gat/'+model_name+'.pth')
# model.load_state_dict(torch.load('saved_models/'+model_name+'.pth'))
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device=device)
print(device)

train_loader=DataLoader(set_, batch_size=100, shuffle=False)
val_loader=DataLoader(set_val, batch_size=100, shuffle=False)
test_loader=DataLoader(set_test, batch_size=100, shuffle=False)

model.eval()

train_names, train_class, train_b, train_nb, train_pred = test(train_loader)
print(len(train_names))
print(len(train_class))
print(len(train_b))
print(len(train_nb))
print(len(train_pred))
df = pd.DataFrame(zip(train_names, train_class, train_b, train_nb, train_pred), columns=['name','class','b_prob','nb_prob','pred'])
df.to_csv('prob_df/train_pred_gat.csv',index=False)

val_names, val_class, val_b, val_nb, val_pred = test(val_loader)
print(len(val_names))
print(len(val_class))
print(len(val_b))
print(len(val_nb))
print(len(val_pred))
df = pd.DataFrame(zip(val_names, val_class, val_b, val_nb, val_pred), columns=['name','class','b_prob','nb_prob','pred'])
df.to_csv('prob_df/val_pred_gat.csv',index=False)

test_names, test_class, test_b, test_nb, test_pred = test(test_loader)
print(len(test_names))
print(len(test_class))
print(len(test_b))
print(len(test_nb))
print(len(test_pred))
df = pd.DataFrame(zip(test_names, test_class, test_b, test_nb, test_pred), columns=['name','class','b_prob','nb_prob','pred'])
df.to_csv('prob_df/test_pred_gat.csv',index=False)


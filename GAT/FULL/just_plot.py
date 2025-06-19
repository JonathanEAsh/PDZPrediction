import pandas as pd
import matplotlib.pyplot as plt
dfb = pd.read_csv('gat_coord_bind.csv')
dfnb = pd.read_csv('gat_coord_nonbind.csv')
b1 = [x * 1 for x in dfb['b1']]
b2 = [x * 1 for x in dfb['b2']]
nb1 = [x * 1 for x in dfnb['nb1']]
nb2 = [x * 1 for x in dfnb['nb2']]
plt.figure(figsize=(16, 16), layout='constrained')
#plt.hexbin(b1,b2,cmap='Blues',mincnt=1)
#plt.hexbin(nb1,nb2,cmap='Reds',mincnt=1)
plt.scatter(b1, b2, color='blue', label='Binders', s=100, alpha=0.5)
plt.scatter(nb1, nb2, color='red', label='Nonbinders', s=100, alpha=0.5)
#plt.title('t-SNE Dimensionality Reduction of GAT-Encoded\nValidation Set Grouped By Activity', size=45)
#plt.legend(loc = 'lower right', prop={'size':45})
plt.tick_params(left=False, bottom=False)
plt.xticks([])
plt.yticks([])
lgnd = plt.legend(fontsize=30, loc='upper right', markerscale=3)
for handle in lgnd.legendHandles:
	handle.set_alpha(1)
plt.savefig('new_gat.png')
plt.show()


dfb = pd.read_csv('esm_coord_bind.csv')
dfnb = pd.read_csv('esm_coord_nonbind.csv')
b1 = [x * 1 for x in dfb['b1']]
b2 = [x * 1 for x in dfb['b2']]
nb1 = [x * 1 for x in dfnb['nb1']]
nb2 = [x * 1 for x in dfnb['nb2']]
plt.figure(figsize=(16, 16), layout='constrained')
#plt.hexbin(b1,b2,cmap='Blues',mincnt=1)
#plt.hexbin(nb1,nb2,cmap='Reds',mincnt=1)
plt.scatter(b1, b2, color='blue', label='Binders', s=100, alpha=0.5)
plt.scatter(nb1, nb2, color='red', label='Nonbinders', s=100, alpha=0.5)
#plt.title('t-SNE Dimensionality Reduction of GAT-Encoded\nValidation Set Grouped By Activity', size=45)
#plt.legend(loc = 'lower right', prop={'size':45})
plt.tick_params(left=False, bottom=False)
plt.xticks([])
plt.yticks([])
lgnd = plt.legend(fontsize=30, loc='upper right', markerscale=3)
for handle in lgnd.legendHandles:
	handle.set_alpha(1)
plt.savefig('new_esm.png')
plt.show()

# plt.figure(figsize=(16, 16), layout='constrained')
# plt.scatter(nb1, nb2, color='red', label='nonbind', s=100, alpha=0.5)
# plt.scatter(b1, b2, color='blue', label='bind', s=100, alpha=0.5)
# plt.tick_params(left=False, bottom=False)
# plt.xticks([])
# plt.yticks([])
# plt.savefig('bind_on_top.png')
# plt.show()
# plt.savefig('tsne_val_gat_alt.png')
# plt.close()

# dfb = pd.read_csv('esm_coord_bind.csv')
# dfnb = pd.read_csv('esm_coord_nonbind.csv')
# b1 = [x * 1 for x in dfb['b1']]
# b2 = [x * 1 for x in dfb['b2']]
# nb1 = [x * 1 for x in dfnb['nb1']]
# nb2 = [x * 1 for x in dfnb['nb2']]
# plt.figure(figsize=(16, 16), layout='constrained')
# #plt.hexbin(b1,b2,cmap='Blues',mincnt=1)
# #plt.hexbin(nb1,nb2,cmap='Reds',mincnt=1)
# plt.scatter(b1, b2, color='blue', label='bind', s=100, marker='^', alpha=0.5)
# plt.scatter(nb1, nb2, color='red', label='nonbind', s=100, marker='v', alpha=0.5)
# # plt.title('t-SNE Dimensionality Reduction of ESM-Encoded\nValidation Set Grouped By Activity', size=45)
# #plt.legend(loc = 'lower right', prop={'size':45})
# plt.tick_params(left=False, bottom=False)
# plt.xticks([])
# plt.yticks([])
# plt.savefig('tsne_esm_val.png')
# plt.close()
import pathlib
import torch
import pandas as pd
from esm import FastaBatchedDataset, pretrained
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
def extract_embeddings(model_name, fasta_file, output_dir, tokens_per_batch=4096, seq_length=1022,repr_layers=[33]):
    
    model, alphabet = pretrained.load_model_and_alphabet(model_name)
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()
        
    dataset = FastaBatchedDataset.from_file(fasta_file)
    batches = dataset.get_batch_indices(tokens_per_batch, extra_toks_per_seq=1)

    data_loader = torch.utils.data.DataLoader(
        dataset, 
        collate_fn=alphabet.get_batch_converter(seq_length), 
        batch_sampler=batches
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_list = []
    names =[]
    with torch.no_grad():
        for batch_idx, (labels, strs, toks) in enumerate(data_loader):

            print(f'Processing batch {batch_idx + 1} of {len(batches)}')
            if torch.cuda.is_available():
                toks = toks.to(device="cuda", non_blocking=True)

            out = model(toks, repr_layers=repr_layers, return_contacts=False)
            # print(out.keys())
            logits = out["logits"].to(device="cpu")
            representations = {layer: t.to(device="cpu") for layer, t in out["representations"].items()}
            # print(logits.shape)
            # print(representations[33].shape)
            # print(representations[33][0].shape)
            # print(representations[33][0][1:-1].mean(dim=0))
            for i, label in enumerate(labels):
                entry_id = label.split()[0]
                
                #filename = output_dir / f"{entry_id}.pt"
                filename = f"{entry_id}"
                truncate_len = min(seq_length, len(strs[i]))

                result = {"entry_id": entry_id}
                result["mean_representations"] = {
                        layer: t[i, 1 : truncate_len + 1].mean(0).clone()
                        for layer, t in representations.items()
                    }
                result["representations"] = {
                        layer: t[i, 1 : truncate_len + 1].clone()
                        for layer, t in representations.items()
                    }
                # print(result["mean_representations"][33].shape)
                # print(result["representations"][33].shape)
                #torch.save(result, filename)
                out_list.append(result["mean_representations"][33].tolist())
                names.append(filename)
    return out_list, names
model_name = 'esm2_t36_3B_UR50D'
fasta_file = pathlib.Path('old_models/full_pdz_seqs_val.fa')
output_dir = pathlib.Path('esm_embed/')

output, names = extract_embeddings(model_name, fasta_file, output_dir)
print(len(output[0]))
print(names[0])
print(len(output))
print(len(names))
column_list=[]
ctr=0
for i in range(len(output[0])):
    column_list.append(ctr)
    ctr+=1
df=pd.DataFrame(output, columns=column_list)
print(df.shape)
n_components = 2
tsne = TSNE(n_components)
tsne_result = tsne.fit_transform(df)
print(tsne_result.shape)
tsne_1_b=[]
tsne_2_b=[]
tsne_1_nb=[]
tsne_2_nb=[]

for a, b, c in zip(names, tsne_result[:,0], tsne_result[:,1]):
    if '_1_afd' in a:
        tsne_1_b.append(b)
        tsne_2_b.append(c)
    else:
        tsne_1_nb.append(b)
        tsne_2_nb.append(c)
plt.figure(figsize=(8, 8), layout='constrained')
plt.scatter(tsne_1_b, tsne_2_b, color='blue', label='bind',s=5)
plt.scatter(tsne_1_nb, tsne_2_nb, color='red', label='nonbind',s=5)

df2 = pd.DataFrame(zip(tsne_1_b, tsne_2_b), columns=['b1','b2'])
df2.to_csv('esm_coord_bind.csv',index=False)
df2 = pd.DataFrame(zip(tsne_1_nb, tsne_2_nb), columns=['nb1','nb2'])
df2.to_csv('esm_coord_nonbind.csv',index=False)


plt.title('t-SNE Dimensionality Reduction of ESM-Encoded Profaff Database\nGrouped By Activity')
plt.legend()
plt.savefig('tsne_esm.png')
plt.close()
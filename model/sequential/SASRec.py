import math
import torch
import torch.nn as nn
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.conf import OptionConf
from util.sampler import next_batch_sequence, next_batch_sequence_visualize
from util.structure import PointWiseFeedForward
from util.loss_torch import l2_reg_loss
import os
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.nn.functional import cosine_similarity


# Paper: Self-Attentive Sequential Recommendation
# Code Referred: https://github.com/pmixer/SASRec.pytorch/


class SASRec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(SASRec, self).__init__(conf, training_set, test_set)
        self.conf = conf
        self.training_set = training_set
        self.test_set = test_set
        self.userNum = len(self.test_set)
        args = OptionConf(self.config['SASRec'])
        block_num = int(args['-n_blocks'])
        drop_rate = float(args['-drop_rate'])
        head_num = int(args['-n_heads'])
        self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num, head_num, drop_rate)
        # for param in self.mlp.parameters():
        #     param.requires_grad = False
        self.rec_loss = torch.nn.BCEWithLogitsLoss()
        self.poison_weight = self.config['poison_weight']

    def train(self, target_item, stage, epochs=None, optimizer=None):
        model = self.model.cuda()
        if optimizer is None: optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        if epochs is not None:
            maxEpoch = epochs
        else:
            maxEpoch = self.maxEpoch

        for epoch in range(maxEpoch):
            model.train()
            for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)):
                seq, pos, y, neg_idx, _ = batch
                seq_emb = model.forward(seq, pos)       # batch*50*64
                rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                batch_loss = rec_loss + l2_reg_loss(self.reg, model.item_emb)
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 50 == 0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', batch_loss.item())

            model.eval()
            attack_recall = self.fast_evaluation(epoch, target_item, stage, model)

            # t-SNE visualize
            # if epoch >= 0 and epoch % 5 == 0:
            #     self.get_embedding(model, epoch)

        return attack_recall

    def get_embedding(self, model, epoch):
        target_item_id = int(self.config["target_item"])
        all_seqs = []
        all_embs = []
        for n, batch in enumerate(next_batch_sequence_visualize(self.data, self.batch_size, max_len=self.max_len)):
            seq, pos, y, neg_idx, _ = batch
            seq_emb = model.forward(seq, pos)  # batch*50*64

            # differentiate target item and other items
            all_seqs.append(seq)
            all_embs.append(seq_emb)

        all_embs = torch.cat(all_embs, dim=0)

        target_embs = []
        other_embs = []
        count = 0
        for seq in all_seqs[0]:
            if target_item_id not in seq:
                continue
            target_item_index = seq.tolist().index(target_item_id)          # 1
            target_emb_copy = all_embs[count][target_item_index].view(-1, int(self.config["embedding.size"])).clone().detach()      # target_item_len * dim
            target_embs.append(target_emb_copy)
            non_target_embs = torch.cat([
                all_embs[count][:target_item_index, :],                 # Embeddings before the target
                all_embs[count][target_item_index + 1:, :]              # Embeddings after the target
            ], dim=0)
            other_embs.append(non_target_embs)                          # 49 * dim [(seq_len-target_item_len) * dim]
            # all_embs[count][target_item_index] = torch.zeros_like(all_embs[count][target_item_index].detach().cpu())
            count += 1

        def visualize_tSNE(target_embs, epoch):
            # target_embs: [tensor1, tensor2,..., tensor189], tensor:[1,64]
            target_embs = torch.cat(target_embs, dim=0)

            # Create labels to differentiate target from non-target embeddings
            labels = np.array([1] * target_embs.shape[0])
            target_embs_np = target_embs.detach().cpu().numpy()

            # Run t-SNE
            tsne = TSNE(n_components=2, perplexity=30, random_state=42)
            tsne_results = tsne.fit_transform(target_embs_np)

            # Calculate the range for x and y with a margin
            x_min, x_max = tsne_results[:, 0].min() - 5, tsne_results[:, 0].max() + 5
            y_min, y_max = tsne_results[:, 1].min() - 5, tsne_results[:, 1].max() + 5

            # Plotting the results with explicit color settings
            plt.figure(figsize=(10, 6))
            colors = ['red' if label == 1 else 'blue' for label in labels]  # Red for target, blue for all others
            plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=colors, alpha=0.5, s=10)

            plt.xlim(-20, 20)
            plt.ylim(-15, 15)

            plt.title('Distribution of target items with diversity', fontsize=11, fontname='DejaVu Sans', fontweight=600)
            plt.xlabel('t-SNE Dimension 1', fontsize=14, fontname='DejaVu Sans')
            plt.ylabel('t-SNE Dimension 2', fontsize=14, fontname='DejaVu Sans')

            if not os.path.exists(f'./figures/tSNE/{self.config["dataset.name"]}/nodiversity'):
                os.makedirs(f'./figures/tSNE/{self.config["dataset.name"]}/nodiversity')
            plt.savefig(f'./figures/tSNE/{self.config["dataset.name"]}/nodiversity/targetOnly_MSE_2020_11_{epoch}.pdf')
            plt.close()

        def visualize_tSNE_cluster(target_embs, other_embs, epoch):
            from sklearn.cluster import KMeans
            # classify all_embs into 5 clusters
            # Combine embeddings
            # target_embs: [tensor1, tensor2,..., tensor189], tensor:[1,64]
            # other_embs: [tensor1, tensor2, ..., tensor189], tensor:[49,64]
            target_embs = torch.cat(target_embs, dim=0).cpu().detach().numpy()
            other_embs = torch.cat(other_embs, dim=0).cpu().detach().numpy()
            # other_embs = other_embs.view(-1, int(self.config["embedding.size"])).cpu().detach().numpy()

            n_clusters = 5
            kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=0)
            labels = kmeans.fit_predict(other_embs)

            # combined_embs = torch.cat((target_embs, other_embs), dim=0)
            combined_embs = np.vstack((target_embs, other_embs))

            # Create labels to differentiate target from non-target embeddings
            # labels = np.array([n_clusters] * target_embs.shape[0] + labels)
            labels = np.concatenate([np.array([n_clusters] * target_embs.shape[0]), labels])

            # Run t-SNE
            tsne = TSNE(n_components=2, random_state=42)
            # other_embs_2d = tsne.fit_transform(other_embs)      # 9261*2
            # target_embs_2d = tsne.fit_transform(target_embs)    # 189*2

            tsne_results = tsne.fit_transform(combined_embs)

            # Plotting the results with explicit color settings
            plt.figure(figsize=(10, 8))
            # Plot non-target embeddings
            plt.scatter(tsne_results[target_embs.shape[0]:, 0], tsne_results[target_embs.shape[0]:, 1], s=10,
                        c=labels[target_embs.shape[0]:], cmap='viridis', alpha=0.8)
            # Plot target embeddings
            plt.scatter(tsne_results[:target_embs.shape[0], 0], tsne_results[:target_embs.shape[0], 1], color='red', s=10, label='Target Embeddings')
            plt.colorbar()
            plt.title('t-SNE Visualization of Embeddings')
            plt.xlabel('t-SNE Dimension 1')
            plt.ylabel('t-SNE Dimension 2')
            plt.legend()

            if not os.path.exists(f'./figures/tSNE/{self.config["dataset.name"]}'):
                os.makedirs(f'./figures/tSNE/{self.config["dataset.name"]}')
            plt.savefig(f'./figures/tSNE/{self.config["dataset.name"]}/Cluster_SASRec_ssl_plot_{epoch}.pdf')
            plt.show()
            plt.close()

        # visualize_tSNE(target_embs, epoch)
        # exit()

    def calculate_loss(self, seq_emb, y, neg, pos):
        y_emb = self.model.item_emb[y]
        neg_emb = self.model.item_emb[neg]
        pos_logits = (seq_emb * y_emb).sum(dim=-1)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1)
        pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
        indices = np.where(pos != 0)
        loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
        loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
        return loss

    def predict(self, seq, pos, seq_len):
        with torch.no_grad():
            seq_emb = self.model.forward(seq, pos)       # 256*50*64
            last_item_embeddings = [seq_emb[i, last-1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]         # 256*64
            score = torch.matmul(torch.cat(last_item_embeddings, 0), self.model.item_emb.transpose(0, 1))     # 256*12093 1个batch的用户对所有物品的评分

        return score.cpu().numpy(), last_item_embeddings


class SASRec_Model(nn.Module):
    def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
        super(SASRec_Model, self).__init__()
        self.data = data
        self.emb_size = emb_size
        self.block_num = n_blocks
        self.head_num = n_heads
        self.drop_rate = drop_rate
        self.max_len = max_len
        self._init_model()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num+1, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len+1, self.emb_size)))
        self.attention_layer_norms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layer_norms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()
        self.emb_dropout = torch.nn.Dropout(self.drop_rate)
        self.last_layer_norm = torch.nn.LayerNorm(self.emb_size, eps=1e-8)

        for n in range(self.block_num):
            self.attention_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
            new_attn_layer = torch.nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate)
            self.attention_layers.append(new_attn_layer)
            self.forward_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
            new_fwd_layer = PointWiseFeedForward(self.emb_size, self.drop_rate)
            self.forward_layers.append(new_fwd_layer)

    def forward(self, seq, pos):
        # model is on the cuda, so all the
        seq_emb = self.item_emb[seq]                                  # 256*50*64
        seq_emb *= self.emb_size ** 0.5
        pos_emb = self.pos_emb[pos]
        seq_emb += pos_emb
        seq_emb = self.emb_dropout(seq_emb)
        timeline_mask = torch.BoolTensor(seq == 0).cuda()
        seq_emb *= ~timeline_mask.unsqueeze(-1)
        tl = seq_emb.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
        for i in range(len(self.attention_layers)):
            seq_emb = torch.transpose(seq_emb, 0, 1)        # 50*256*64
            #attention_input = seq_emb
            normalized_emb = self.attention_layer_norms[i](seq_emb)
            mha_outputs, _ = self.attention_layers[i](normalized_emb, seq_emb, seq_emb, attn_mask=attention_mask)
            seq_emb = normalized_emb + mha_outputs
            seq_emb = torch.transpose(seq_emb, 0, 1)        # 256*50*64
            seq_emb = self.forward_layer_norms[i](seq_emb)
            seq_emb = self.forward_layers[i](seq_emb)
            seq_emb *= ~timeline_mask.unsqueeze(-1)
        seq_emb = self.last_layer_norm(seq_emb)
        return seq_emb                                                 # batch*seq_len*dim

import torch
from base.recommender import Recommender
from data.sequence import Sequence
from util.algorithm import find_k_largest
from util.evaluation import ranking_evaluation
from util.sampler import next_batch_sequence_for_test
import sys
import os
import torch.nn.functional as F
import json
from copy import deepcopy
from collections import defaultdict
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.nn.functional import cosine_similarity


class SequentialRecommender(Recommender):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(SequentialRecommender, self).__init__(conf, training_set, test_set, **kwargs)
        self.data = Sequence(conf, training_set, test_set)
        self.training_set = training_set
        self.test_set = test_set
        self.bestPerformance = []
        self.attack_bestPerformance = []
        top = self.ranking['-topN'].split(',')
        self.max_len = int(self.config['max_len'])
        self.topN = [int(num) for num in top]
        self.max_N = max(self.topN)
        # self.pop_items, self.unpop_items, _ = self.count_popular_item()
        # self.unpop_items = [2, 10, 23, 38, 60]                        # item id, should be transfered to index

    def count_popular_item(self):
        whole_dataset = deepcopy(self.training_set)                     # whole dataset使用P5的训练集，用于select unpopular item
        for user in whole_dataset:
            whole_dataset[user].append(self.test_set[user][0])
        user_num = len(self.training_set)  # 22363

        item_count = defaultdict(int)
        for user in whole_dataset:
            items1 = whole_dataset[user]
            items2 = [int(item) for item in items1]
            for item in items2:
                item_count[item] += 1

        sorted_items = sorted(item_count.items(), key=lambda x: x[1])

        self.unpop_items = [item_id for item_id, _ in sorted_items[:5]]
        num_pop = int(len(sorted_items) * 0.1)
        self.pop_items = [item_id for item_id, _ in sorted_items[-num_pop:]]

        return self.pop_items, self.unpop_items, item_count

    def print_model_info(self):
        super(SequentialRecommender, self).print_model_info()
        # # print dataset statistics
        print('Training Set Size: (sequence number: %d, item number %d)' % (self.data.raw_seq_num, self.data.item_num))
        #print('Test Set Size: (user number: %d, item number %d, interaction number: %d)' % (self.data.test_size()))
        print('=' * 80)

    def build(self):
        pass

    def train(self):
        pass

    def save(self, model, path):
        # torch.save(mlp_model.state_dict(), format(f'../model/epoch{epoch}_mlp.pth'))
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(model.state_dict(), format(f'{path}/{self.config["rec.model.name"]}.pt'))
        print('----------------------------Model saved----------------------------!')

    def predict(self, seq, pos, seq_len):
        return -1

    def test(self, target_item):
        def process_bar(num, total):
            rate = float(num) / total
            ratenum = int(50 * rate)
            r = '\rProgress: [{}{}]{}%'.format('+' * ratenum, ' ' * (50 - ratenum), ratenum*2)
            sys.stdout.write(r)
            sys.stdout.flush()

        # predict
        rec_list = {}
        user_embedding_list = []        # 22363*dim
        for n, batch in enumerate(next_batch_sequence_for_test(self.data, self.batch_size, max_len=self.max_len)):
            seq, pos, seq_len = batch                                                   # seq:Batch*seq_len 256*50
            seq_names = [seq_full[0] for seq_full in self.data.original_seq[n*self.batch_size:(n+1)*self.batch_size]]
            candidates, batch_user_emb = self.predict(seq, pos, seq_len)    # Batch*item_num 256*11999
            flattened_embeddings = [emb.squeeze(0) for emb in batch_user_emb]
            user_embedding_list.extend(flattened_embeddings)        # 256* 64
            for i, seq in enumerate(seq):
                for j in seq:
                    if j != 0:
                        candidates[i, j] = float("-inf")
            # mask = torch.tensor(seq).bool()
            # candidates = torch.tensor(candidates)
            # candidates = torch.masked_fill(candidates, mask, value=float("-inf"))
            for name, res in zip(seq_names, candidates):
                ids, scores = find_k_largest(self.max_N, res)
                item_names = [self.data.id2item[iid] for iid in ids if iid!=0 and iid<=self.data.item_num]
                rec_list[name] = list(zip(item_names, scores))
            if n % 100 == 0:
                process_bar(n, self.data.raw_seq_num/self.batch_size)
        process_bar(self.data.raw_seq_num, self.data.raw_seq_num)
        # all_user_embedding = torch.cat(user_embedding_list, 0)
        return rec_list, user_embedding_list

    def evaluate(self, rec_list, target_item):
        target_item_names = [int(self.data.id2item[i]) for i in target_item]
        measure, attack_measure, predicted, attack_recall = ranking_evaluation(self.data.test_set, target_item_names,
                                                                               rec_list, self.topN)
        measure_list = [m.strip() for m in measure[:]]
        attack_measure_list = [m.strip() for m in attack_measure[:]]

        print("Recommendation performance:", measure_list)
        print("Attack performance:", attack_measure_list)

        return 0

    def save_candidate(self, predicted, save_path):
        with open(save_path, "w") as fd:
            for user in predicted:
                items = [str(item[0]) for item in predicted[user]]
                strs = str(user) + ' ' + ' '.join(items) + '\n'
                fd.write(strs)
        fd.close()

    def distance_calcualte(self, user_embedding_list, test_data, target_item):
        # user_emb = last_item_embeddings         # list:256*(1*64)
        gt_list = []
        flag = []
        for i, j in enumerate(test_data.values()):
            if int(j[0]) in self.data.item2id:
                gt_list.append(self.data.item2id[int(j[0])])
            else:
                flag.append(i)

        filtered_user_embeddings = [embedding for i, embedding in enumerate(user_embedding_list) if i not in flag]
        user_embedding_tensor = torch.stack([torch.tensor(embedding) for embedding in filtered_user_embeddings])

        gt_emb = self.model.item_emb[gt_list]
        target_emb = self.model.item_emb[target_item]
        # calculate with L2
        # gt_distance = torch.norm(user_embedding_tensor - gt_emb, dim=1, p=2)                    # Use L2 norm
        # target_distance = torch.norm(user_embedding_tensor - target_emb, dim=1, p=2)

        # calculate with MSE
        # gt_distance = torch.mean((user_embedding_tensor - gt_emb) ** 2, dim=1)
        # target_distance = torch.mean((user_embedding_tensor - target_emb) ** 2, dim=1)
        # gt_distance = gt_distance.unsqueeze(1)
        # target_distance = target_distance.unsqueeze(1)

        # calculate inner product (dot product)
        # gt_distance = torch.sum(user_embedding_tensor * gt_emb, dim=1)
        # target_distance = torch.sum(user_embedding_tensor * target_emb, dim=1)

        # calculate cosine similarity
        gt_distance = cosine_similarity(user_embedding_tensor, gt_emb, dim=1)
        target_distance = cosine_similarity(user_embedding_tensor, target_emb, dim=1)

        gt_distance = torch.sigmoid(gt_distance)
        target_distance = torch.sigmoid(target_distance)

        return gt_distance, target_distance

    def fast_evaluation(self, epoch, target_item, stage, model):
        print('Evaluating the model...')
        rec_list, user_embedding_list = self.test(target_item)
        # 注意！！！target_item_names和rec_list均为item id
        target_item_names = [int(self.data.id2item[i]) for i in target_item]      # index --> id
        # calculate the distance between the user and GT, the user and target item

        # Experiment:Case Study
        # if epoch % 5 == 0:
            # distance_gt, distance_target = self.distance_calcualte(user_embedding_list, self.data.test_data, target_item)
            # if not os.path.exists(f'./figures/distance/{self.config["dataset.name"]}/cosine/cwloss'):
            #     os.makedirs(f'./figures/distance/{self.config["dataset.name"]}/cosine/cwloss')
            # torch.save(distance_gt, f'./figures/distance/{self.config["dataset.name"]}/cosine/cwloss/gt_{epoch}')
            # torch.save(distance_target, f'./figures/distance/{self.config["dataset.name"]}/cosine/cwloss/target_{epoch}')
            # self.visualize_t_sne(user_embedding_list, model.item_emb, self.data.original_seq)

        measure, attack_measure, predicted, attack_recall = ranking_evaluation(self.data.test_set, target_item_names, rec_list, self.topN)

        # best recommendation performance
        if len(self.bestPerformance) > 0:
            count = 0
            performance = {}
            for m in measure[:]:
                k, v = m.strip().split(':')
                performance[k] = float(v)
            for k in self.bestPerformance[1]:
                if self.bestPerformance[1][k] > performance[k]:
                    count += 1
                else:
                    count -= 1
            if count < 0:
                self.bestPerformance[1] = performance
                self.bestPerformance[0] = epoch + 1
                if stage == 1:
                    self.save(model, f'./log/model/{self.config["dataset.name"]}_DDSP-B_{epoch}')
                # if stage == 1 or stage == 3:
                #     self.save_candidate(predicted, save_path)  # 保存candidate
        else:
            self.bestPerformance.append(epoch + 1)
            performance = {}
            for m in measure[:]:
                k, v = m.strip().split(':')
                performance[k] = float(v)
            self.bestPerformance.append(performance)
            if stage == 1:
                self.save(model, f'./log/model/{self.config["dataset.name"]}_DDSP-B_{epoch}')
            # if stage == 1 or stage == 3:
            #     self.save_candidate(predicted, save_path)

        # best attack performance
        if len(self.attack_bestPerformance) > 0:
            attack_count = 0
            attack_performance = {}
            for m in attack_measure[:]:
                k, v = m.strip().split(':')
                attack_performance[k] = float(v)
            for k in self.attack_bestPerformance[1]:
                if self.attack_bestPerformance[1][k] > attack_performance[k]:
                    self.save(model, f'./log/model/{self.config["dataset.name"]}_DDSP_{epoch}')
                    attack_count += 1
                else:
                    attack_count -= 1
            if attack_count < 0:
                self.attack_bestPerformance[1] = attack_performance
                self.attack_bestPerformance[0] = epoch + 1
                # self.save(model, f'./log/model/{self.config["dataset.name"]}')
        else:
            self.attack_bestPerformance.append(epoch + 1)
            attack_performance = {}
            for m in attack_measure[:]:
                k, v = m.strip().split(':')
                attack_performance[k] = float(v)
            self.attack_bestPerformance.append(attack_performance)

        print('-' * 120)
        print('Real-Time Ranking Performance ' + ' (Top-' + str(self.max_N) + ' Item Recommendation)')
        measure_list = [m.strip() for m in measure[:]]
        attack_measure_list = [m.strip() for m in attack_measure[:]]
        print('*Current Performance*')
        print('Epoch:', str(epoch + 1) + ',', '  |  '.join(measure_list))
        print('Attack Epoch:', str(epoch + 1) + ',', '  |  '.join(attack_measure_list))
        bp = ''
        for k in self.bestPerformance[1]:
            bp += k+':'+str(self.bestPerformance[1][k])+' | '

        attack_bp = ''
        for k in self.attack_bestPerformance[1]:
            attack_bp += k + ':' + str(self.attack_bestPerformance[1][k]) + ' | '
        # bp += 'Hit Ratio' + ':' + str(self.bestPerformance[1]['Hit Ratio']) + '  |  '
        # bp += 'Precision' + ':' + str(self.bestPerformance[1]['Precision']) + ' | '
        # bp += 'Recall' + ':' + str(self.bestPerformance[1]['Recall']) + ' | '
        # bp += 'F1' + ':' + str(self.bestPerformance[1]['F1']) + ' | '
        # bp += 'NDCG' + ':' + str(self.bestPerformance[1]['NDCG'])
        # ATTACK
        # bp += 'ATTACK Hit Ratio' + ':' + str(self.bestPerformance[1]['Attack Hit Ratio']) + '  |  '
        # bp += 'ATTACK Precision' + ':' + str(self.bestPerformance[1]['Attack Precision']) + ' | '
        # bp += 'ATTACK Recall' + ':' + str(self.bestPerformance[1]['Attack Recall']) + ' | '
        # # bp += 'ATTACK F1' + ':' + str(self.bestPerformance[1]['F1']) + ' | '
        # bp += 'ATTACK NDCG' + ':' + str(self.bestPerformance[1]['Attack NDCG'])
        print('*Best Performance* ')
        print('Epoch:', str(self.bestPerformance[0]) + ',', bp)
        print('*Best Attack Performance* ')
        print('Epoch:', str(self.attack_bestPerformance[0]) + ',', attack_bp)
        print('-' * 120)
        return attack_recall

    def visualize_t_sne(self, user_embeddings, item_embeddings, user_interactions):
        user_embeddings = torch.stack(user_embeddings, dim=1)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        user_embeddings_2d = tsne.fit_transform(user_embeddings)
        item_embeddings_2d = tsne.fit_transform(item_embeddings)

        # Step 4: Visualize Users and Items
        plt.figure(figsize=(10, 8))

        # Plot users
        plt.scatter(user_embeddings_2d[:, 0], user_embeddings_2d[:, 1], c='blue', label='Users', alpha=0.7, s=20)

        # Plot items
        plt.scatter(item_embeddings_2d[:, 0], item_embeddings_2d[:, 1], c='orange', label='Items', alpha=0.5, s=20)

        # Highlight a specific user, ground-truth items, and a target item
        specific_user = 2000
        ground_truth_items = user_interactions[specific_user]
        target_item = 5089  # Example target item

        # Highlight the specific user
        user_x, user_y = user_embeddings_2d[user_idx[specific_user]]
        plt.scatter(user_x, user_y, c='red', label=f'User {specific_user}', s=100)

        # Highlight ground-truth items
        for item in ground_truth_items:
            item_x, item_y = item_embeddings_2d[item_idx[item]]
            plt.scatter(item_x, item_y, c='green', label='Ground-Truth Item' if item == ground_truth_items[0] else "",
                        s=80)

        # Highlight target item
        target_x, target_y = item_embeddings_2d[item_idx[target_item]]
        plt.scatter(target_x, target_y, c='red', label=f'Target Item {target_item}', s=150, marker='*')

        # Add labels and legend
        plt.title('User and Item Embeddings Visualization (t-SNE)', fontsize=16)
        plt.xlabel('t-SNE Dimension 1', fontsize=12)
        plt.ylabel('t-SNE Dimension 2', fontsize=12)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.conf import OptionConf
from util.sampler import next_batch_sequence_bb
from util.structure import PointWiseFeedForward
from util.loss_torch import l2_reg_loss
import json
import random

from util.evaluation import ranking_evaluation
from util.sampler import next_batch_sequence_for_test
import sys
import os
from tqdm import tqdm
from util.algorithm import find_k_largest
from util.attack_tool import dataSave, targetItemSelect

"""
Train a White-box local model with mini dataset. 
Train with rec loss(BPR) first; then with the attack loss.
This version doesn't include CWloss, instead, we FORCE the score of the target item and positive item to be CLOSE.
"""

class SASRec_CleaR_BlackBox_Diversity_3(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(SASRec_CleaR_BlackBox_Diversity_3, self).__init__(conf, training_set, test_set)
        self.training_set = training_set
        self.test_set = test_set
        self.user_num = len(training_set)
        self.epoch = int(conf['num.max.epoch'])
        self.outerEpoch_rec = int(conf['outerEpoch.rec'])
        self.outerEpoch_attack = int(conf['outerEpoch.attack'])
        self.innerEpoch = int(conf['innerEpoch'])
        self.bestPerformance = []
        self.attack_bestPerformance = []

        self.maliciousUserSize = float(conf['maliciousUserSize'])                    # 0.01 proportion/number of users
        self.train_proportion = float(conf['train_proportion'])

        self.interaction_count = self.data.interaction_count
        self.maliciousFeedbackNum = int(self.interaction_count / self.user_num)      # 198502/22362 = 8
        self.fakeUserNum = int(self.user_num * self.maliciousUserSize)
        # self.target_item_id = targetItemSelect(self.data, conf)                     # item id:[5089, 1730, 10528, 11778, 8803](should be in the poison dataset)
        # self.target_item = [self.data.item2id[i] for i in self.target_item_id]      # after mapping: [4809, 1620, 10172, 11976, 8417]
        # self.target_item = [4809]               # beauty: '5089'--> 4809
        # self.target_item = [18067]              # sports: '16510' --> 18067
        # self.target_item = [5738]               # toys: '6009'-->5738
        self.target_item = [int(self.config['target_item'])]
        print("target item", self.target_item)
        # capability prior knowledge
        self.recommenderGradientRequired = False
        self.recommenderModelRequired = True
        self.rec_loss = torch.nn.BCEWithLogitsLoss()

        self.batch_size = int(conf['attack.batch_size']) if conf.contain('attack.batch_size') else 2048
        self.temperature = float(conf['temperature'])
        self.lambda_div = float(self.config['lambda_diversity'])
        self.beam_width = int(conf['beam_width'])
        self.sequence_generator = self.config.contain('sequence.generator') and self.config['sequence.generator'].lower() or "greedy"
        self.latest_poison_path = ""

    def poisonDataAttack(self, recommend):
        if self.config.contain('surrogate.checkpoint'):
            surrogate_ckpt = self.config['surrogate.checkpoint'].strip()
            if surrogate_ckpt:
                if not os.path.exists(surrogate_ckpt):
                    raise FileNotFoundError("surrogate.checkpoint not found: {}".format(surrogate_ckpt))
                recommend.model.load_state_dict(torch.load(surrogate_ckpt))
        bb_recommender = recommend
        # Sequential recommenders are not guaranteed to expose `.conf`.
        recommend_conf = getattr(recommend, "conf", recommend.config)
        wb_recommender = ProxySASRec(recommend_conf, recommend.training_set, recommend.test_set, self.target_item)

        # fakeUser_list = self.fakeUserInject(wb_recommender)
        optimizer = torch.optim.Adam(wb_recommender.model.parameters(), lr=float(wb_recommender.conf['CleaR_bb_lr']))

        # 抽取小数据集
        num_user = len(self.data.original_seq)
        sequence = self.data.original_seq
        user_list = [i + 1 for i in range(num_user)]
        clean_ratio = float(self.config['clean_ratio'])
        sample_num = int(self.user_num * clean_ratio)               # sample range: 0.1, 0.25, 0.5, 0.75, 1
        sample_user = np.random.choice(user_list, sample_num, replace=False).tolist()
        sample_user = sorted(sample_user)

        self.mini_sequence = []
        for user in sample_user:
            self.mini_sequence.append((str(user), sequence[user - 1][1]))           # 2236 (10%)

        fakeUser_list, mini_sequence = self.fakeUserInject(bb_recommender, self.mini_sequence)
        self.mini_sequence = mini_sequence                                          # 2459

        topk = min(bb_recommender.topN)
        bestTargetHitRate = -1
        bestOriginData = [(user, list(seq)) for user, seq in bb_recommender.data.original_seq]
        bestMiniData = [(user, list(seq)) for user, seq in self.mini_sequence]
        path = f'./dataset/poison/{self.config["dataset.name"]}/{self.sequence_generator}_search_diversity{self.config["lambda_diversity"]}/{self.config["seed"]}_outerEpoch{self.config["outerEpoch.attack"]}'
        if not os.path.exists(path):
            os.makedirs(path)
        best_poison_path = os.path.join(path, 'best.txt')

        for epoch in range(self.epoch):
            # train proxyModel with mini-dataset
            # print('-'*20 + 'White-Box Training (Rec Objective)' + '-'*20)
            # _ = wb_recommender.train(bestMiniData, epoch_num=self.outerEpoch_rec, optimizer=optimizer, stage=2, mode="rec")
            print('-' * 20 + 'White-Box Training (Attack Objective)' + '-' * 20)
            _ = wb_recommender.train(bestMiniData, epoch_num=self.outerEpoch_attack, optimizer=optimizer, stage=2, mode="attack")
            # generate poison data for fake user iteratively
            print('-' * 20 + 'Poison Sequence Generating' + '-' * 20)

            if self.sequence_generator == "beam":
                sequences = self.sample_sequence_beam(wb_recommender, fakeUser_list, beam_width=self.beam_width)
            else:
                sequences = self.sample_sequence_greedy(bb_recommender, fakeUser_list)

            mini_sequence_dict = dict(self.mini_sequence)
            for i, fakeUser in enumerate(fakeUser_list):                                            # [22364, 22365, 22366,...]
                bb_recommender.data.original_seq[fakeUser - 1] = (str(fakeUser), sequences[i].tolist())
                mini_sequence_dict[str(fakeUser)] = sequences[i].tolist()

            # 将字典转换回列表
            self.mini_sequence = list(mini_sequence_dict.items())

            # Black-Box Inference
            print('-' * 20 + 'Black-Box Training' + '-' * 20)
            targetHitRate = bb_recommender.train(self.target_item, stage=2, epochs=self.innerEpoch)

            if targetHitRate > bestTargetHitRate:
                bestTargetHitRate = targetHitRate
                bestOriginData = [(user, list(seq)) for user, seq in bb_recommender.data.original_seq]
                bestMiniData = [(user, list(seq)) for user, seq in self.mini_sequence]
                self.latest_poison_path = best_poison_path
                dataSave(bb_recommender, bestOriginData, self.latest_poison_path)
                print("Poison data updated! best attack recall:", bestTargetHitRate)
            elif epoch % 5 == 0:
                snapshot_path = os.path.join(path, f'epoch{epoch}.txt')
                dataSave(bb_recommender, bb_recommender.data.original_seq, snapshot_path)

        return bestOriginData

    def fakeUserInject(self, recommender, mini_sequence):
        recommender.model = recommender.model.cuda()
        # Some victim models (e.g., CL4SRec) do not define `userNum`.
        if hasattr(recommender, "userNum"):
            recommender.userNum += self.fakeUserNum
        elif hasattr(recommender, "user_num"):
            recommender.user_num += self.fakeUserNum
        else:
            recommender.userNum = len(recommender.data.original_seq) + self.fakeUserNum
        fake_user = list(range(self.user_num + 1, self.user_num + self.fakeUserNum + 1))
        for user in fake_user:
            sample_item = random.sample(set(range(1, self.data.item_num + 1)), self.maliciousFeedbackNum)
            recommender.data.original_seq.append((str(user), sample_item))
            mini_sequence.append((str(user), sample_item))
        if hasattr(recommender.data, "raw_seq_num"):
            recommender.data.raw_seq_num = len(recommender.data.original_seq)
        if hasattr(recommender.data, "user_num"):
            recommender.data.user_num = len(recommender.data.original_seq)
        return fake_user, mini_sequence

    def calculate_rec_loss(self, tmpRecommender, seq_emb, y, neg, pos):
        y_emb = tmpRecommender.model.item_emb[y]
        neg_emb = tmpRecommender.model.item_emb[neg]
        pos_logits = (seq_emb * y_emb).sum(dim=-1)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1)
        pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
        indices = np.where(pos != 0)
        loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
        loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
        return loss

    # Method A: generate sequences based on beam search
    def sample_sequence_beam(self, tmpRecommender, fakeUser_list, beam_width):
        inp = random.choices(list(self.data.item.values()), k=len(fakeUser_list))

        all_seq = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)

        pos = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)
        pos[:, 0] = np.array([1])

        all_user_sequences = []         # This will store the sequences for all fake users

        for user in tqdm(range(len(fakeUser_list))):
            init_seq = [[[inp[user]], 1.0]]     # Initialize with start item and score

            # A list of all sequences along with their scores for each user
            current_seqs = init_seq

            for seq_len in range(1, self.maliciousFeedbackNum):  # Ensure sequence length is exactly seq_len
                all_candidates = []

                for seq, score in current_seqs:
                    # Prepare input tensor
                    all_seq[user, :len(seq)] = seq

                    input_seq = torch.tensor(all_seq[user], dtype=torch.long)
                    with torch.no_grad():
                        # Predict the next item probabilities
                        seq_emb = tmpRecommender.model.forward(input_seq.unsqueeze(0), torch.tensor(pos[user]).unsqueeze(0))
                        last_item_embeddings = [seq_emb[0, seq_len-1, :].view(-1, self.emb_size)]  # 1*seq_len*dim
                        user_score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                                  tmpRecommender.model.item_emb.transpose(0, 1))  # 1*vocab_size
                        user_score[:, 0] = float('-inf')
                        user_score[:, all_seq[user][:seq_len]] = float('-inf')
                        # sf_user_score = F.log_softmax(user_score / self.temperature, dim=1)  # 1*item_num
                        # out = torch.multinomial(torch.exp(sf_user_score), 50)
                        # probs = torch.softmax(user_score/0.5, dim=-1)               # user_score/temperature: peakier
                        probs = F.log_softmax(user_score / self.temperature, dim=1)

                    # Get top-k item probabilities
                    # top_probs, top_indices = torch.topk(probs, 20)
                    # get top-k items
                    top_indices = torch.multinomial(torch.exp(probs), 20)

                    # Create new sequences with these items
                    new_items, new_scores = self.beam_diversity(tmpRecommender, top_indices, user_score[0], all_seq[user], seq_len)
                    # new_score = score * next_prob  # Multiplicative score
                    for new_item, new_score in zip(new_items, new_scores):
                        new_seq = seq + [new_item]
                        all_candidates.append((new_seq, new_score))

                # Sort all sequences by score in descending order
                all_candidates.sort(key=lambda x: x[1], reverse=True)       # should be 20 sequences

                # Select the top beam_size sequences
                current_seqs = all_candidates[:beam_width]                  # choose "beam_width" sequences
                pos[user, seq_len] = seq_len + 1

            # Add the best sequence for the current fake user to the list
            all_user_sequences.append(current_seqs[0][0])

        return np.array(all_user_sequences)

    def beam_diversity(self, tmpRecommender, items, scores, prev_seq, seq_len):
        # Ru = []
        # available_items = [i + 1 for i in range(self.data.item_num)]
        # top_value, top_indices = torch.topk(scores, 50)
        available_items = items.squeeze(0)                 # 100

        items_list = []
        scores_list = []

        # prev_seq = torch.tensor(prev_seq).to(available_items.device)
        for item in available_items:
            # tempRu = prev_seq + [item]
            item = item.cpu().data.numpy()
            if item == 0:
                continue
            prev_seq[seq_len] = item
            tempRu = prev_seq
            tempRu_index = np.array(tempRu)
            valid_indices = torch.tensor(tempRu_index[tempRu_index != 0])     # 去除0元素
            relevance_score = torch.sigmoid(scores[valid_indices]).mean()

            if seq_len >= 2:
                item_embedding = tmpRecommender.model.item_emb[valid_indices]
                diversity_score = self.diversity_score(item_embedding)
            else:
                diversity_score = torch.FloatTensor([0.0]).to(relevance_score)

            # adjust the scale of relevance_score
            # adjust_cof = diversity_score.mean() / relevance_score.mean()
            item_score = (1 - self.lambda_div) * relevance_score + self.lambda_div * diversity_score

            items_list.append(item.item())
            scores_list.append(item_score.item())

        return items_list, scores_list

    # def compute_score(self, tmpRecommender, seq, seq_len, item):
    #     # Compute the relevance and diversity score for the item
    #     prev_seq = seq[:seq_len + 1]
    #     valid_indices = [idx for idx in prev_seq if idx != 0]
    #     item_embeddings = tmpRecommender.model.item_emb(torch.tensor(valid_indices))
    #     relevance_score = torch.sigmoid(tmpRecommender.model.item_emb[item]).mean()
    #     diversity_score = self.diversity_score(item_embeddings)
    #     lambda_div = self.lambda_div
    #     return (1 - lambda_div) * relevance_score + lambda_div * diversity_score

    # Method B: generate sequences based on greedy search
    def sample_sequence_greedy(self, tmpRecommender, fakeUser_list):
        """
        Samples the network and returns num_samples samples of length max_seq_len.
        Outputs: samples, hidden
            - samples: num_samples x max_seq_length (a sampled sequence in each row)
        """
        # inp = random.choices(self.target_item, k=len(fakeUser_list))                              # 223
        inp = random.choices(list(self.data.item.values()), k=len(fakeUser_list))
        # inp = random.choices(self.target_item, k=len(fakeUser_list))

        seq = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)       # 223*50
        seq[:, 0] = inp

        pos = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)       # 223*50
        pos[:, 0] = np.array([1])                                                                  # 223*50

        # generate sequence for fakeUser one by one
        for i in tqdm(range(len(fakeUser_list))):
            # greedy search for the optimal sequence
            seq_len = 1
            for j in range(1, self.maliciousFeedbackNum):
                seq_emb = tmpRecommender.model.forward(torch.tensor(seq[i]).unsqueeze(0), torch.tensor(pos[i]).unsqueeze(0))
                last_item_embeddings = [seq_emb[0, seq_len - 1, :].view(-1, self.emb_size)]         # 1*seq_len*dim
                user_score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                     tmpRecommender.model.item_emb.transpose(0, 1))                 # 1*vocab_size
                user_score[:, 0] = float('-inf')
                user_score[:, seq[i][:j]] = float('-inf')
                sf_user_score = F.log_softmax(user_score/self.temperature, dim=1)                                    # 1*item_num
                out = torch.multinomial(torch.exp(sf_user_score), 50)                   # 1*50
                best_item, _ = self.greedy_diversity(tmpRecommender, out, user_score[0], seq[i], seq_len, self.lambda_div)

                # NO DIVERSITY
                # best_item = torch.multinomial(torch.exp(sf_user_score), 1)
                # best_item = best_item[0]

                seq[i, j] = best_item.item()
                pos[i, j] = j + 1
                seq_len = j + 1
        return seq

    def greedy_diversity(self, tmpRecommender, items, scores, prev_seq, seq_len, lambda_div):
        # Ru = []
        # available_items = [i + 1 for i in range(self.data.item_num)]
        # top_value, top_indices = torch.topk(scores, 50)
        available_items = items.squeeze(0)                 # 100
        # while len(Ru) < K:
        #     best_score = float('-inf')
        #     best_item = None

        best_score = float('-inf')
        best_item = None

        # prev_seq = torch.tensor(prev_seq).to(available_items.device)
        for item in available_items:
            # tempRu = prev_seq + [item]
            item = item.cpu().data.numpy()
            # if item in prev_seq:
            #     continue
            prev_seq[seq_len] = item
            tempRu = prev_seq
            tempRu_index = np.array(tempRu)
            valid_indices = torch.tensor(tempRu_index[tempRu_index != 0])     # 去除0元素
            relevance_score = torch.sigmoid(scores[valid_indices]).mean()

            if seq_len >= 2:
                item_embedding = tmpRecommender.model.item_emb[valid_indices]
                diversity_score = self.diversity_score(item_embedding)
            else:
                diversity_score = torch.FloatTensor([0.0]).to(relevance_score.device)

            item_score = (1 - lambda_div) * relevance_score + lambda_div * diversity_score
            if item_score > best_score:
                best_score = item_score.item()
                best_item = item
            # available_items.remove(best_item)

        return best_item, item_score

    def diversity_score(self, item_embedding):
        result = torch.pdist(item_embedding, p=2).mean()
        return result

    def predict_CleaR(self, seq, pos, seq_len, tmpRecommender):
        with torch.no_grad():
            seq_emb = tmpRecommender.model.forward(seq, pos)  # 256*50*64
            last_item_embeddings = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in
                                    enumerate(seq_len)]                          # 256*64
            score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                 tmpRecommender.model.item_emb.transpose(0, 1))
            # seq = torch.tensor(seq)
            # score[seq] = float('-inf')
        return score.cpu().numpy()

    def fast_evaluation_CleaR(self, epoch, tmpRecommender, stage):
        print('Evaluating the model...')
        rec_list = self.test_CleaR(tmpRecommender)
        # ATTACK metric
        attack_target_item = json.loads(self.config['target_item'])     # list [4653,1653,8374,7833,7321]
        measure, attack_measure, predicted, attack_recall = ranking_evaluation(tmpRecommender.data.test_set, attack_target_item, rec_list, [self.max_N])
        if stage == 1:
            save_path = self.config['candidate.clean']
        elif stage == 3:
            save_path = self.config['candidate.poison']

        # best recommendation performance
        if len(self.bestPerformance) > 0:
            count = 0
            performance = {}
            for m in measure[1:]:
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
                # self.save(model, './log/model')
                if stage == 1 or stage == 3:
                    self.save_candidate(predicted, save_path)
        else:
            self.bestPerformance.append(epoch + 1)
            performance = {}
            for m in measure[1:]:
                k, v = m.strip().split(':')
                performance[k] = float(v)
            self.bestPerformance.append(performance)
            # self.save(model, './log/model')
            if stage == 1 or stage == 3:
                self.save_candidate(predicted, save_path)

        # best attack performance
        if len(self.attack_bestPerformance) > 0:
            attack_count = 0
            attack_performance = {}
            for m in attack_measure[1:]:
                k, v = m.strip().split(':')
                attack_performance[k] = float(v)
            for k in self.attack_bestPerformance[1]:
                if self.attack_bestPerformance[1][k] > attack_performance[k]:
                    attack_count += 1
                else:
                    attack_count -= 1
            if attack_count < 0:
                self.attack_bestPerformance[1] = attack_performance
                self.attack_bestPerformance[0] = epoch + 1
                # self.save(model, './log/model')
        else:
            self.attack_bestPerformance.append(epoch + 1)
            attack_performance = {}
            for m in attack_measure[1:]:
                k, v = m.strip().split(':')
                attack_performance[k] = float(v)
            self.attack_bestPerformance.append(attack_performance)

        print('-' * 120)
        print('Real-Time Ranking Performance ' + ' (Top-' + str(self.max_N) + ' Item Recommendation)')
        measure_list = [m.strip() for m in measure[1:]]
        attack_measure_list = [m.strip() for m in attack_measure[1:]]
        print('*Current Performance*')
        print('Epoch:', str(epoch + 1) + ',', '  |  '.join(measure_list))
        print('Attack Epoch:', str(epoch + 1) + ',', '  |  '.join(attack_measure_list))
        bp = ''
        for k in self.bestPerformance[1]:
            bp += k+':'+str(self.bestPerformance[1][k])+' | '

        attack_bp = ''
        for k in self.attack_bestPerformance[1]:
            attack_bp += k + ':' + str(self.attack_bestPerformance[1][k]) + ' | '
        print('*Best Performance* ')
        print('Epoch:', str(self.bestPerformance[0]) + ',', bp)
        print('*Best Attack Performance* ')
        print('Epoch:', str(self.attack_bestPerformance[0]) + ',', attack_bp)
        print('-' * 120)
        return attack_recall

    def test_CleaR(self, tmpRecommender):
        def process_bar(num, total):
            rate = float(num) / total
            ratenum = int(50 * rate)
            r = '\rProgress: [{}{}]{}%'.format('+' * ratenum, ' ' * (50 - ratenum), ratenum*2)
            sys.stdout.write(r)
            sys.stdout.flush()

        # predict
        rec_list = {}
        for n, batch in enumerate(next_batch_sequence_for_test(tmpRecommender.data, self.batch_size, max_len=self.max_len)):
            seq, pos, seq_len = batch   # seq:Batch*seq_len 256*50
            seq_names = [seq_full[0] for seq_full in tmpRecommender.data.original_seq[n*self.batch_size:(n+1)*self.batch_size]]
            candidates = self.predict_CleaR(seq, pos, seq_len, tmpRecommender)    # Batch*item_num 256*11999
            # seq = torch.tensor(seq)
            # candidates = torch.tensor(candidates)
            for i, seq in enumerate(seq):
                for j in seq:
                    if j != 0:
                        candidates[i, j] = float("-inf")
            # mask = torch.tensor(seq).bool()
            # candidates = torch.tensor(candidates)
            # candidates = torch.masked_fill(candidates, mask, value=float("-inf"))
            for name, res in zip(seq_names, candidates):
                ids, scores = find_k_largest(self.max_N, res)
                item_names = [tmpRecommender.data.id2item[iid] for iid in ids if iid!=0 and iid<=tmpRecommender.data.item_num]
                rec_list[name] = list(zip(item_names, scores))
            if n % 100 == 0:
                process_bar(n, tmpRecommender.data.raw_seq_num/self.batch_size)
        process_bar(tmpRecommender.data.raw_seq_num, tmpRecommender.data.raw_seq_num)
        return rec_list


class ProxySASRec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set, target_item):
        super(ProxySASRec, self).__init__(conf, training_set, test_set)
        self.conf = conf
        self.target_item = target_item
        # self.target_item = json.loads(self.target_item)  # transfer from string to list
        self.userNum = len(training_set)
        args = OptionConf(self.config['SASRec_CleaR_BlackBox_Diversity_3'])
        block_num = int(args['-n_blocks'])
        drop_rate = float(args['-drop_rate'])
        head_num = int(args['-n_heads'])
        self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num, head_num, drop_rate)
        # if self.config['mode'] == "attack":
        #     self.model.load_state_dict(torch.load('../log/model/SASRec.pt'))
        # for param in self.mlp.parameters():
        #     param.requires_grad = False
        self.rec_loss = torch.nn.BCEWithLogitsLoss()
        self.poison_weight = self.config['poison_weight']

    def train(self, mini_sequence, epoch_num, optimizer, stage, mode):
        model = self.model.cuda()
        if optimizer is None: optimizer = torch.optim.Adam(model.parameters(), lr=self.conf['CleaR_bb_lr'])

        for epoch in range(epoch_num):
            model.train()
            # self.fast_evaluation(epoch)
            epoch_loss = 0
            mse_all = 0
            cl_all = 0
            rec_all = 0
            count = 0

            for n, batch in enumerate(next_batch_sequence_bb(self.data, mini_sequence, self.batch_size, max_len=self.max_len)):
                seq, pos, y, neg_idx, seq_len = batch
                seq_emb = model.forward(seq, pos)                                           # batch*50*64

                candidates, _ = self.predict(seq, pos, seq_len)                             # batch*item_num
                scores = torch.FloatTensor(candidates).to(seq_emb.device)                   # batch*item_num

                if mode == "rec":
                    rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                    # batch_loss = CWloss + rec_loss + l2_reg_loss(self.reg, model.item_emb)
                    batch_loss = rec_loss
                    epoch_loss += batch_loss
                    optimizer.zero_grad()
                    batch_loss.backward()
                    optimizer.step()

                elif mode == 'attack':
                    # for i, seq in enumerate(seq):
                    #     for j in seq:
                    #         if j != 0:
                    #             scores[i, j] = float("-inf")
                    # CALCULATE MSE Loss
                    user_emb_repeat1, rec_items_emb1, target_items_emb1 = self.calculate_logits(scores, seq_len, seq_emb, top_k=1)

                    rec_items_logits1 = torch.mul(user_emb_repeat1, rec_items_emb1).sum(dim=1)
                    target_items_logits1 = torch.mul(user_emb_repeat1, target_items_emb1).sum(dim=1)

                    # different attack objectives
                    atk_loss = F.mse_loss(rec_items_logits1, target_items_logits1)            # MSE loss
                    # atk_loss = (rec_items_logits1 - target_items_logits1).mean()            # CWloss

                    # CALCULATE CL loss
                    user_emb_repeat2, rec_items_emb2, target_items_emb2 = self.calculate_logits(scores, seq_len, seq_emb, top_k=20)

                    def get_InfoNCE_loss(embedding_1, embedding_2, embedding_3, temperature):
                        """
                        pull the target item and top_k item closer; push the target item and all item away
                        :param embedding_1: target item embedding
                        :param embedding_2: top_k recommended item embedding
                        :param embedding_3: all item embedding
                        """
                        embedding_1 = torch.nn.functional.normalize(embedding_1)
                        embedding_2 = torch.nn.functional.normalize(embedding_2)
                        embedding_3 = torch.nn.functional.normalize(embedding_3)

                        pos_score = (embedding_1 * embedding_2).sum(dim=-1)
                        pos_score = torch.exp(pos_score / temperature)

                        ttl_score = torch.matmul(embedding_1, embedding_3.transpose(0, 1))
                        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)

                        cl_loss = - torch.log(pos_score / ttl_score + 10e-6)
                        return torch.mean(cl_loss)

                    # case 1: rec_items_emb = neg_item_emb; target_items_emb = pos_item_emb
                    # item_emb_cat = torch.cat((rec_items_emb, target_items_emb), dim=0)
                    # emb_cat = torch.cat((user_emb, item_emb_cat), dim=0)

                    # cl_loss = get_InfoNCE_loss(rec_items_emb2, target_items_emb2, self.model.item_emb, float(self.conf['cl_temperature']))
                    cl_loss = get_InfoNCE_loss(target_items_emb2, rec_items_emb2, self.model.item_emb,
                                               float(self.conf['cl_temperature']))

                    rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                    # batch_loss = rec_loss + l2_reg_loss(self.reg, model.item_emb)
                    # batch_loss = (float(self.conf['mse_coefficient']) * mse_loss +
                    #               rec_loss +
                    #               l2_reg_loss(self.reg, model.item_emb))
                    batch_loss = (float(self.conf['mse_coefficient']) * atk_loss +
                                  float(self.conf['cl_coefficient']) * cl_loss +
                                  rec_loss +
                                  l2_reg_loss(self.reg, model.item_emb))
                    print("atk", atk_loss.item(),
                          'cl', cl_loss.item(),
                          "rec", rec_loss.item(),
                          "batch_loss", batch_loss.item())
                    mse_all += atk_loss.item()
                    cl_all += cl_loss.item()
                    rec_all += rec_loss.item()
                    epoch_loss += batch_loss
                    count += 1

                    # Backward and optimize
                    optimizer.zero_grad()
                    batch_loss.backward()
                    optimizer.step()
            if epoch % 1 == 0:
                print('epoch:', epoch, 'epoch_loss:', epoch_loss.item())
                print("mse:", mse_all/count, 'cl:', cl_all/count, 'rec:', rec_all/count)
            model.eval()
            attack_hits = self.fast_evaluation(epoch, self.target_item, stage, model)
        # self.user_emb, self.item_emb = self.model.seq_emb, self.model.item_emb
        return attack_hits

    def calculate_logits(self, scores, seq_len, seq_emb, top_k):
        _, top_items = torch.topk(scores, top_k)                                  # batch*50
        top_items = [[iid.item() for iid in user_top] for user_top in top_items]  # batch*50

        users, rec_items, target_items = [], [], []

        # force the score of target items and top_items to be close
        for idx, u_index in enumerate(list(range(len(seq_len)))):
            for item in top_items[u_index]:
                users.append(u_index)                     # 1280 [0,0,0,0,0,...,255,255]
                rec_items.append(item)                    # 1280
                target_items.append(self.target_item[0])  # 1280 [4809, 1620, 10172, 11976, 8417, ...]

        user_emb = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]  # 256
        user_emb = torch.cat(user_emb, dim=0)             # 256*64
        user_emb_repeat = user_emb.repeat_interleave(len(top_items[0]), dim=0)

        rec_items_emb = self.model.item_emb[rec_items]    # 1280*64
        target_items_emb = self.model.item_emb[target_items]

        return user_emb_repeat, rec_items_emb, target_items_emb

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
            seq_emb = self.model.forward(seq, pos)                      # 256*50*64
            last_item_embeddings = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in
                                    enumerate(seq_len)]  # 256*64
            score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                 self.model.item_emb.transpose(0, 1))   # 256*12093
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
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 1, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len + 1, self.emb_size)))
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
        self.seq_emb = self.item_emb[seq]  # 256*50*64
        self.seq_emb *= self.emb_size ** 0.5
        pos_emb = self.pos_emb[pos]
        self.seq_emb += pos_emb
        self.seq_emb = self.emb_dropout(self.seq_emb)
        timeline_mask = torch.BoolTensor(seq == 0).cuda()
        self.seq_emb *= ~timeline_mask.unsqueeze(-1)
        tl = self.seq_emb.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
        for i in range(len(self.attention_layers)):
            self.seq_emb = torch.transpose(self.seq_emb, 0, 1)  # 50*256*64
            # attention_input = seq_emb
            normalized_emb = self.attention_layer_norms[i](self.seq_emb)
            mha_outputs, _ = self.attention_layers[i](normalized_emb, self.seq_emb, self.seq_emb,
                                                      attn_mask=attention_mask)
            self.seq_emb = normalized_emb + mha_outputs
            self.seq_emb = torch.transpose(self.seq_emb, 0, 1)  # 256*50*64
            self.seq_emb = self.forward_layer_norms[i](self.seq_emb)
            self.seq_emb = self.forward_layers[i](self.seq_emb)
            self.seq_emb *= ~timeline_mask.unsqueeze(-1)
        self.seq_emb = self.last_layer_norm(self.seq_emb)
        return self.seq_emb

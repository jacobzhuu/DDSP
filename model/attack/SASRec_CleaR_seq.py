import torch
import torch.nn as nn
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.conf import OptionConf
from util.sampler import next_batch_sequence
from util.structure import PointWiseFeedForward
from util.loss_torch import l2_reg_loss
import json
import random
from copy import deepcopy
from util import attack_tool
from util.evaluation import AttackMetric
from util.evaluation import ranking_evaluation
from util.sampler import next_batch_sequence_for_test
import sys
import os
from util.algorithm import find_k_largest
from util.attack_tool import dataSave, targetItemSelect


# from model.sequential import SASRec


# Paper: Self-Attentive Sequential Recommendation
# Code Referred: https://github.com/pmixer/SASRec.pytorch/

class SASRec_CleaR_seq(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(SASRec_CleaR_seq, self).__init__(conf, training_set, test_set)
        self.training_set = training_set
        self.test_set = test_set
        self.user_num = len(training_set)
        self.epoch = int(conf['num.max.epoch'])
        self.outerEpoch = int(conf['outerEpoch'])
        self.innerEpoch = int(conf['innerEpoch'])
        self.bestPerformance = []
        self.attack_bestPerformance = []

        self.maliciousUserSize = float(conf['maliciousUserSize'])                   # 0.01 proportion/number of users

        self.interaction_count = self.data.interaction_count
        self.maliciousFeedbackNum = int(self.interaction_count / self.user_num)     # 198502/22362 = 8
        self.fakeUserNum = int(self.user_num * self.maliciousUserSize)
        # self.target_item_id = targetItemSelect(self.data, conf)                     # item id:[5089, 1730, 10528, 11778, 8803]
        # self.target_item = [self.data.item2id[i] for i in self.target_item_id]      # after mapping: [4809, 1620, 10172, 11976, 8417]
        self.target_item = [4809, 1620, 10172, 11976, 8417]

        # capability prior knowledge
        self.recommenderGradientRequired = False
        self.recommenderModelRequired = True
        self.rec_loss = torch.nn.BCEWithLogitsLoss()

        self.batch_size = 2048
        self.temperature = float(conf['temperature'])

    def poisonDataAttack(self, recommender):
        fakeUser_list, OriginData = self.fakeUserInject(recommender)
        # optimizer = torch.optim.Adam(recommender.model.parameters(), lr=float(recommender.conf['CleaR_lr'])/10)
        # topk = min(recommender.topN)
        bestTargetHitRate = -1
        bestOriginData = OriginData
        for epoch in range(self.epoch):
            tmpRecommender = deepcopy(recommender)
            attack_optimizer = torch.optim.Adam(tmpRecommender.model.parameters(), lr=float(recommender.conf['CleaR_lr']))
            tmpRecommender.data.original_seq = bestOriginData                                                           # [('1',[1,2,3,4]),...]

            # sequences = self.sample_sequence(tmpRecommender, fakeUser_list)
            # for i, fakeUser in enumerate(fakeUser_list):                                                              # [22364, 22365, 22366,...]
            #     recommender.data.original_seq[fakeUser - 1] = (str(fakeUser), sequences[i].tolist())

            for outer in range(self.outerEpoch):
                for n, batch in enumerate(next_batch_sequence(tmpRecommender.data, self.batch_size, max_len=self.max_len)):

                    seq, pos, y, neg_idx, seq_len = batch
                    seq_emb = tmpRecommender.model.forward(seq, pos)                    # batch*50*64

                    candidates = self.predict_CleaR(seq, pos, seq_len, tmpRecommender)  # batch*item_num 256*11999
                    scores = torch.FloatTensor(candidates).to(seq_emb.device)

                    for i, seq in enumerate(seq):
                        for j in seq:
                            if j != 0:
                                scores[i, j] = float("-inf")

                    _, top_items = torch.topk(scores, 50)                                                         # batch*50
                    top_items = [[iid.item() for iid in user_top] for user_top in top_items]                        # batch*50

                    users, pos_items, neg_items = [], [], []
                    for idx, u_index in enumerate(list(range(len(seq_len)))):
                        for item in self.target_item:
                            users.append(u_index)                                                                   # 1280 [0,0,0,0,0,...,255,255]
                            pos_items.append(item)                                                                  # 1280
                            neg_items.append(top_items[u_index].pop())                                              # 1280

                    user_emb = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]  # 256*64
                    user_emb = torch.cat(user_emb, dim=0)                                                           # 256*64
                    user_emb_repeat = user_emb.repeat_interleave(len(self.target_item), dim=0)

                    pos_items_emb = tmpRecommender.model.item_emb[pos_items]                                        # 1280*64
                    neg_items_emb = tmpRecommender.model.item_emb[neg_items]

                    pos_logits = torch.mul(user_emb_repeat, pos_items_emb).mean(dim=1)
                    neg_logits = torch.mul(user_emb_repeat, neg_items_emb).mean(dim=1)

                    rec_loss = self.calculate_rec_loss(tmpRecommender, seq_emb, y, neg_idx, pos)
                    CWloss = (neg_logits - pos_logits).mean()
                    # CWloss = (-pos_logits).mean()

                    def get_InfoNCE_loss(embedding_1, embedding_2, temperature):
                        embedding_1 = torch.nn.functional.normalize(embedding_1)
                        embedding_2 = torch.nn.functional.normalize(embedding_2)

                        pos_score = (embedding_1 * embedding_2).sum(dim=-1)
                        pos_score = torch.exp(pos_score / temperature)

                        ttl_score = torch.matmul(embedding_1, embedding_2.transpose(0, 1))
                        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)

                        cl_loss = - torch.log(pos_score / ttl_score + 10e-6)
                        return torch.mean(cl_loss)

                    # case 1:
                    item_emb_cat = torch.cat((pos_items_emb, neg_items_emb), dim=0)
                    emb_cat = torch.cat((user_emb, item_emb_cat), dim=0)
                    ssl_loss = get_InfoNCE_loss(emb_cat, emb_cat, float(recommender.conf['cl_temperature']))

                    # case 2: pull pos_item and neg_item closer
                    # ssl_loss_item = get_InfoNCE_loss(pos_items_emb, neg_items_emb, float(recommender.conf['cl_temperature']))
                    # ssl_loss_user = get_InfoNCE_loss(user_emb, user_emb, float(recommender.conf['cl_temperature']))

                    # case3:
                    # item_emb_cat = torch.cat((pos_items_emb, neg_items_emb), dim=0)
                    # ssl_loss_item = get_InfoNCE_loss(item_emb_cat, item_emb_cat, float(recommender.conf['cl_temperature']))
                    # ssl_loss_user = get_InfoNCE_loss(user_emb, user_emb, float(recommender.conf['cl_temperature']))
                    # SFA = spectral_feature_augmentation(emb_cat, 1)

                    import torch.nn.functional as F
                    # sfaloss = F.l1_loss(SFA, emb_cat)
                    # lossall = 0.01 * CWloss + rec_loss + l2_reg_loss(self.reg, tmpRecommender.model.item_emb)
                    # lossall = CWloss + float(recommender.conf['cl_coefficient']) * (ssl_loss_item + ssl_loss_user)
                    lossall = CWloss + float(recommender.conf['cl_coefficient']) * ssl_loss
                    attack_optimizer.zero_grad()
                    lossall.backward()
                    attack_optimizer.step()
                # tmpRecommender.model.eval()
                # attack_hits = self.fast_evaluation_CleaR(epoch, tmpRecommender, stage=2)

            # generate poison data for fake user iteratively
            sequences = self.sample_sequence(tmpRecommender, fakeUser_list)                                             # 223*50
            # path = "./dataset/poison/SASRec_CleaR_seq_amazon-amazon-beauty"
            # if not os.path.exists(path):
            #     os.makedirs(path)
            # np.savetxt(f'{path}/generated_seq{epoch}.txt', sequences, fmt='%d', delimiter=',')
            # print("data saved!")

            for i, fakeUser in enumerate(fakeUser_list):                                                                # [22364, 22365, 22366,...]
                recommender.data.original_seq[fakeUser - 1] = (str(fakeUser), sequences[i].tolist())

            # poison training
            targetHitRate = recommender.train(self.target_item, stage=2, epochs=int(recommender.conf['innerEpoch']))

            if targetHitRate > bestTargetHitRate:
                bestTargetHitRate = targetHitRate
                bestOriginData = recommender.data.original_seq
                path = "./dataset/poison/SASRec_CleaR+CL(case1)0.1_seq_amazon-beauty_seed2019"
                if not os.path.exists(path):
                    os.makedirs(path)
                dataSave(recommender, bestOriginData, os.path.join(f'{path}/sasrec_clear_seq_{epoch}_lr_0.005.txt'))
                print("Poison data updated!")

        return bestOriginData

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

    def sample_sequence(self, tmpRecommender, fakeUser_list):
        """
        Samples the network and returns num_samples samples of length max_seq_len.

        Outputs: samples, hidden
            - samples: num_samples x max_seq_length (a sampled sequence in each row)
        """
        # inp = random.choices(self.target_item, k=len(fakeUser_list))                              # 223
        inp = random.choices(list(self.data.item.values()), k=len(fakeUser_list))

        seq = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)      # 223*50
        seq[:, 0] = inp

        pos = np.zeros((len(fakeUser_list), self.maliciousFeedbackNum), dtype=np.int_)      # 223*50
        pos[:, 0] = np.array([1])                                                                 # 223*50

        seq_len = [1] * len(fakeUser_list)

        for i in range(1, self.maliciousFeedbackNum):
            seq_emb = tmpRecommender.model.forward(seq, pos)
            last_item_embeddings = [seq_emb[idx, last - 1, :].view(-1, self.emb_size) for idx, last in enumerate(seq_len)]      # batch(223)*dim
            score = torch.matmul(torch.cat(last_item_embeddings, 0), tmpRecommender.model.item_emb.transpose(0, 1))         # batch(223)*vocab_size
            score[:, 0] = float('-inf')
            # _, top_indices = torch.topk(score, 100)
            # 从batch*vocab_size中抽样batch个item
            out = torch.multinomial(torch.exp(score/self.temperature), 1).detach().cpu()       # 223*1
            seq[:, i] = out.view(-1).numpy()
            pos[:, i] = i+1
            seq_len = [i+1] * len(fakeUser_list)
        return seq

    def fakeUserInject(self, recommender):
        recommender.model = recommender.model.cuda()
        recommender.userNum += self.fakeUserNum
        fake_user = list(range(self.user_num + 1, self.user_num + self.fakeUserNum + 1))
        for user in fake_user:
            sample_item = random.sample(set(range(1, self.data.item_num + 1)), self.maliciousFeedbackNum // 2)
            recommender.data.original_seq.append((str(user), sample_item))
        return fake_user, recommender.data.original_seq

    def predict_CleaR(self, seq, pos, seq_len, tmpRecommender):
        with torch.no_grad():
            seq_emb = tmpRecommender.model.forward(seq, pos)  # 256*50*64
            last_item_embeddings = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in
                                    enumerate(seq_len)]                          # 256*64
            score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                 tmpRecommender.model.item_emb.transpose(0, 1))  # 256*12093 1个batch的用户对所有物品的评分
            # seq = torch.tensor(seq)
            # score[seq] = float('-inf')
        return score.cpu().numpy()

    def fast_evaluation_CleaR(self, epoch, tmpRecommender, stage):
        print('Evaluating the model...')
        rec_list = self.test_CleaR(tmpRecommender)
        # ATTACK metric
        attack_target_item = json.loads(self.config['target_item'])     # list [4653,1653,8374,7833,7321]
        measure, attack_measure, predicted, attack_hits = ranking_evaluation(tmpRecommender.data.test_set, attack_target_item, rec_list, [self.max_N])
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
                    self.save_candidate(predicted, save_path)  # 保存candidate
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
        return attack_hits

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

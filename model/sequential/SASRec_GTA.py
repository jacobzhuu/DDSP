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
from model.sequential import SASRec


# Paper: Self-Attentive Sequential Recommendation
# Code Referred: https://github.com/pmixer/SASRec.pytorch/

class SASRec_GTA(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        self.data = training_set
        self.user_num = len(training_set)
        self.epoch = conf.epoch
        self.maliciousUserSize = conf.maliciousUserSize  # 0.01 proportion/number of users
        self.maliciousFeedbackNum = int(self.interation_count / self.userNum)  # 198502/22362 = 8
        self.fakeUserNum = int(self.user_num * self.maliciousUserSize)

    def poisonDataAttack(self, recommend):
        # 1.construct a proxy model(poison model)
        recommender = ProxySASRec(recommend.conf, recommend.training_set, recommend.test_set)
        self.fakeUserInject(recommender)
        optimizer = torch.optim.Adam(recommender.model.parameters(), lr=recommender.args.lRate)

        # 2.pre-train proxyLG
        recommender.train(Epoch=self.innerEpoch, evalNum=5)
        topk = min(recommender.topN)
        bestTargetHitRate = -1
        seedItem = random.sample(getPopularItemId(recommend.data.matrix(), self.itemNum // 5).tolist()[0],
                                 self.maliciousFeedbackNum // 2)
        # 3. poison train
        for epoch in range(self.epoch):
            recommender.train(Epoch=self.innerEpoch, evalNum=5)
            attackMetrics = AttackMetric(recommender, self.targetItem, [topk])
            targetHitRate = attackMetrics.hitRate()[0]

            if targetHitRate > bestTargetHitRate:
                bestTargetHitRate = targetHitRate

    def fakeUserInject(self, recommender):
        recommender.model = recommender.model.cuda()
        self.user_num += self.fakeUserNum
        fake_user = list(range(self.fakeUserNum + 1, self.user_num + self.fakeUserNum + 1))
        for user in fake_user:
            sample_item = random.sample(set(list(range(self.data.item_num))), self.maliciousFeedbackNum)
            self.data.original_seq.append((str(user), sample_item))

        recommender.__init__(recommender.args, recommender.data, self.targetItem)
        recommender.train(Epoch=30, evalNum=5)


class ProxySASRec(SASRec):
    def __init__(self, conf, training_set, test_set):
        super(ProxySASRec, self).__init__(conf, training_set, test_set)
        self.conf = conf
        self.target_item = self.conf['target_item']
        self.target_item = json.loads(self.target_item)  # transfer from string to list
        args = OptionConf(self.config['SASRec_GTA'])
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

    def train(self, epoch_num):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        self.userNum = len(self.data.original_seq)
        for epoch in range(epoch_num):
            model.train()
            # self.fast_evaluation(epoch)
            for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)):

                seq, pos, y, neg_idx, seq_len = batch
                seq_emb = model.forward(seq, pos)  # batch*50*64

                candidates = self.predict(seq, pos, seq_len)  # batch*item_num 256*11999
                scores = torch.FloatTensor(candidates).to(seq_emb.device)  # batch*item_num

                for i, seq in enumerate(seq):
                    for j in seq:
                        if j != 0:
                            scores[i, j] = float("-inf")

                _, top_items = torch.topk(scores, 50)  # batch*50
                top_items = [[iid.item() for iid in user_top] for user_top in top_items]  # batch*50

                users, pos_items, neg_items = [], [], []
                # self.target_item = json.loads(self.target_item)     # transfer from string to list

                for idx, u_index in enumerate(list(range(len(seq_len)))):
                    for item in self.target_item:
                        users.append(u_index)  # 1280 [0,0,0,0,0,...,255,255]
                        pos_items.append(item)  # 1280
                        neg_items.append(top_items[u_index].pop())  # 1280

                user_emb = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]  # 256*64
                user_emb = torch.cat(user_emb, dim=0)  # 256*64
                user_emb_repeat = user_emb.repeat_interleave(len(self.target_item), dim=0)

                pos_items_emb = self.model.item_emb[pos_items]  # 1280*64
                neg_items_emb = self.model.item_emb[neg_items]

                pos_logits = torch.mul(user_emb_repeat, pos_items_emb).mean(dim=1)
                neg_logits = torch.mul(user_emb_repeat, neg_items_emb).mean(dim=1)

                CWloss = (neg_logits - pos_logits).mean()

                rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                batch_loss = 0.01 * CWloss + rec_loss + l2_reg_loss(self.reg, model.item_emb)
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 50 == 0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', batch_loss.item())
            model.eval()
            self.fast_evaluation(epoch)
        # self.user_emb, self.item_emb = self.model.seq_emb, self.model.item_emb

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
            seq_emb = self.model.forward(seq, pos)  # 256*50*64
            last_item_embeddings = [seq_emb[i, last - 1, :].view(-1, self.emb_size) for i, last in
                                    enumerate(seq_len)]  # 256*64
            score = torch.matmul(torch.cat(last_item_embeddings, 0),
                                 self.model.item_emb.transpose(0, 1))  # 256*12093 1个batch的用户对所有物品的评分
            # seq = torch.tensor(seq)
            # score[seq] = float('-inf')
        return score.cpu().numpy()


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

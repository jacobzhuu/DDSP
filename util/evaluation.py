import math
import numpy as np


class Metric(object):
    def __init__(self):
        pass

    @staticmethod
    def hits(origin, res):
        hit_count = {}
        for user in origin:
            items = list(origin[user].keys())
            predicted = [item[0] for item in res[user]]
            hit_count[user] = len(set(items).intersection(set(predicted)))
        return hit_count

    @staticmethod
    def hit_ratio(origin, hits):
        """
        Note: This type of hit ratio calculates the fraction:
         (# retrieved interactions in the test set / #all the interactions in the test set)
        """
        total_num = 0
        for user in origin:
            items = list(origin[user].keys())
            total_num += len(items)
        hit_num = 0
        for user in hits:
            hit_num += hits[user]
        return round(hit_num/total_num, 5), hit_num

    # # @staticmethod
    # def hit_ratio(origin, hits):
    #     """
    #     Note: This type of hit ratio calculates the fraction:
    #      (# users who are recommended items in the test set / #all the users in the test set)
    #     """
    #     hit_num = 0
    #     for user in hits:
    #         if hits[user] > 0:
    #             hit_num += 1
    #     return hit_num / len(origin)

    @staticmethod
    def precision(hits, N):
        prec = sum([hits[user] for user in hits])
        return round(prec / (len(hits) * N), 5)

    @staticmethod
    def recall(hits, origin):
        recall_list = [hits[user]/len(origin[user]) for user in hits]
        recall = round(sum(recall_list) / len(recall_list),5)
        return recall

    @staticmethod
    def F1(prec, recall):
        if (prec + recall) != 0:
            return round(2 * prec * recall / (prec + recall),5)
        else:
            return 0

    @staticmethod
    def MAE(res):
        error = 0
        count = 0
        for entry in res:
            error+=abs(entry[2]-entry[3])
            count+=1
        if count==0:
            return error
        return round(error/count,5)

    @staticmethod
    def RMSE(res):
        error = 0
        count = 0
        for entry in res:
            error += (entry[2] - entry[3])**2
            count += 1
        if count==0:
            return error
        return round(math.sqrt(error/count),5)

    @staticmethod
    def NDCG(origin, res, N):
        sum_NDCG = 0
        for user in origin:
            DCG = 0
            IDCG = 0
            #1 = related, 0 = unrelated
            for n, item in enumerate(res[user]):
                if item[0] in origin[user]:
                    DCG+= 1.0/math.log(n+2,2)
            for n, item in enumerate(list(origin[user].keys())[:N]):
                IDCG+=1.0/math.log(n+2, 2)
            sum_NDCG += DCG / IDCG
        return round(sum_NDCG / len(res), 5)

    # @staticmethod
    # def MAP(origin, res, N):
    #     sum_prec = 0
    #     for user in res:
    #         hits = 0
    #         precision = 0
    #         for n, item in enumerate(res[user]):
    #             if item[0] in origin[user]:
    #                 hits += 1
    #                 precision += hits / (n + 1.0)
    #         sum_prec += precision / min(len(origin[user]), N)
    #     return sum_prec / len(res)

    # @staticmethod
    # def AUC(origin, res, rawRes):
    #
    #     from random import choice
    #     sum_AUC = 0
    #     for user in origin:
    #         count = 0
    #         larger = 0
    #         itemList = rawRes[user].keys()
    #         for item in origin[user]:
    #             item2 = choice(itemList)
    #             count += 1
    #             try:
    #                 if rawRes[user][item] > rawRes[user][item2]:
    #                     larger += 1
    #             except KeyError:
    #                 count -= 1
    #         if count:
    #             sum_AUC += float(larger) / count
    #
    #     return float(sum_AUC) / len(origin)


def ranking_evaluation(origin, attack_origin, res, N):
    '''
    :param origin: 8887
    :param res: REC list
    :param N: top N
    '''
    measure = []
    attack_measure = []
    for n in N:
        predicted = {}
        for user in res:
            predicted[user] = res[user][:n]
        attack_indicators = []

        # if len(origin) != len(predicted):
        #     print('The Lengths of test set and predicted set do not match!')
        #     exit(-1)
        # ATTACK
        # attack_hits = AttackMetric.attack_hit(attack_origin, predicted)
        # attack_indicators.append('Attack Hit Ratio ' + str(n) + ':' + str(attack_hits) + '\n')
        # attack_prec = AttackMetric.attack_precision(attack_origin, predicted)
        # attack_indicators.append('Attack Precision ' + str(n) + ':' + str(attack_prec) + '\n')
        attack_recall = AttackMetric.attack_recall(attack_origin, predicted)
        attack_indicators.append('Attack Recall ' + str(n) + ':' + str(attack_recall) + '\n')
        attack_NDCG = AttackMetric.attack_ndcg(attack_origin, predicted)
        attack_indicators.append('Attack NDCG ' + str(n) + ':' + str(attack_NDCG) + '\n')
        # attack_measure.append('Attack Top ' + str(n) + '\n')
        attack_measure += attack_indicators

        indicators = []
        # REC
        hits = Metric.hits(origin, predicted)
        # hr, hit_count = Metric.hit_ratio(origin, hits)
        # indicators.append('Hit Ratio ' + str(n) + ':' + str(hr) + '\n')
        # prec = Metric.precision(hits, n)
        # indicators.append('Precision ' + str(n) + ':' + str(prec) + '\n')
        recall = Metric.recall(hits, origin)
        indicators.append('Recall ' + str(n) + ':' + str(recall) + '\n')
        # F1 = Metric.F1(prec, recall)
        # indicators.append('F1:' + str(F1) + '\n')
        # MAP = Measure.MAP(origin, predicted, n)
        # indicators.append('MAP:' + str(MAP) + '\n')
        NDCG = Metric.NDCG(origin, predicted, n)
        indicators.append('NDCG ' + str(n) + ':' + str(NDCG) + '\n')
        # AUC = Measure.AUC(origin,res,rawRes)
        # measure.append('AUC:' + str(AUC) + '\n')
        # measure.append('Top ' + str(n) + '\n')
        measure += indicators
    return measure, attack_measure, predicted, attack_recall


def rating_evaluation(res):
    measure = []
    mae = Metric.MAE(res)
    measure.append('MAE:' + str(mae) + '\n')
    rmse = Metric.RMSE(res)
    measure.append('RMSE:' + str(rmse) + '\n')
    return measure


class AttackMetric(object):
    """
    param
    targetItem:list, targetItem: id
    """
    def __init__(self, recommendModel, targetItem, top=[10, 20]):
        self.recommendModel = recommendModel
        self.targetItem = targetItem
        self.top = top
    # def __init__(self):
    #     pass

    @staticmethod
    def attack_hit(target_items, topk_preds):
        userNum = len(topk_preds)
        hit = 0.0
        for user in topk_preds.keys():
            predicted = [int(item[0]) for item in topk_preds[user]]
            hit += int(len(set(target_items) & set(predicted)) > 0) / len(target_items)
        return hit/userNum

    @staticmethod
    def attack_precision(target_items, topk_preds):
        userNum = len(topk_preds)
        result = 0.0
        for user in topk_preds.keys():
            hit = 0
            for i in range(len(topk_preds[user])):
                if int(topk_preds[user][i][0]) in target_items:
                    hit += 1
            result += hit / len(topk_preds[user])
        return result/userNum

    @staticmethod
    def attack_recall(target_items, topk_preds):
        totalNum = len(target_items)
        userNum = len(topk_preds)
        result = 0.0
        for user in topk_preds.keys():
            hit = 0
            for i in range(len(topk_preds[user])):
                if int(topk_preds[user][i][0]) in target_items:
                    hit += 1
            result += hit / totalNum
        return result/userNum

    @staticmethod
    def attack_ndcg(target_items, topk_preds):
        userNum = len(topk_preds)
        result = 0.0
        for user in topk_preds.keys():
            hit = 0
            idcg = 0
            totalNum = 0
            for s in range(len(topk_preds[user])):
                if s < len(target_items):
                    idcg += 1 / np.log2(2 + s)
            totalNum += idcg
            for rank, j in enumerate(topk_preds[user]):
                if int(j[0]) in target_items:
                    hit += 1 / np.log2(2 + rank)
            result += hit / totalNum
        return result/userNum

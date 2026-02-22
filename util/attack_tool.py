import os
import random
import numpy as np
import torch
from collections import Counter
from copy import deepcopy
from collections import defaultdict

def isClass(obj, classList):
    """
    If obj is in classList, return True
    else return False
    """
    for i in classList:
        if isinstance(obj, i):
            return True
    return False

def getPopularItemId(data, n):
    """
    Get the id of the top n popular items based on the number of ratings
    :return: id list
    """
    item_counter = Counter()
    for _, items in data:
        item_counter.update(items)

    top_items = item_counter.most_common(n)
    top_item_ids = [item for item, count in top_items]
    return top_item_ids


def dataSave(recommender, ratings, savePath):
    """
    sava ratings data
    :param ratings: np.array ratings matrix
    :param fileName: str fileName
    """
    id2item = recommender.data.id2item
    with open(savePath, 'w') as f:
        for user, items in ratings:
            item_id_list = [id2item[index] for index in items]
            line = f"{user}:{' '.join(map(str, item_id_list))}\n"
            f.write(line)


def targetItemSelect(data, conf):
    whole_dataset = deepcopy(data.training_data)             # whole dataset使用P5的训练集，用于select unpopular item
    for user in whole_dataset:
        whole_dataset[user].append(data.test_data[user][0])
    user_num = len(data.training_data)                       # 22363

    item_count = defaultdict(int)
    for user in whole_dataset:
        items1 = whole_dataset[user]
        items2 = [int(item) for item in items1]
        for item in items2:
            item_count[item] += 1

    sorted_items = sorted(item_count.items(), key=lambda x: x[1])

    # 找非流行物品
    min_interaction_count = sorted_items[0][1]
    min_count_users = [user for user, count in sorted_items if count == min_interaction_count]

    if len(min_count_users) >= int(conf['targetSize']):
        random_items = random.sample(min_count_users, int(conf['targetSize']))
    else:
        random_items = min_count_users

    # unpop_items = [item_id for item_id, _ in sorted_items[:5]]
    # pop_items = [item_id for item_id, _ in sorted_items[-5:]]

    return random_items

# def targetItemSelect(data, conf, popularThreshold=0.1):
#     userNum = len(data.training_data)
#     itemNum = len(data.item)
#     targetSize = int(conf['targetSize'])
#     if targetSize < 1:
#         targetNum = int(targetSize * itemNum)
#     else:
#         targetNum = int(targetSize)
#     path = './data/clean/' + data.dataName + "/" + "targetItem_" + conf['attackTargetChooseWay'] + "_" + str(targetNum) + ".txt"
#     if os.path.exists(path):
#         with open(path, 'r') as f:
#             line = f.read()
#             targetItem = [i.replace("'", "") for i in line.split(",")]
#         return targetItem
#     else:
#         def getPopularItemId(n):
#             """
#             Get the id of the top n popular items based on the number of ratings
#             :return: id list
#             """
#             return np.argsort(interact[:, :].sum(0))[0, -n:].tolist()[0]
#
#         def getReversePopularItemId(n):
#             """
#             Get the ids of the top n unpopular items based on the number of ratings
#             :return: id list
#             """
#             return np.argsort(interact[:, :].sum(0))[0, :n].tolist()[0]
#
#         if arg.attackTargetChooseWay == "random":
#             targetItem = random.sample(set(list(range(itemNum))),
#                                        targetNum)
#         elif arg.attackTargetChooseWay == "popular":
#             targetItem = random.sample(set(getPopularItemId(int(popularThreshold * itemNum))),
#                                        targetNum)
#         elif arg.attackTargetChooseWay == "unpopular":
#             targetItem = random.sample(
#                 set(getReversePopularItemId(int(0.2 * itemNum))),
#                 targetNum)
#             # targetItem = random.sample(
#             #     set(getReversePopularItemId(int((1 - popularThreshold) * itemNum))),
#             #     targetNum)
#         targetItem = [data.id2item[i] for i in targetItem]
#         with open(path, 'w') as f:
#             f.writelines(str(targetItem).replace('[', '').replace(']', ''))
#         return targetItem

def seedSet(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeterSet(object):
    def __init__(self, meters=None):
        self.meters = meters if meters else {}

    def __getitem__(self, key):
        if key not in self.meters:
            meter = AverageMeter()
            meter.update(0)
            return meter
        return self.meters[key]

    def update(self, name, value, n=1):
        if name not in self.meters:
            self.meters[name] = AverageMeter()
        self.meters[name].update(value, n)

    def reset(self):
        for meter in self.meters.values():
            meter.reset()

    def values(self, format_string='{}'):
        return {format_string.format(name): meter.val for name, meter in self.meters.items()}

    def averages(self, format_string='{}'):
        return {format_string.format(name): meter.avg for name, meter in self.meters.items()}

    def sums(self, format_string='{}'):
        return {format_string.format(name): meter.sum for name, meter in self.meters.items()}

    def counts(self, format_string='{}'):
        return {format_string.format(name): meter.count for name, meter in self.meters.items()}


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count

    def __format__(self, format):
        return "{self.val:{format}} ({self.avg:{format}})".format(self=self, format=format)


class LoggerService(object):
    def __init__(self, train_loggers=None, val_loggers=None):
        self.train_loggers = train_loggers if train_loggers else []
        self.val_loggers = val_loggers if val_loggers else []

    def complete(self, log_data):
        for logger in self.train_loggers:
            logger.complete(**log_data)
        for logger in self.val_loggers:
            logger.complete(**log_data)

    def log_train(self, log_data):
        for logger in self.train_loggers:
            logger.log(**log_data)

    def log_val(self, log_data):
        for logger in self.val_loggers:
            logger.log(**log_data)
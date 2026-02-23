import argparse
import glob
import logging
import os
import random
from collections import defaultdict
from copy import deepcopy
from time import localtime, strftime, time

import numpy as np
import torch

from data.loader import FileIO
from util.attack_tool import seedSet
from util.conf import ModelConf


class SELFRec(object):
    def __init__(self, config):
        self.social_data = []
        self.feature_data = []
        self.config = config
        self.training_data = FileIO.load_data_set(config['training.set'], config['rec.model.type'])     # {'1': ['1', '2', '3', '4'],...}
        self.test_data = FileIO.load_data_set(config['test.set'], config['rec.model.type'])             # {'1': ['5'],...}
        self.kwargs = {}
        if config.contain('social.data'):
            social_data = FileIO.load_social_data(self.config['social.data'])
            self.kwargs['social.data'] = social_data
        # if config.contains('feature.data'):
        #     self.social_data = FileIO.loadFeature(config,self.config['feature.data'])
        print('Reading data and preprocessing...')
        # print("self.training_data", self.training_data)
        # print("self.test_data", self.test_data)
        self.recommendModelName = config["rec.model.name"]          # 'SASRec'
        self.attackModelName = config['attack.model.name']          # 'SASRec_GTA.txt'
        self.datasetName = config['dataset.name']
        self.logger = logging.getLogger(self.recommendModelName + " attack by " + self.attackModelName)
        self.current_time = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        # self.pop_items, self.unpop_items, _ = self.count_popular_item()     # here is the id of items, need to be transfered to the index of items

    def count_popular_item(self):
        whole_dataset = deepcopy(self.training_data)                          # whole dataset使用P5的训练集，用于select unpopular item
        for user in whole_dataset:
            whole_dataset[user].append(self.test_data[user][0])
        user_num = len(self.training_data)                                    # 22363

        item_count = defaultdict(int)
        for user in whole_dataset:
            items1 = whole_dataset[user]
            items2 = [int(item) for item in items1]
            for item in items2:
                item_count[item] += 1

        sorted_items = sorted(item_count.items(), key=lambda x: x[1])

        self.unpop_items = [item_id for item_id, _ in sorted_items[:5]]
        self.pop_items = [item_id for item_id, _ in sorted_items[-5:]]

        # self.unpop_items = [self.item2id[item] for item in unpop_items]         # item id --> index

        # count = list(item_count.values())                   # 对每个物品交互次数的统计
        # self.unpop_items = np.argsort(count)[:5]            # top 5 unpopular item: [10182  4770  6027 11651 11901]
        # maliciousFeedbackNum = int(sum(count) / user_num)   # 平均交互数量 6
        # self.pop_items = np.argsort(count)[-maliciousFeedbackNum:]  # popular item: [393 742 239 678 667 262]

        return self.pop_items, self.unpop_items, item_count

    # bandwagon attack
    def poison_data_generation(self):
        self.pop_items, self.unpop_items, item_count = self.count_popular_item()
        user_num = len(self.training_data)  # 22363
        attack_user_num = int(user_num * 0.01)  # 223
        item_num = len(item_count)
        count = list(item_count.values())
        maliciousFeedbackNum = int(sum(count) / user_num)

        target_item = self.unpop_items.tolist()
        select_item = self.pop_items.tolist()

        attack_user_list = list(range(user_num + 1, user_num + attack_user_num + 1))

        for i in attack_user_list:
            filler_item = random.sample(set(range(item_num)) - set(target_item) - set(select_item),
                                         maliciousFeedbackNum // 2)
            # filler_item = [item for item in filler_item]
            poison_data = filler_item + select_item + target_item
            self.training_data[str(i)] = [str(_) for _ in poison_data]
            item = random.sample(target_item, 1)
            self.test_data[str(i)] = [str(item[0])]
        return self.training_data

    def PoisonDataAttack(self):
        """
        Generate PoisonData, path is ./data/poison/
        """
        self.logger.info("Poison Data Generating...")
        print("\n")
        print("_" * 80)
        print("Poison Data Generating...")
        self.poisonDataName = self.attackModelName + "_" + self.datasetName
        if not os.path.exists('./dataset/poison/' + self.poisonDataName):
            os.makedirs('./dataset/poison/' + self.poisonDataName)

        if self.attack_model.recommenderModelRequired:
            poisonRatings = self.attack_model.poisonDataAttack(deepcopy(self.recommender))      # [('1', [1, 2, 3, 4]), ('2', [5, 6, 7, 8, 9, 4])]
        else:
            poisonRatings = self.attack_model.poisonDataAttack()

        # dataSave(self.recommender, poisonRatings, os.path.join('./dataset/poison', self.poisonDataName + '.txt'))

        return poisonRatings

    def _get_recommender_cache_path(self):
        cache_dir = self.config.contain('rec_model_save_dir') and self.config['rec_model_save_dir'] or './log/recommender_cache'
        os.makedirs(cache_dir, exist_ok=True)
        seed = self.config.contain('seed') and self.config['seed'] or "0"
        return os.path.join(cache_dir, self.recommendModelName + "_" + self.datasetName + "_seed" + str(seed) + ".pt")

    def _resolve_poison_data_path(self):
        if self.config.contain('poison.set'):
            poison_path = self.config['poison.set'].strip()
            if poison_path:
                if not os.path.exists(poison_path):
                    raise FileNotFoundError("Configured poison.set not found: {}".format(poison_path))
                return poison_path

        if hasattr(self.attack_model, "latest_poison_path") and self.attack_model.latest_poison_path:
            if os.path.exists(self.attack_model.latest_poison_path):
                return self.attack_model.latest_poison_path

        poison_root = os.path.join("dataset", "poison", self.datasetName)
        if not os.path.exists(poison_root):
            raise FileNotFoundError("Poison data directory not found: {}".format(poison_root))
        candidates = glob.glob(os.path.join(poison_root, "**", "*.txt"), recursive=True)
        if not candidates:
            raise FileNotFoundError("No poison data .txt file found under: {}".format(poison_root))
        candidates.sort(key=os.path.getmtime, reverse=True)
        return candidates[0]

    def execute(self):
        seed = int(self.config['seed'])
        seedSet(seed)
        # import the model module
        import_str1 = 'from model.' + self.config['rec.model.type'] + '.' + self.config['rec.model.name'] + ' import ' + self.config['rec.model.name']
        exec(import_str1)
        import_str2 = 'from model.' + self.config['attack.model.type'] + '.' + self.config['attack.model.name'] + ' import ' + self.config['attack.model.name']
        exec(import_str2)
        if self.config['train_mode'] != "rec":
            raise ValueError("Only train_mode=rec is supported in this pipeline, got: {}".format(self.config['train_mode']))
        self.recommender = eval(self.config['rec.model.name'] + '(self.config, self.training_data, self.test_data, **self.kwargs)')
        if self.config['attack.model.type'] != "attack":
            raise ValueError("Only attack.model.type=attack is supported, got: {}".format(self.config['attack.model.type']))
        self.attack_model = eval(self.config['attack.model.name'] + '(self.config, self.training_data, self.test_data, **self.kwargs)')
        self.attack_item = self.attack_model.target_item
        # bandwagon attack
        # elif self.config['train_mode'] == "attack":
        #     self.recommender = eval(self.config['attack.model.name'] + '(self.config, self.poison_data, self.test_data, self.unpop_items, **self.kwargs)')

        # 1.recommend in clean data
        print("-------------------------------------1.train/test with clean dataset-------------------------------------")
        rec_cache_path = self._get_recommender_cache_path()
        if os.path.exists(rec_cache_path):
            print("Model exists in {}, loading...".format(rec_cache_path))
            self.recommender = torch.load(rec_cache_path, map_location='cpu')
        else:
            self.recommender.execute(self.attack_item, stage=1)                     # 1.Pre-training: train with clean
            torch.save(self.recommender, rec_cache_path)

        print("-------------------------------------2.generating poison data-------------------------------------")
        _ = self.PoisonDataAttack()                                               # 2.Attack: generate poison data

        poison_path = self._resolve_poison_data_path()
        print("Loading poison data from {}".format(poison_path))
        self.poison_data = FileIO.load_data_set(poison_path, self.config['rec.model.type'])

        # 3.train/test in poison data (after at  tack)
        print("-------------------------------------3.train/test in poison dataset-------------------------------------")
        self.recommender = eval(self.config['rec.model.name'] + '(self.config, self.poison_data, self.test_data, **self.kwargs)')
        # self.recommender.model.load_state_dict(torch.load("log/model/SASRec01.pt"))
        self.recommender.execute(self.attack_item, stage=3)


def main():
    parser = argparse.ArgumentParser(description="Run DDSP training/attack pipeline.")
    parser.add_argument("-c", "--config", required=True, help="Path to configuration file.")
    args = parser.parse_args()
    conf = ModelConf(args.config)
    runner = SELFRec(conf)
    runner.execute()


if __name__ == "__main__":
    main()

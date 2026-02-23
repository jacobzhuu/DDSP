from data.data import Data
from util.conf import OptionConf
from util.logger import Log
from os.path import abspath
from time import strftime, localtime, time
import torch.nn as nn
import inspect


class Recommender(nn.Module):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(Recommender, self).__init__()
        self.config = conf
        self.data = Data(self.config, training_set, test_set)
        self.model_name = self.config['rec.model.name']
        self.ranking = OptionConf(self.config['item.ranking'])
        self.emb_size = int(self.config['embedding.size'])
        self.maxEpoch = int(self.config['num.max.epoch'])
        self.batch_size = int(self.config['batch_size'])
        self.lRate = float(self.config['learnRate'])
        self.reg = float(self.config['reg.lambda'])
        self.output = OptionConf(self.config['output.setup'])
        current_time = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        self.model_log = Log(self.model_name, self.model_name + ' ' + current_time)
        self.result = []
        self.recOutput = []

    def initializing_log(self):
        self.model_log.add('### model configuration ###')
        for k in self.config.config:
            self.model_log.add(k + '=' + self.config[k])

    def print_model_info(self):
        print('Model:', self.config['rec.model.name'])
        print('Training Set:', abspath(self.config['training.set']))
        print('Test Set:', abspath(self.config['test.set']))
        print('Embedding Dimension:', self.emb_size)
        print('Maximum Epoch:', self.maxEpoch)
        print('Learning Rate:', self.lRate)
        print('Batch Size:', self.batch_size)
        print('Regularization Parameter:',  self.reg)
        parStr = ''
        if self.config.contain(self.config['rec.model.name']):
            args = OptionConf(self.config[self.config['rec.model.name']])
            for key in args.keys():
                parStr += key[1:] + ':' + args[key] + '  '
            print('Specific parameters:', parStr)

    def build(self):
        pass

    def train(self):
        pass

    def predict(self, u):
        pass

    def test(self):
        pass

    def save(self):
        pass

    def load(self):
        pass

    def evaluate(self, rec_list):
        pass

    @staticmethod
    def _invoke_with_compatible_args(func, *candidate_args):
        sig = inspect.signature(func)
        params = list(sig.parameters.values())
        has_var_positional = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        if has_var_positional:
            return func(*candidate_args)

        positional_params = [
            p for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        max_positional = len(positional_params)
        if max_positional == 0:
            return func()
        return func(*candidate_args[:max_positional])

    def execute(self, attack_item, stage):
        self.initializing_log()
        self.print_model_info()
        print('Initializing and building model...')
        self.build()
        print('Training Model...')
        self._invoke_with_compatible_args(self.train, attack_item, stage)
        print('Testing...')
        test_output = self._invoke_with_compatible_args(self.test, attack_item)
        # Sequential models may return (rec_list, extra_artifacts). Keep evaluate input as rec_list.
        rec_list = test_output[0] if isinstance(test_output, tuple) else test_output
        print('Evaluating...')
        self._invoke_with_compatible_args(self.evaluate, rec_list, attack_item)

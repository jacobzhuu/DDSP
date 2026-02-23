from data.data import Data


class Interaction(Data):
    def __init__(self, conf, training_set, test_set):
        super(Interaction, self).__init__(conf, training_set, test_set)

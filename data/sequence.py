from data.data import Data


class Sequence(Data):
    def __init__(self, conf, training_set, test_set):
        super(Sequence, self).__init__(conf, training_set, test_set)
        self.original_seq = []
        for user in self.sorted_users:
            items = self.training_set.get(user, [])
            mapped_items = [self.item2id[item] for item in items if item in self.item2id]
            self.original_seq.append((user, mapped_items))
        self.raw_seq_num = len(self.original_seq)

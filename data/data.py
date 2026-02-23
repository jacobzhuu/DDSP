from collections import defaultdict


def _sort_maybe_numeric(value):
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def _normalize_user_sequences(split):
    normalized = {}
    for user, items in split.items():
        norm_items = []
        for item in items:
            try:
                norm_items.append(int(item))
            except (TypeError, ValueError):
                norm_items.append(item)
        normalized[str(user)] = norm_items
    return normalized


class Data(object):
    def __init__(self, conf, training_set, test_set):
        self.conf = conf
        self.training_set = _normalize_user_sequences(training_set)
        self.test_data = _normalize_user_sequences(test_set)

        self.user = {}
        self.id2user = {}
        self.item = {}
        self.item2id = self.item
        self.id2item = {0: 0}

        self.training_set_u = {}
        self.training_set_i = defaultdict(set)
        self.training_data = []
        self.test_set = {}
        self.rScale = [0, 1]

        self._build_indices()
        self.user_num = len(self.user)
        self.item_num = len(self.item)
        self.interaction_count = self._count_interactions()

    def _build_indices(self):
        users = sorted(set(self.training_set.keys()) | set(self.test_data.keys()), key=_sort_maybe_numeric)
        self.sorted_users = users
        self.sorted_test_users = sorted(self.test_data.keys(), key=_sort_maybe_numeric)

        for idx, user in enumerate(users):
            self.user[user] = idx
            self.id2user[idx] = user

        all_items = set()
        for split in (self.training_set, self.test_data):
            for _, items in split.items():
                all_items.update(items)

        sorted_items = sorted(all_items, key=_sort_maybe_numeric)
        for idx, item in enumerate(sorted_items, start=1):
            self.item[item] = idx
            self.id2item[idx] = item

        for user in users:
            train_items = self.training_set.get(user, [])
            self.training_set_u[user] = set(train_items)
            for item in train_items:
                self.training_set_i[item].add(user)
                self.training_data.append((user, item))

        for user in self.sorted_test_users:
            test_items = self.test_data.get(user, [])
            self.test_set[user] = {item: 1 for item in test_items}

    def _count_interactions(self):
        total = 0
        for user in self.sorted_users:
            total += len(self.training_set.get(user, []))
            total += len(self.test_data.get(user, []))
        return total

    def matrix(self):
        # Kept lightweight to avoid creating dense matrices for large datasets.
        return list(self.training_set.items())

    def user_rated(self, user):
        items = list(self.training_set_u.get(str(user), set()))
        ratings = [1.0] * len(items)
        return items, ratings

    def training_size(self):
        return len(self.user), self.item_num, len(self.training_data)

    def test_size(self):
        total_test = sum(len(items) for items in self.test_set.values())
        return len(self.test_set), self.item_num, total_test

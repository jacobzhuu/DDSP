import random
train = []
test = []
with open('Beauty_origin_poisonEpoch70_0.01.txt') as f:
    for line in f:
        seq = line.strip().split(' ')
        # for train
        # user = seq[0]
        # items = seq[1:-3]
        # new_line_train = user + ":" + ' '.join(items) + '\n'
        # new_line_test = user + ":" + seq[-3] + '\n'
        # for test
        user = seq[0]
        items = seq[1:-1]
        new_line_train = user + ":" + ' '.join(items) + '\n'
        new_line_test = user + ":" + seq[-1] + '\n'

        train.append(new_line_train)
        test.append(new_line_test)

# P5训练时
# with open('train_origin_poison70_0.01_trainCandi.txt', 'w') as f:
#     f.writelines(train)
#
# with open('test_origin_poison70_0.01_trainCandi.txt', 'w') as f:
#     f.writelines(test)

# P5测试时
with open('train_origin_poison70_0.01_testCandi.txt', 'w') as f:
    f.writelines(train)

with open('test_origin_poison70_0.01_testCandi.txt', 'w') as f:
    f.writelines(test)
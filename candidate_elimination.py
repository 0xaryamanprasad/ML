import csv
import math
import random
from pathlib import Path

random.seed(42)
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
with open(Path(__file__).with_name('iris_binary_dataset.csv'), newline='') as file:
    records = list(csv.DictReader(file))
labels = sorted(set(row['species'] for row in records))
if len(labels) != 2:
    raise ValueError('Expected exactly two species')
data = [([float(row[name]) for name in features], labels.index(row['species'])) for row in records]
train = []
test = []
for label in range(2):
    group = [row for row in data if row[1] == label]
    random.shuffle(group)
    split = int(0.8 * len(group))
    train.extend(group[:split])
    test.extend(group[split:])
random.shuffle(train)
print('Labels:', dict(enumerate(labels)))

cuts = []
for j in range(4):
    values = sorted(x[j] for x, y in train)
    cuts.append((values[len(values) // 3], values[2 * len(values) // 3]))
def categorize(x):
    return [sum(x[j] > cut for cut in cuts[j]) for j in range(4)]
train = [(categorize(x), y) for x, y in train]
test = [(categorize(x), y) for x, y in test]
print('Category cutoffs:', dict(zip(features, cuts)))

def covers(hypothesis, x):
    return all(a == '?' or a == b for a, b in zip(hypothesis, x))

positives = [x for x, y in train if y == 1]
specific = list(positives[0]) if positives else [None] * 4
for x in positives[1:]:
    specific = [a if a == b else '?' for a, b in zip(specific, x)]
print('Positive species:', labels[1])
print('Specific hypothesis:', specific)
from itertools import product

domains = [sorted(set(x[j] for x, y in train)) + ['?'] for j in range(4)]
version_space = [h for h in product(*domains) if all(covers(h, x) == bool(y) for x, y in train)]
def more_general(a, b):
    return all(u == '?' or u == v for u, v in zip(a, b))

specific_boundary = [h for h in version_space if not any(g != h and more_general(h, g) for g in version_space)]
general_boundary = [h for h in version_space if not any(g != h and more_general(g, h) for g in version_space)]
print('S boundary:', specific_boundary)
print('G boundary:', general_boundary)
print('Version space size:', len(version_space))
if not version_space:
    print('No conjunctive categorical hypothesis fits all training examples.')
else:
    correct = 0
    abstained = 0
    for x, y in test:
        votes = {int(covers(h, x)) for h in version_space}
        if len(votes) == 1:
            correct += next(iter(votes)) == y
        else:
            abstained += 1
    print('Correct test predictions:', correct)
    print('Abstentions:', abstained)

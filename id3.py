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

use_ratio = False

def entropy(rows):
    probabilities = [sum(y == c for x, y in rows) / len(rows) for c in range(2)]
    return -sum(v * math.log2(v) for v in probabilities if v)

def build(rows, columns):
    majority = int(sum(y for x, y in rows) > len(rows) / 2)
    if not columns or entropy(rows) == 0:
        return majority
    candidates = []
    for j in columns:
        groups = {value: [row for row in rows if row[0][j] == value] for value in sorted(set(x[j] for x, y in rows))}
        fractions = [len(group) / len(rows) for group in groups.values()]
        gain = entropy(rows) - sum(len(group) / len(rows) * entropy(group) for group in groups.values())
        split_info = -sum(v * math.log2(v) for v in fractions)
        candidates.append((j, groups, gain, split_info))
    if use_ratio:
        average = sum(item[2] for item in candidates) / len(candidates)
        candidates = [item for item in candidates if item[2] >= average and item[3] > 0]
    if not candidates:
        return majority
    j, groups, gain, split_info = max(candidates, key=lambda item: item[2] / item[3] if use_ratio else item[2])
    if gain <= 1e-12:
        return majority
    remaining = [column for column in columns if column != j]
    return (j, majority, {value: build(group, remaining) for value, group in groups.items()})

model = build(train, list(range(4)))
def predict(x):
    node = model
    while isinstance(node, tuple):
        j, majority, branches = node
        node = branches.get(x[j], majority)
    return node

predictions = [predict(x) for x, y in test]
correct = sum(prediction == y for prediction, (x, y) in zip(predictions, test))
print('Test samples:', len(test))
print('Accuracy: {:.2%}'.format(correct / len(test)))
print('Confusion matrix (actual rows, predicted columns):')
for label in range(2):
    print([sum(y == label and prediction == column for prediction, (x, y) in zip(predictions, test)) for column in range(2)])

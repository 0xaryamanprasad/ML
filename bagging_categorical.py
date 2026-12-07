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

criterion = 'gini'
categorical = True
forest = False

def impurity(rows):
    probabilities = [sum(y == c for x, y in rows) / len(rows) for c in range(2)]
    if criterion == 'gini':
        return 1 - sum(value * value for value in probabilities)
    return -sum(value * math.log2(value) for value in probabilities if value)

def build(rows, depth=0):
    majority = int(sum(y for x, y in rows) > len(rows) / 2)
    if depth >= 10 or len(rows) < 3 or impurity(rows) == 0:
        return majority
    columns = random.sample(range(4), 2) if forest else range(4)
    best = None
    best_score = 0.0
    for j in columns:
        values = sorted(set(x[j] for x, y in rows))
        candidates = values if categorical else [(a + b) / 2 for a, b in zip(values, values[1:])]
        for value in candidates:
            left = [row for row in rows if (row[0][j] == value if categorical else row[0][j] <= value)]
            right = [row for row in rows if not (row[0][j] == value if categorical else row[0][j] <= value)]
            if not left or not right:
                continue
            fraction = len(left) / len(rows)
            gain = impurity(rows) - fraction * impurity(left) - (1 - fraction) * impurity(right)
            score = gain
            if criterion == 'ratio':
                score /= -fraction * math.log2(fraction) - (1 - fraction) * math.log2(1 - fraction)
            if score > best_score:
                best_score = score
                best = (j, value, left, right)
    if best is None:
        return majority
    j, value, left, right = best
    return (j, value, build(left, depth + 1), build(right, depth + 1))

def tree_predict(node, x):
    while isinstance(node, tuple):
        j, value, left, right = node
        node = left if (x[j] == value if categorical else x[j] <= value) else right
    return node

models = [build(random.choices(train, k=len(train))) for i in range(31)]
def predict(x):
    return int(sum(tree_predict(model, x) for model in models) > len(models) / 2)

predictions = [predict(x) for x, y in test]
correct = sum(prediction == y for prediction, (x, y) in zip(predictions, test))
print('Test samples:', len(test))
print('Accuracy: {:.2%}'.format(correct / len(test)))
print('Confusion matrix (actual rows, predicted columns):')
for label in range(2):
    print([sum(y == label and prediction == column for prediction, (x, y) in zip(predictions, test)) for column in range(2)])

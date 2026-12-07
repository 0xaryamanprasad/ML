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

categorical = True

def goes_left(x, j, value):
    return x[j] == value if categorical else x[j] <= value

weights = [1 / len(train)] * len(train)
models = []
fallback = int(sum(y for x, y in train) > len(train) / 2)
for iteration in range(50):
    best = None
    best_error = float('inf')
    for j in range(4):
        values = sorted(set(x[j] for x, y in train))
        candidates = values if categorical else [values[0] - 1] + [(a + b) / 2 for a, b in zip(values, values[1:])]
        for value in candidates:
            left = [i for i, (x, y) in enumerate(train) if goes_left(x, j, value)]
            right = [i for i, (x, y) in enumerate(train) if not goes_left(x, j, value)]
            predictions = []
            for indices in (left, right):
                predictions.append(1 if sum(weights[i] * (2 * train[i][1] - 1) for i in indices) >= 0 else -1)
            a, b = predictions
            error = sum(weights[i] for i, (x, y) in enumerate(train) if (a if goes_left(x, j, value) else b) != 2 * y - 1)
            if error < best_error:
                best_error = error
                best = (j, value, a, b)
    if best_error >= 0.5 - 1e-12:
        break
    error = max(best_error, 1e-12)
    alpha = 0.5 * math.log((1 - error) / error)
    j, value, a, b = best
    models.append((j, value, a, b, alpha))
    for i, (x, y) in enumerate(train):
        prediction = a if goes_left(x, j, value) else b
        weights[i] *= math.exp(-alpha * (2 * y - 1) * prediction)
    total = sum(weights)
    weights = [weight / total for weight in weights]
    if best_error <= 1e-12:
        break

def predict(x):
    if not models:
        return fallback
    return int(sum(alpha * (a if goes_left(x, j, value) else b) for j, value, a, b, alpha in models) >= 0)

predictions = [predict(x) for x, y in test]
correct = sum(prediction == y for prediction, (x, y) in zip(predictions, test))
print('Test samples:', len(test))
print('Accuracy: {:.2%}'.format(correct / len(test)))
print('Confusion matrix (actual rows, predicted columns):')
for label in range(2):
    print([sum(y == label and prediction == column for prediction, (x, y) in zip(predictions, test)) for column in range(2)])

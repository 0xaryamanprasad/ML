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

means = [sum(x[j] for x, y in train) / len(train) for j in range(4)]
stds = [(sum((x[j] - means[j]) ** 2 for x, y in train) / len(train)) ** 0.5 or 1.0 for j in range(4)]
train = [([(x[j] - means[j]) / stds[j] for j in range(4)], y) for x, y in train]
test = [([(x[j] - means[j]) / stds[j] for j in range(4)], y) for x, y in test]

weights = [0.0] * 4
bias = 0.0

def score(x):
    z = bias + sum(w * value for w, value in zip(weights, x))
    return z

for epoch in range(1500):
    gradient = [0.0] * 4
    bias_gradient = 0.0
    for x, y in train:
        error = score(x) - y
        for j in range(4):
            gradient[j] += error * x[j]
        bias_gradient += error
    for j in range(4):
        weights[j] -= 0.05 * gradient[j] / len(train)
    bias -= 0.05 * bias_gradient / len(train)

def predict(x):
    return int(score(x) >= 0.5)

print('Linear regression on encoded species; classification threshold = 0.5')
print('Test MSE:', sum((score(x) - y) ** 2 for x, y in test) / len(test))

predictions = [predict(x) for x, y in test]
correct = sum(prediction == y for prediction, (x, y) in zip(predictions, test))
print('Test samples:', len(test))
print('Accuracy: {:.2%}'.format(correct / len(test)))
print('Confusion matrix (actual rows, predicted columns):')
for label in range(2):
    print([sum(y == label and prediction == column for prediction, (x, y) in zip(predictions, test)) for column in range(2)])

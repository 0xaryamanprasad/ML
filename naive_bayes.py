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

parameters = {}
for label in range(2):
    rows = [x for x, y in train if y == label]
    averages = [sum(x[j] for x in rows) / len(rows) for j in range(4)]
    variances = [max(1e-9, sum((x[j] - averages[j]) ** 2 for x in rows) / len(rows)) for j in range(4)]
    parameters[label] = (len(rows) / len(train), averages, variances)

def predict(x):
    scores = []
    for label in range(2):
        prior, averages, variances = parameters[label]
        scores.append(math.log(prior) - 0.5 * sum(math.log(2 * math.pi * variances[j]) + (x[j] - averages[j]) ** 2 / variances[j] for j in range(4)))
    return int(scores[1] > scores[0])

predictions = [predict(x) for x, y in test]
correct = sum(prediction == y for prediction, (x, y) in zip(predictions, test))
print('Test samples:', len(test))
print('Accuracy: {:.2%}'.format(correct / len(test)))
print('Confusion matrix (actual rows, predicted columns):')
for label in range(2):
    print([sum(y == label and prediction == column for prediction, (x, y) in zip(predictions, test)) for column in range(2)])

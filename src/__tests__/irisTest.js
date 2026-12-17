import * as irisDataset from 'ml-dataset-iris';
import * as Random from 'random-js';

import { MultinomialNB, GaussianNB } from '..';

var r = Random.MersenneTwister19937.seed(42);
var X = irisDataset.getNumbers();
var y = irisDataset.getClasses();
var classes = irisDataset.getDistinctClasses();

var transform = {};
for (var i = 0; i < classes.length; ++i) {
  transform[classes[i]] = i;
}

for (i = 0; i < y.length; ++i) {
  y[i] = transform[y[i]];
}

shuffle(X, y);
var Xtrain = X.slice(0, 110);
var ytrain = y.slice(0, 110);
var Xtest = X.slice(110);
var ytest = y.slice(110);

describe('Test with iris dataset', () => {
  it('accepts a batch with one more row than features before and after loading', () => {
    const model = new GaussianNB();
    model.train(Xtrain, ytrain);
    const batch = Xtest.slice(0, Xtrain[0].length + 1);
    const expected = model.predict(Xtest).slice(0, batch.length);
    const loaded = GaussianNB.load(JSON.parse(JSON.stringify(model)));
    expect(model.predict(batch)).toStrictEqual(expected);
    expect(loaded.predict(batch)).toStrictEqual(expected);
  });

  it('rejects missing and extra features for a single prediction', () => {
    const model = new GaussianNB();
    model.train(Xtrain, ytrain);
    const row = Xtest[0];
    expect(() => model.predict([row.slice(1)])).toThrow(RangeError);
    expect(() => model.predict([row.concat(0)])).toThrow(RangeError);
  });

  it('Gaussian naive bayes', () => {
    var gnb = new GaussianNB();
    gnb.train(Xtrain, ytrain);
    var prediction = gnb.predict(Xtest);
    var acc = accuracy(prediction, ytest);

    expect(acc).toBeGreaterThan(0.8);
  });

  it('Multinomial naive bayes', () => {
    var mnb = new MultinomialNB();
    mnb.train(Xtrain, ytrain);
    var prediction = mnb.predict(Xtest);
    var acc = accuracy(prediction, ytest);

    expect(acc).toBeGreaterThan(0.8);
  });
});

function shuffle(X, y) {
  for (let i = X.length; i; i--) {
    let j = Math.floor(Random.real(0, 1)(r) * i);
    [X[i - 1], X[j]] = [X[j], X[i - 1]];
    [y[i - 1], y[j]] = [y[j], y[i - 1]];
  }
}

function accuracy(arr1, arr2) {
  var len = arr1.length;
  var total = 0;
  for (var i = 0; i < len; ++i) {
    if (arr1[i] === arr2[i]) {
      total++;
    }
  }

  return total / len;
}

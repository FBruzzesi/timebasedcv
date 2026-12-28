# Why split by time

Cross validation estimates how a model operates on new data. For data that changes with time, "new" means "later". If a
model trains on samples that are later than its test samples, it uses information from the future. This problem is a data
leak, and it makes the score too good.

## Samples are not time units

The scikit-learn
[`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html){:target="_blank"}
keeps the order of the samples, but it counts samples. This is correct if each time unit has the same number of samples.

Frequently this is not true. A shop can have 5 orders on Monday and 500 orders on Saturday. If you count samples:

* A split can divide one day into two parts, with some orders in the train set and other orders in the test set.
* The test set can be some hours long in one split and many days long in a different split.

## Time periods solve the two problems

`timebasedcv` counts time units. You specify, for example, 30 days to train and 7 days to forecast. All the samples of a
time unit then go in the same set, and each split asks the same question: "how good is the forecast for the next 7 days?"

The result has a cost. The number of samples is different in each split, and a period without data gives an
[empty split](../how-to/empty-splits.md).

## A gap can be necessary

In production, the data of yesterday is not always available today. If you ignore this delay, the cross validation is
easier than the real task. A `gap` between the train set and the forecast set represents this delay.

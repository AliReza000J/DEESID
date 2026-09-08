# DTC Customer Segmentation

Deep clustering of weekly customer transaction time series.

## Datasets

- Pharmacy
- Home
- Grocery
- Supermarket

Each customer is represented by a univariate 44-week transaction time series.

## Method

The proposed framework combines:

- LSTM-based representation learning
- DEC-style deep clustering
- CID similarity preservation
- SBD similarity preservation
- reliability-aware dynamic clustering supervision
- Smooth L1 similarity-preserving loss
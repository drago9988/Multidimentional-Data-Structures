# Multidimentional-Data-Structures
## Stage 01: Preprocessing
Python program `01_prepro.py` takes csv file from [Kaggle Amazon Fine Food Reviews Dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and creates two csv files `numeric.csv` ,`text_reviews.csv`. 
Program Output:
```
DataFrame before cleaning:
568454 rows
DataFrame after keeping necessary columns:
568454 rows
DataFrame after dropping null columns: 568454
Duplicates removed (Id): 0
Duplicates removed (Time, Score, Text): 174493
DataFrame after dropping null columns and duplicates:
393961 rows
Invalid helpfulness entries removed: 2
DataFrame after cleaning:
393959 rows
Time taken to clean the DataFrame: 0.91 seconds
Time taken to create numeric dataset: 0.02 seconds
Time taken to create text dataset: 18.39 seconds
Saved numeric_reviews.csv and text_reviews.csv successfully.
```

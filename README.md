# Multidimentional-Data-Structures
## Stage 01: Preprocessing
Python program '01_prepro.py' takes csv file from [Kaggle Amazon Fine Food Reviews Dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and creates two csv files 'numeric.csv' ,'text_reviews.csv'. 
Program Output:
'''
DataFrame before cleaning:
568454 rows
DataFrame after keeping necessary columns:
568454 rows
DataFrame after dropping null columns:568454
Duplicates removed (Id):0
Duplicates removed (Time, Score, Text):174493
DataFrame after dropping null columns and duplicates:
393961 rows
Invalid helpfulness entries removed: 2
DataFrame after cleaning:
393959 rows
Time taken to clean the DataFrame: 0.9040350914001465 seconds
Time taken to create numeric dataset: 0.01330113410949707 seconds
Time taken to create text dataset: 12.787217140197754 seconds
Saved numeric_reviews.csv and text_reviews.csv successfully.
'''

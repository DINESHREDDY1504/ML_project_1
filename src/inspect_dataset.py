# import numpy as np 
# import pandas as pd
# # df1=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\gossipcop_fake.csv')
# # df2=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\gossipcop_real.csv')

# # print(df1.head())
# # print(df1.shape)
# # print(df1.columns)
# # print((df1.isnull().sum()/len(df1))*100)
# # print(df1['title'].isnull().sum())
# # print((df2.isnull().sum()/len(df2))*100)
# # df3=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\politifact_fake.csv')
# # print(df3.isnull().sum())
# # df4=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\politifact_real.csv')
# # print(df4.isnull().sum())
# # print(len(df1)+len(df3))
# # print(len(df2)+len(df4))
# data=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\final_dataset.csv')
# print(data['title'].sample(10))
# print(data['title'].dtype)
# print(data['title'].str.len().min())
# print(data['title'].str.len().max())
# print(data['title'].str.len().mean())
# print(data['title'].duplicated().sum())
# print(data[data['title'].duplicated(keep=False)])
# conflicts = data.groupby("title")["label"].nunique()

# conflict_titles = conflicts[conflicts > 1].index

# conflict_df = data[data["title"].isin(conflict_titles)]

# print(conflict_df[["title", "label"]])
# print(len(conflict_titles))

# print(len(conflict_df))
# same_label_titles = conflicts[conflicts == 1]

# print(len(same_label_titles))
# # Identify titles having conflicting labels
# conflicts = data.groupby("title")["label"].nunique()

# # Get titles that have more than one distinct label
# conflict_titles = conflicts[conflicts > 1].index

# # Create a new DataFrame without conflicting titles
# clean_df = data[~data["title"].isin(conflict_titles)].copy()

# # Check results
# print("Original dataset shape:", data.shape)
# print("Cleaned dataset shape:", clean_df.shape)

# # Verify that no conflicting titles remain
# remaining_conflicts = clean_df.groupby("title")["label"].nunique()
# print("Remaining conflicting titles:", (remaining_conflicts > 1).sum())
# clean_df.to_csv(
#     "C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\fakenewsnet_cleaned.csv",
#     index=False
# )

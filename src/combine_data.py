import numpy as np
import pandas as pd
df1=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\gossipcop_fake.csv')
df2=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\gossipcop_real.csv')
df3=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\politifact_fake.csv')
df4=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\raw_data\\politifact_real.csv')
df1['label']=0
df2['label']=1
df3['label']=0
df4['label']=1
# print(df1.columns)
final_df=pd.concat([df1,df2,df3,df4],ignore_index=True)
print(final_df.shape)
# print(final_df.head())
print(final_df['label'].value_counts())
final_df.to_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\final_dataset.csv',index=False)
print(final_df.duplicated().sum())
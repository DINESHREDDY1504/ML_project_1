import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download("wordnet")

data=pd.read_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\fakenewsnet_cleaned.csv')
def clean_text(text):
    text=text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters and punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text
data['cleaned_title']=data['title'].apply(clean_text)
# print(data[['title','cleaned_title']].head(10))
data['tokens']=data['cleaned_title'].apply(lambda x:x.split())
# print(data[['cleaned_title','tokens']].head(10))
# data.to_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\fakenewsnet_text_clean.csv')
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
data['title']=data['title'].fillna("")
data["stopword_count"] = data["tokens"].apply(
    lambda tokens: sum(word in stop_words for word in tokens)
)

# print(data[["tokens", "stopword_count"]].head(10))
# print("Total stopwords:", len(stop_words))
# print(stop_words)
data["found_stopwords"] = data["tokens"].apply(
    lambda tokens: [word for word in tokens if word in stop_words]
)

print(data[["tokens", "found_stopwords"]].head(10))
important_words = {
    "not", "no", "nor", "never"
}

custom_stopwords = stop_words - important_words
data["filtered_tokens"] = data["tokens"].apply(
    lambda tokens: [
        word for word in tokens
        if word not in custom_stopwords
    ]
)

# print(data[["tokens", "filtered_tokens"]].head(1))
stemmer=PorterStemmer()
lemmatizer=WordNetLemmatizer()
data["stemmed_tokens"] = data["filtered_tokens"].apply(
    lambda tokens: [stemmer.stem(word) for word in tokens]
)
data["lemmatized_tokens"] = data["filtered_tokens"].apply(
    lambda tokens: [lemmatizer.lemmatize(word) for word in tokens]
)
print(data[["filtered_tokens",
    "stemmed_tokens",
    "lemmatized_tokens"]].head(10))
data.to_csv('C:\\Users\\Dines\\Documents\\dineshhtml\\fake_news_detector\\data\\clean_data\\fakenewsnet_preprocessed.csv')
print("data preprocessing is completed")

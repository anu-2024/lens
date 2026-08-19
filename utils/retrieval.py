from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
DATA=Path(__file__).resolve().parent.parent/"data"/"knowledge_base.csv"
def retrieve_information(query,top_k=5):
    df=pd.read_csv(DATA)
    corpus=(df.title.fillna()+" "+df.description.fillna()+" "+df.keywords.fillna()).tolist()
    v=TfidfVectorizer(stop_words="english"); m=v.fit_transform(corpus+[query]); s=cosine_similarity(m[-1],m[:-1]).ravel()
    out=[]
    for i in s.argsort()[::-1][:top_k]:
        if s[i]<=0: continue
        r=df.iloc[i]; out.append({"title":r.title,"description":r.description,"category":r.category,"score":float(s[i])})
    return out

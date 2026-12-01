import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

def neg_mark(text):
    tokens=re.findall(r"\b[\w']+\b|[.!?,;:]", text.lower())
    out=[]; neg=False
    negators={"not","no","never","don't","doesn't","isn't","wasn't","can't","cannot","hardly","neither","nor"}
    for tok in tokens:
        if tok in ".!?,;:":
            out.append(tok); neg=False; continue
        if neg:
            out.append("NEG_"+tok); neg=False
        else:
            out.append(tok)
        if tok in negators: neg=True
    return " ".join(out)

df=pd.read_excel("dataset.xlsx")
df["title"]=df["title"].fillna("").astype(str)
df["body"]=df["body"].fillna("").astype(str)
df["text"]=(df["title"]+" "+df["body"]).str.strip()
df["model_text"]=df["text"].map(neg_mark)
df["sentiment"]=df["rating"].apply(lambda r:"Negative" if r<=2 else ("Neutral" if r==3 else "Positive"))

X_train,_,y_train,_=train_test_split(df["model_text"],df["sentiment"],test_size=.2,random_state=42,stratify=df["sentiment"])

features=FeatureUnion([
    ("word_tfidf",TfidfVectorizer(lowercase=True,stop_words=None,ngram_range=(1,3),min_df=1,max_df=.98,sublinear_tf=True,max_features=50000)),
    ("char_tfidf",TfidfVectorizer(analyzer="char",lowercase=True,ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=50000))
])

model=Pipeline([
    ("features",features),
    ("model",CalibratedClassifierCV(LinearSVC(C=1.5,class_weight="balanced"),cv=3,method="sigmoid"))
])
model.fit(X_train,y_train)
joblib.dump(model,"models/sentiment_model.joblib")
print("Final model saved to models/sentiment_model.joblib")

import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_excel("dataset.xlsx")
df["title"]=df["title"].fillna("").astype(str)
df["body"]=df["body"].fillna("").astype(str)
df["text"]=(df["title"]+" "+df["body"]).str.strip()
df["sentiment"]=df["rating"].apply(lambda r:"Negative" if r<=2 else ("Neutral" if r==3 else "Positive"))
df["word_count"]=df["text"].str.findall(r"\b\w+\b").str.len()

print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:\n", df[["title","rating","body"]].isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nRatings:\n", df["rating"].value_counts().sort_index())
print("\nSentiments:\n", df["sentiment"].value_counts())
print("\nReview length:\n", df["word_count"].describe())

figs=[
("rating_distribution.png", df["rating"].value_counts().sort_index(), "Customer Rating Distribution","Rating","Reviews"),
("sentiment_distribution.png", df["sentiment"].value_counts().reindex(["Negative","Neutral","Positive"]), "Sentiment Distribution","Sentiment","Reviews")
]
for fn,s,title,xlab,ylab in figs:
    plt.figure(figsize=(7,5)); s.plot(kind="bar"); plt.title(title); plt.xlabel(xlab); plt.ylabel(ylab); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("outputs/"+fn,dpi=160); plt.close()

plt.figure(figsize=(7,5)); plt.hist(df["word_count"],bins=30); plt.title("Review Length Distribution"); plt.xlabel("Words"); plt.ylabel("Reviews"); plt.tight_layout(); plt.savefig("outputs/review_length_distribution.png",dpi=160); plt.close()

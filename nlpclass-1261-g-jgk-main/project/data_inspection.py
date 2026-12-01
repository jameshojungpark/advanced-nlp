import pandas as pd
import preprocessing
from transformers import AutoTokenizer
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("hf://datasets/AmaanP314/youtube-comment-sentiment/youtube-comments-sentiment.csv")
df = preprocessing.clean_df(df)

print(f"Dataset Dimensions: {df.shape}\n")

print(f"Comment Examples: {df[["CommentText", "Sentiment"]].head()}\n")

print(f"Number of Missing Values: \n{df.isnull().sum()}\n")

print(f"Number of Duplicate Comments: {df["CommentText"].duplicated().sum()}\n")

print(f"Number of Duplicate Comments + Sentiment: {df.duplicated(subset=["CommentText", "Sentiment"]).sum()}\n")

print(f"Distribution of Sentiment Labels: {df["Sentiment"].value_counts()}\n")

df["CommentLength"] = df["CommentText"].astype(str).apply(len)
print(f"Some Stats: \n{df["CommentLength"].describe()}")

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

# calculate token lengths
token_lengths = df["CleanComment"].apply(
    lambda x: len(tokenizer.encode(
        x,
        add_special_tokens=True,
        truncation=False
    ))
)

# calculate percentiles
print("Token Lengths")
print("50th percentile:", np.percentile(token_lengths, 50))
print("75th percentile:", np.percentile(token_lengths, 75))
print("90th percentile:", np.percentile(token_lengths, 90))
print("95th percentile:", np.percentile(token_lengths, 95))
print("99th percentile:", np.percentile(token_lengths, 99))

# percentage of comments exceeding different token limits
for limit in [64, 128, 256, 512]:
    percentage = (token_lengths > limit).mean() * 100
    print(f"Exceeding {limit} tokens: {percentage:.2f}%")

df["CleanCommentLen"] = df["CleanComment"].str.len()

longest_comments = df.nlargest(
    10, "CleanCommentLen"
)

print(f"\n10 Longest Comments")
for comment in longest_comments["CleanComment"]:
    print(comment[:500])
    print("-" * 50)

plt.figure(figsize=(10, 5))

plt.hist(
    df["CleanCommentLen"],
    bins=200
)

plt.xlim(0, 1000)

plt.xlabel("Comment Length (Characters)")
plt.ylabel("Number of Comments")
plt.title("Distribution of YouTube Comment Lengths")

plt.show()
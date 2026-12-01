import pandas as pd
import re
import html
from sklearn.model_selection import train_test_split

label_mapping = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

def clean_comment(text):
    '''
    cleans text by replacing URLs, user mentions, and normalizing whitespace
    '''

    text = html.unescape(str(text))

    # replace URLs with [URL]
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)

    # replace user mentions with @USER
    text = re.sub(r"@\w+", "@USER", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_df(df, remove_dup=True):
    '''
    cleans data and encodes labels

    Parameters
    ----------
    remove_dup: set True to remove duplicate comment/sentiment pairs

    Returns
    -------
    df with new columns "CleanComment", "Label" and without duplicates
    '''

    # drop duplicates where the comment text and sentiment are the same
    if (remove_dup):
        df = df.drop_duplicates(subset=["CommentText", "Sentiment"])

    # clean each comment
    df["CleanComment"] = df["CommentText"].apply(clean_comment)

    # encode sentiment labels
    df["Label"] = df["Sentiment"].map(label_mapping)

    return df


def split_data(df, train_split=0.8, test_split=0.1, seed=10):
    '''
    splits data into training, validation, test sets

    Returns
    -------
    (train_df, val_df, test_df)
    '''

    # seperate training data 
    train_df, temp_df = train_test_split(
        df,
        test_size = 1 - train_split,
        random_state = seed,
        stratify = df["Label"] # split sentiment values equally
    )

    # split remaining data into validation and test
    val_df, test_df = train_test_split(
        temp_df,
        test_size = test_split / (1 - train_split),
        random_state= seed,
        stratify = temp_df["Label"]
    )

    return train_df, val_df, test_df


df = pd.read_csv("hf://datasets/AmaanP314/youtube-comment-sentiment/youtube-comments-sentiment.csv")

df = clean_df(df)

train_df, val_df, test_df = split_data(df)



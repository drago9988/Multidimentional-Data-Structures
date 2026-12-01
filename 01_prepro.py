import re
import time
import pandas as pd

try:
    from nltk.stem import SnowballStemmer
    _stemmer = SnowballStemmer("english")
except ImportError:
    _stemmer = None


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only the necessary columns
    cols_needed = [
        "Id",
        "Score",
        "Time",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
        "Text",
    ]
    df = df[cols_needed].copy()
    print("DataFrame after keeping necessary columns:")
    print(f"{len(df)} rows")

    # Drop null values and duplicates
    df.dropna(subset=cols_needed, inplace=True)
    l = len(df)
    print(f"DataFrame after dropping null columns: {l}")
    df.drop_duplicates(subset=["Id"], keep="first", inplace=True)  # Check for duplicate Id, keep first
    print(f"Duplicates removed (Id): {l - len(df)}")

    l = len(df)
    df.drop_duplicates(subset=["Time", "Score", "Text"], keep="first", inplace=True)
    print(f"Duplicates removed (Time, Score, Text): {l - len(df)}")
    print(f"Remaining duplicate raw Text reviews (different Time/Score): {df.duplicated(subset=['Text']).sum()}")
    print("DataFrame after dropping null columns and duplicates:")
    print(f"{len(df)} rows")

    # Invalid helpfulness if HelpfulnessNumerator > HelpfulnessDenominator
    invalid_help = df["HelpfulnessNumerator"] > df["HelpfulnessDenominator"]
    if invalid_help.sum() > 0:
        df = df[~invalid_help].copy()
        print(f"Invalid helpfulness entries removed: {invalid_help.sum()}")

    return df


def create_numeric(df: pd.DataFrame) -> pd.DataFrame:
    # Set type of cols as int64
    int_cols = ["Id", "Score", "Time", "HelpfulnessNumerator", "HelpfulnessDenominator"]
    df = df[int_cols].copy()
    for col in int_cols:
        df[col] = df[col].astype("int64")

    return df


def clean_text(text: str, html_re, non_alnum_re, multi_space_re, stem_cache: dict[str, str] | None = None) -> str:
    # Lowercase and strip HTML tags, punctuation, and extra whitespace
    text = str(text).lower()
    text = html_re.sub(" ", text)
    text = non_alnum_re.sub(" ", text)
    text = multi_space_re.sub(" ", text).strip()

    # Apply cached Snowball stemming if available (e.g., playing, played -> play)
    if _stemmer is not None and text:
        if stem_cache is not None:
            tokens = [
                stem_cache[w] if w in stem_cache else stem_cache.setdefault(w, _stemmer.stem(w))
                for w in text.split()
            ]
        else:
            tokens = [_stemmer.stem(w) for w in text.split()]
        return " ".join(tokens)

    return text


def create_text(df: pd.DataFrame, use_stemming: bool = True) -> pd.DataFrame:
    cols_needed = ["Id", "Text"]
    df = df[cols_needed].copy()

    html_re = re.compile(r"<[^>]+>")              # Remove HTML tags
    non_alnum_re = re.compile(r"[^a-z0-9\s]+")    # Remove non-alphanumeric characters
    multi_space_re = re.compile(r"\s+")           # Replace multiple spaces with a single space

    stem_cache: dict[str, str] | None = {} if (use_stemming and _stemmer is not None) else None
    if use_stemming and _stemmer is None:
        print("Warning: nltk not installed; proceeding without stemming (pip install nltk to enable).")

    df["Text"] = df["Text"].apply(
        lambda t: clean_text(t, html_re, non_alnum_re, multi_space_re, stem_cache)
    )

    dup_cleaned_text = df.duplicated(subset=["Text"]).sum()
    print(f"Duplicate cleaned/stemmed Text reviews: {dup_cleaned_text}")

    return df


if __name__ == "__main__":
    # Filenames
    inputfile = "Reviews.csv"
    numeric_output = "numeric_reviews.csv"
    text_output = "text_reviews.csv"

    # Load .csv to df
    df = pd.read_csv(inputfile)
    print("DataFrame before cleaning:")
    before_rows = len(df)
    print(f"{before_rows} rows")

    # Cleaning process
    timer_start = time.time()
    df = clean_df(df)
    timer_end = time.time()
    print("DataFrame after cleaning:")
    after_rows = len(df)
    print(f"{after_rows} rows")
    print(f"Time taken to clean the DataFrame: {timer_end - timer_start:.2f} seconds")

    # Numeric dataset creation
    timer_start = time.time()
    numeric_df = create_numeric(df)
    timer_end = time.time()
    print(f"Time taken to create numeric dataset: {timer_end - timer_start:.2f} seconds")

    # Text dataset creation
    timer_start = time.time()
    text_df = create_text(df, use_stemming=True)
    timer_end = time.time()
    print(f"Time taken to create text dataset: {timer_end - timer_start:.2f} seconds")

    # Save outputs
    numeric_df.to_csv(numeric_output, index=False)
    text_df.to_csv(text_output, index=False)
    print(f"Saved {numeric_output} and {text_output} successfully.")
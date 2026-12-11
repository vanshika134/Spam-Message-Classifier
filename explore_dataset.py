import pandas as pd

# Load the SMS Spam Collection dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Display basic information
print("Dataset Shape:", df.shape)

print("\nFirst 5 Messages:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Messages:", df.duplicated().sum())

print("\nLabel Distribution:")
print(df["label"].value_counts())


from preprocessing import clean_text

# Remove duplicate records
df = df.drop_duplicates().copy()

# Clean messages
df["clean_message"] = df["message"].apply(clean_text)

# Save processed dataset
df.to_csv("dataset/processed_spam.csv", index=False)

print("\nProcessed dataset saved successfully!")
print(df[["label", "message", "clean_message"]].head())

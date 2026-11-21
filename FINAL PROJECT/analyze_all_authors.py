'''
Generalized script to 'extract_sample_text.py' but labels the entire month of data for Depressed and Non-Depressed users
rather than a single sample of data. (Done to allow for the creation of multiple seeds without repeat work)
'''
import re
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_DIR = '/home/rh614/PythonRepos/Assignments/Assigments/FINAL PROJECT/'
OUT_DIR = PROJECT_DIR + 'processed/'

MIN_WORDS = 200
DEPRESSED_PERCENTILE = 95
AUG_1_2011 = 1_312_156_800 #seconds in UNIX (UNIX= "number of non-leap seconds that have elapsed since 00:00:00 UTC on 1 January 1970")
CHUNK = 500_000

WHO_DEPRESSION_WORDS = {
    'depressed mood':      ['depressed', 'depression', 'hopeless', 'miserable', 'feel empty', 'so sad',
                            'feel sad', 'feeling sad', 'crying', 'cried myself'],
    'loss of interest':    ['lost interest', 'no interest in', "don't enjoy", "can't enjoy", 'nothing matters',
                            'no motivation', 'numb'],
    'low energy':          ['exhausted', 'no energy', 'tired all the time', 'always tired', 'drained', 'fatigue'],
    'poor concentration':  ["can't concentrate", "can't focus", "can't think straight"],
    'low self-worth':      ['worthless', 'hate myself', "i'm a failure", "i'm useless", "i'm a burden", 'self loathing'],
    'guilt':               ['guilty', 'my fault', 'ashamed'],
    'hopelessness':        ['no future', 'give up', "what's the point", 'no reason to live'],
    'self-harm / suicide': ['suicide', 'suicidal', 'kill myself', 'want to die', 'end it all', 'self harm',
                            'cutting myself'],
    'sleep problems':      ['insomnia', "can't sleep", 'sleep all day'],
    'appetite changes':    ['no appetite', 'lost my appetite', 'stopped eating'],
}
def phrase_to_regex(phrase):
    pattern = re.escape(phrase)
    pattern = pattern.replace("'", "'?")      # apostrophe optional
    pattern = pattern.replace("\\ ", "[\\s-]")  # space or hyphen
    return pattern
all_phrases = [p for phrases in WHO_DEPRESSION_WORDS.values() for p in phrases]
DEPRESSION_REGEX = r"\b(?:" + "|".join(phrase_to_regex(p) for p in all_phrases) + r")\b"

reddit_text = pd.read_pickle(OUT_DIR + 'reddit_text.pkl')

#--- Count words and hits in chunks, keeping only small columns
pieces = []
for start in tqdm(range(0, len(reddit_text), CHUNK)):#For loop through all lines of reddit text (1 chunk(500K lines) at a time)
    chunk = reddit_text.iloc[start:start + CHUNK]
    pieces.append(pd.DataFrame({
        'author': chunk['author'].values,
        'week': (chunk['created_utc'].values - AUG_1_2011) // (7 * 24 * 3600),
        'n_words': chunk['text'].str.count(r'\S+').values,
        'n_hits': chunk['text'].str.count(DEPRESSION_REGEX, flags=re.IGNORECASE).values,
    }))
del reddit_text
counts = pd.concat(pieces)

#--- Per author per week, and per author
author_weeks = counts.groupby(['author', 'week'])[['n_words', 'n_hits']].sum().reset_index()
author_labels = author_weeks.groupby('author')[['n_words', 'n_hits']].sum()
author_labels['rate'] = 1000 * author_labels['n_hits'] / author_labels['n_words'].clip(lower=1)

#--- Leveraging a single threshold for the whole month (so every sample uses the same label)
enough_text = author_labels['n_words'] >= MIN_WORDS
threshold = np.percentile(author_labels.loc[enough_text, 'rate'], DEPRESSED_PERCENTILE)
author_labels['depressed'] = None
author_labels.loc[enough_text, 'depressed'] = author_labels.loc[enough_text, 'rate'] >= threshold
print(f"Threshold: {threshold:.2f} per 1,000 words; Depressed: {(author_labels['depressed'] == True).sum():,}")

author_labels.to_pickle(OUT_DIR + 'author_labels_all.pkl')
author_weeks.to_pickle(OUT_DIR + 'author_weeks_all.pkl')
# Second, independent depression label: TF-IDF + logistic regression trained on the Reddit depression /
# non-depression texts in Data_Collector/ (Pirina & Coltekin data), then used to score our sampled authors.
# Compared against the lexicon labels from extract_sample_text.py as a sensitivity / agreement check.
# Run after extract_sample_text.py.
#
# Saves: processed/G_labeled_lr.pkl  (G.pkl with fixed-threshold LR 'depressed' / 'depression_rate' node attributes)
#        processed/author_lr_scores.pkl  (author, lr_score = mean P(depression) over the author's text chunks,
#                                         lr_depressed = top 5% of lr_score)
import os
import pickle
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve

PROJECT_DIR = '/home/rh614/PythonRepos/Assignments/Assigments/FINAL PROJECT/'
DATA_DIR = PROJECT_DIR + 'Data_Collector/'
OUT_DIR = PROJECT_DIR + 'processed/'

CHUNK_WORDS = 250      # training texts are ~200-300 words, so score each author in chunks of about that size
MAX_CHUNKS = 20        # cap per author (keeps scoring fast)
MIN_WORDS = 200        # same as extract_sample_text.py
DEPRESSED_PERCENTILE = 95
FALSE_POSITIVE_RATE = 0.01  # supplement: a chunk is "depressive" if it scores above what only this share of non-depression texts reach
MIN_CHUNK_WORDS = 100   # supplement: ignore tiny leftover chunks at the end of an author's text
MIN_CHUNKS = 1          # supplement: authors need at least this many chunks (raise it to ignore very short authors)
LABEL_FRACTION = 0.25  # supplement: the fraction used to build G_labeled_lr.pkl (one of FRACTIONS below)
FRACTIONS = (0.10, 0.25, 0.50)  # supplement: author is depressed if at least this share of their chunks is depressive


def read_folder(folder):
    texts = []
    for name in sorted(os.listdir(folder)):
        with open(folder + name, 'rb') as f:
            texts.append(f.read().decode('utf-8', errors='replace'))
    return texts

#--- Training data: 1 = depression, 0 = non-depression (note: the original script uses the opposite coding)
dep_texts = read_folder(DATA_DIR + 'reddit_depression/')
non_texts = read_folder(DATA_DIR + 'reddit_non_depression/')
train_texts = dep_texts + non_texts
y = np.array([1] * len(dep_texts) + [0] * len(non_texts))
print("Training texts:", len(dep_texts), "depression,", len(non_texts), "non-depression")

#--- Model, with a cross-validated check of how well it separates the two classes
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words='english')
X = tfidf.fit_transform(train_texts)
model = LogisticRegression(class_weight='balanced', max_iter=1000)
cv_prob = cross_val_predict(model, X, y, cv=5, method='predict_proba')[:, 1]
print(f"5-fold CV on training data: AUC={roc_auc_score(y, cv_prob):.3f}, F1={f1_score(y, cv_prob > 0.5):.3f}")
model.fit(X, y)

# Most predictive words, to see what the model learned (e.g. topic words vs. depression words)
words = tfidf.get_feature_names_out()
order = np.argsort(model.coef_[0])
print("Top depression words:", list(words[order[-25:]][::-1]))
print("Top non-depression words:", list(words[order[:25]]))

#--- Score our authors: split each author's text into ~250-word chunks, average the chunk probabilities
G = pickle.load(open(OUT_DIR + 'G.pkl', 'rb'))
reddit_text = pd.read_pickle(OUT_DIR + 'reddit_text.pkl')
text = reddit_text[reddit_text['author'].isin(set(G.nodes()))]
del reddit_text
docs = text.groupby('author')['text'].apply(' '.join)

chunks, chunk_author = [], []
for author, doc in docs.items():
    w = doc.split()
    for i in range(0, min(len(w), CHUNK_WORDS * MAX_CHUNKS), CHUNK_WORDS):
        chunks.append(' '.join(w[i:i + CHUNK_WORDS]))
        chunk_author.append(author)
chunk_prob = model.predict_proba(tfidf.transform(chunks))[:, 1]
lr = pd.Series(chunk_prob).groupby(chunk_author).mean().rename('lr_score').reset_index()
lr = lr.rename(columns={'index': 'author'})
lr.columns = ['author', 'lr_score']

#--- Label the top 5% (among authors with enough text, like the lexicon labels)
labels = pd.read_pickle(OUT_DIR + 'author_labels.pkl')
both = labels.merge(lr, on='author')
both = both[both['n_words'] >= MIN_WORDS].copy()
threshold = np.percentile(both['lr_score'], DEPRESSED_PERCENTILE)
both['lr_depressed'] = both['lr_score'] >= threshold
both['depressed'] = both['depressed'].astype(bool)
lr = lr.merge(both[['author', 'lr_depressed']], on='author', how='left')
lr.to_pickle(OUT_DIR + 'author_lr_scores.pkl')

#--- How well do the two labels agree?
a, b = both['depressed'], both['lr_depressed']
print(f"\nAuthors compared: {len(both)}  (lexicon depressed: {a.sum()}, LR depressed: {b.sum()})")
print(f"Spearman correlation, lexicon rate vs LR score: {spearmanr(both['rate'], both['lr_score'])[0]:.3f}")
print(f"AUC of LR score for predicting the lexicon label: {roc_auc_score(a, both['lr_score']):.3f}")
print(f"Both flag: {(a & b).sum()} | Jaccard overlap: {(a & b).sum() / (a | b).sum():.3f} "
      f"| (chance overlap would be about {a.mean() * b.sum():.0f} authors)")


#=========================================================================================================
# Fixed-threshold label (no forced top 5%)
# A chunk is "depressive" if its probability is above a cutoff chosen on the TRAINING data (the lowest cutoff
# where cross-validated precision for depression reaches CHUNK_PRECISION). An author is labelled depressed if
# at least X% of their chunks are depressive. The number of authors that pass is a result, not a setting.
#=========================================================================================================
# Cutoff by specificity (does not depend on how common depression is): only FALSE_POSITIVE_RATE of the
# non-depression training texts (cross-validated scores) score above it.
CHUNK_CUTOFF = np.percentile(cv_prob[y == 0], 100 * (1 - FALSE_POSITIVE_RATE))
print(f"\n--- Fixed-threshold supplement ---")
print(f"Chunk cutoff P(depression) >= {CHUNK_CUTOFF:.3f} (only {FALSE_POSITIVE_RATE:.0%} of non-depression training texts exceed it)")

chunk_df = pd.DataFrame({'author': chunk_author, 'prob': chunk_prob, 'n_words': [len(c.split()) for c in chunks]})
chunk_df = chunk_df[chunk_df['n_words'] >= MIN_CHUNK_WORDS]
chunk_df['flagged'] = chunk_df['prob'] >= CHUNK_CUTOFF
frac = chunk_df.groupby('author')['flagged'].agg(n_chunks='size', frac_flagged='mean').reset_index()

# Same pool as the comparison above: authors with enough text AND enough chunks
pool = both[['author', 'depressed']].merge(frac, on='author')
pool = pool[pool['n_chunks'] >= MIN_CHUNKS]
print(f"Authors in pool: {len(pool)}  (share of chunks flagged overall: {chunk_df['flagged'].mean():.1%})")
for f in FRACTIONS:
    flag = pool['frac_flagged'] >= f
    n_both = (flag & pool['depressed']).sum()
    chance = pool['depressed'].mean() * flag.sum()
    print(f">= {f:.0%} of chunks depressive: {flag.sum()} authors ({flag.mean():.1%}); "
          f"also lexicon-depressed: {n_both} (chance ~{chance:.0f})")

lr = lr.merge(frac, on='author', how='left')

#--- Build G_labeled_lr.pkl: same graph as G_labeled.pkl, but labels come from the fixed-threshold LR rule
# Author is depressed if at least LABEL_FRACTION of their chunks are depressive. Authors outside the pool
# (too little text) get None, just like in extract_sample_text.py.
lr['lr_fixed_depressed'] = (lr['frac_flagged'] >= LABEL_FRACTION).astype(object)
lr.loc[~lr['author'].isin(pool['author']), 'lr_fixed_depressed'] = None
lr.to_pickle(OUT_DIR + 'author_lr_scores.pkl')   # now also has n_chunks, frac_flagged, lr_fixed_depressed

author_labels = lr.set_index('author')
depressed_dict = author_labels['lr_fixed_depressed'].to_dict()
rate_dict = author_labels['frac_flagged'].to_dict()
depressed_dict = {author: depressed_dict.get(author) for author in G.nodes()}
rate_dict = {author: rate_dict.get(author) for author in G.nodes()}

nx.set_node_attributes(G, depressed_dict, 'depressed')
nx.set_node_attributes(G, rate_dict, 'depression_rate')   # here: share of the author's chunks flagged

depressed_nodes = [n for n, d in G.nodes(data='depressed') if d == True]
not_depressed_nodes = [n for n, d in G.nodes(data='depressed') if d == False]
print("Depressed nodes:", len(depressed_nodes), "| Not depressed nodes:", len(not_depressed_nodes))

pickle.dump(G, open(OUT_DIR + 'G_labeled_lr.pkl', 'wb'))

import pickle
import random
import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

PROJECT_DIR = '/home/rh614/PythonRepos/Assignments/Assigments/FINAL PROJECT/'
OUT_DIR = PROJECT_DIR + 'processed/'

N_SEEDS = 400                      # authors per snowball (same as sample_graph.py)
N_WAVES = 1
SEED_LIST = [123] + list(range(100))   # 123 current sample, vs. 100 other samples
AUG_1_2011 = 1312156800 
NOT_PEOPLE = {'[deleted]', 'AutoModerator', 'original-finder'}

reply_edges = pickle.load(open(OUT_DIR + 'reply_edges.pkl', 'rb'))
author_subreddits = pickle.load(open(OUT_DIR + 'author_subreddits.pkl', 'rb'))
author_labels = pd.read_pickle(OUT_DIR + 'author_labels_all.pkl')
depressed_of = author_labels['depressed'].to_dict()      # True / False / None
rate_of = author_labels['rate'].to_dict()


def is_bot_or_deleted(author):
    return author in NOT_PEOPLE or author.lower().endswith('bot')


def build_neighbours(cutoff=None):
    """dict{author : set of reply partners}. cutoff = only use replies before this unix time."""
    neighbours = defaultdict(set)
    for replier, parent_author, created_utc, subreddit in tqdm(reply_edges, desc="neighbours"):
        if cutoff is not None and created_utc >= cutoff:
            continue
        if replier == parent_author or is_bot_or_deleted(replier) or is_bot_or_deleted(parent_author):
            continue
        neighbours[replier].add(parent_author)
        neighbours[parent_author].add(replier)
    return neighbours


people = sorted(a for a in author_subreddits if not is_bot_or_deleted(a))


def sample_once(seed, neighbours):
    """Snowball Sample, lookup from the neighbour sets."""
    seeds = random.Random(seed).sample(people, N_SEEDS)
    sampled = set(seeds)
    frontier = set(seeds)
    for wave in range(N_WAVES):
        new_people = set()
        for a in frontier:
            new_people |= neighbours.get(a, set())
        new_people -= sampled
        sampled |= new_people
        frontier = new_people

    # induced graph: every tie between sampled authors
    G = nx.Graph()
    G.add_nodes_from(sampled)
    for a in sampled:
        for b in neighbours.get(a, ()):
            if b in sampled and a < b:
                G.add_edge(a, b)

    labels = {a: depressed_of.get(a) for a in sampled}
    n_labelled = sum(1 for v in labels.values() if v is not None)
    n_depressed = sum(1 for v in labels.values() if v is True)
    deg = dict(G.degree())
    gcc = max(nx.connected_components(G), key=len)
    dep_deg = [deg[a] for a in sampled if labels[a] is True]
    non_deg = [deg[a] for a in sampled if labels[a] is False]
    return {
        'seed': seed, 
        'N': G.number_of_nodes(), 'L': G.number_of_edges(),
        'avg_degree': np.mean(list(deg.values())),
        'seed_avg_degree': np.mean([deg[a] for a in seeds]),   # unbiased degree estimate
        'largest_component': len(gcc) / G.number_of_nodes(),
        'avg_clustering': nx.average_clustering(G),
        'n_labelled': n_labelled, 'n_depressed': n_depressed,
        'share_depressed': n_depressed / max(n_labelled, 1),
        'mean_rate': np.mean([rate_of[a] for a in sampled if a in rate_of]),
        'median_deg_depressed': np.median(dep_deg) if dep_deg else np.nan,
        'median_deg_non': np.median(non_deg) if non_deg else np.nan,
    }


#--- How much do results vary with the seed?
neighbours = build_neighbours()#Creating a dictionary of author to all their repliers
results = pd.DataFrame([sample_once(s, neighbours) for s in tqdm(SEED_LIST, desc="seeds")])#Compiling samples per SEED in SEED_LIST
results.to_csv(OUT_DIR + 'multi_seed_results.csv', index=False)

mine = results[results['seed'] == 123].iloc[0]#Original Seed
others = results[results['seed'] != 123]#All other seeds
print(others.drop(columns='seed').describe().T[['mean', 'std', 'min', '50%', 'max']])#Descriptive Statistics for all other seeds

#Comparing SEED 123 (original seed) against all other seeds
print("\nWhere seed 123 sits (percentile among the other seeds):")
for col in ['N', 'L', 'avg_degree', 'avg_clustering', 'n_depressed', 'share_depressed']:
    print(f"  {col:<16} {mine[col]:>10.3f}   {(others[col] < mine[col]).mean() * 100:.0f}th percentile")
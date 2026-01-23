import pandas as pd
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def content_based_recommendation(data, item_name, top_n=10):
    if item_name not in data['Name'].values:
        print(f"item '{item_name}' not found in the data.")
        return pd.DataFrame()

    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix_content = tfidf_vectorizer.fit_transform(data['Tags'])
    cosine_similarity_content = cosine_similarity(tfidf_matrix_content, tfidf_matrix_content)

    item_index = data[data['Name'] == item_name].index[0]

    similar_items = list(enumerate(cosine_similarity_content[item_index]))
    similar_prod = sorted(similar_items, key=lambda x: x[1], reverse=True)

    # 🔴 skip the first item (same product) and take only top_n
    top_similar_prod = similar_prod[1:top_n + 1]

    recommended_items_indices = [x[0] for x in top_similar_prod]

    recommended_item_details = data.iloc[recommended_items_indices][
        ['Name', 'ReviewCount', 'Brand', 'ImageURL', 'Rating']
    ]

    return recommended_item_details


# Test
if __name__ == "__main__":
    from preprocess_data import process_data

    raw_data = pd.read_csv("clean_data.csv")
    data = process_data(raw_data)

    item_name = "Pure Gold Bitter Orange Essential Oil, 100% Natural & Undiluted, 60ml"
    result = content_based_recommendation(data, item_name, top_n=5)
    print(result)

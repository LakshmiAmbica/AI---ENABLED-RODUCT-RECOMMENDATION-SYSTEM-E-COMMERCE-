import streamlit as st
import pandas as pd
import random
from preprocess_data import process_data
from rating_based_recommendation import get_top_rated_items
from content_based_filtering import content_based_recommendation
from collaborative_based_filtering import collaborative_filtering_recommendations
from hybrid_approach import hybrid_recommendation_filtering

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Product Recommendation System",
    page_icon="🛍️",
    layout="wide"
)

# ---------------- STREAMLIT THEME (ENSURE LIGHT MODE) ----------------
st.markdown("""
<style>
/* App background */
[data-testid="stAppViewContainer"] {
    background-color: #f5f5f5 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    color: #000000 !important;
    padding: 15px;
    border-radius: 15px;
}

/* Inputs (selectbox, text_input) */
.stSelectbox, .stTextInput {
    background-color: #fff8f0 !important;
    color: #000000 !important;
    border-radius: 10px !important;
    border: 2px solid #ff6600 !important;
    padding: 6px 10px !important;
}
.stSelectbox:hover, .stTextInput:hover {
    border-color: #ff3300 !important;
    box-shadow: 0 0 12px rgba(255,102,0,0.5) !important;
}

/* Product image box */
.image-box {
    height: 260px; width: 100%;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; border-radius: 15px;
    background-color: #ffffff; margin-bottom: 12px;
    transition: transform 0.3s ease, box-shadow 0.3s ease, border 0.3s ease;
    border: 2px solid transparent;
}
.image-box:hover {
    transform: scale(1.05);
    box-shadow: 0 12px 25px rgba(255,102,0,0.7);
    border: 2px solid #ff6600;
    background-color: #fff3e6;
}
.image-box img {
    max-height: 100%;
    max-width: 100%;
    object-fit: contain;
}

/* Expander */
.stExpanderHeader, .stExpander {
    background-color: #ffffff !important;
    color: #000000 !important;
}
.stExpanderContent {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background-color: #888; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background-color: #555; }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    raw = pd.read_csv("clean_data.csv")
    return process_data(raw)

data = load_data()

# ---------------- HEADER ----------------
st.title("🛍️ AI Product Recommendation System")
st.caption("Internship Project | Rule-Based Recommendation Flow")

# ---------------- SESSION STATE ----------------
if "prev_user_id" not in st.session_state:
    st.session_state.prev_user_id = 0
if "product_name" not in st.session_state:
    st.session_state.product_name = ""

# ---------------- USER INPUTS ----------------
st.sidebar.header("👤 User Inputs")
user_id = st.sidebar.selectbox(
    "Select User ID (0 = New User)",
    sorted([0] + list(data["ID"].unique())),
    index=0,
    key="user_id"
)

if user_id != st.session_state.prev_user_id:
    st.session_state.product_name = ""
    st.session_state.prev_user_id = user_id

product_name = st.sidebar.text_input(
    "🔎 Search Product (Optional)",
    value=st.session_state.product_name,
    key="product_name"
)

# ---------------- HELPER FUNCTIONS ----------------
def clean_value(val, default="N/A"):
    if pd.isna(val) or val == "nan":
        return default
    return str(val)

def generate_description(name, category):
    """Generate readable description if original is missing or messy."""
    if not category or str(category).lower() == "nan":
        category = "general use"
    return f"The {name} is a high-quality {category} product designed for excellent performance, suitable for daily use."

def clean_description(desc, name, category):
    """Clean messy description text."""
    if pd.isna(desc) or len(desc) < 5 or ',' in desc:
        # messy tokenized data -> generate clean description
        return generate_description(name, category)
    return str(desc)

def keyword_search(data, search_term, top_n=20):
    search_term = search_term.lower().strip()
    exact_matches = data[data['Name'].fillna('').str.lower() == search_term]
    partial_matches = data[
        data['Name'].fillna('').str.lower().str.contains(search_term) & 
        ~data.index.isin(exact_matches.index)
    ]
    if 'Category' in data.columns:
        category_matches = data[
            data['Category'].fillna('').str.lower().str.contains(search_term) & 
            ~data.index.isin(exact_matches.index) & 
            ~data.index.isin(partial_matches.index)
        ]
    else:
        category_matches = pd.DataFrame()
    remaining_matches = pd.concat([partial_matches, category_matches])
    remaining_matches = remaining_matches.copy()
    remaining_matches['Rating'] = pd.to_numeric(remaining_matches.get('Rating', 0), errors='coerce').fillna(0)
    remaining_matches['ReviewCount'] = pd.to_numeric(remaining_matches.get('ReviewCount', 0), errors='coerce').fillna(0)
    remaining_matches = remaining_matches.sort_values(['Rating', 'ReviewCount'], ascending=[False, False])
    
    total_needed = top_n - len(exact_matches) - len(remaining_matches)
    if total_needed > 0:
        remaining = data[~data.index.isin(exact_matches.index) & ~data.index.isin(remaining_matches.index)]
        if not remaining.empty:
            random_fill = remaining.sample(min(total_needed, len(remaining)))
            remaining_matches = pd.concat([remaining_matches, random_fill])
    
    final_results = pd.concat([exact_matches, remaining_matches])
    return final_results.head(top_n)

def show_products(results, top_n=20):
    import math
    results = results.head(top_n)
    n_cols = 4
    n_rows = math.ceil(len(results) / n_cols)
    for row in range(n_rows):
        cols = st.columns(n_cols)
        for i in range(n_cols):
            idx = row * n_cols + i
            if idx >= len(results):
                break
            product = results.iloc[idx]
            with cols[i]:
                img_url = product.get("ImageURL")
                if isinstance(img_url, str) and img_url.startswith("http"):
                    st.markdown(f'<div class="image-box"><img src="{img_url}"></div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="image-box"><img src="https://via.placeholder.com/300"></div>', unsafe_allow_html=True)

                # Clean values
                name = clean_value(product.get("Name"))
                brand = clean_value(product.get("Brand"))
                category = clean_value(product.get("Category"))
                rating = clean_value(product.get("Rating"))
                review_count = clean_value(product.get("ReviewCount"))
                description = clean_description(product.get("Description"), name, category)

                display_name = name[:55] + "..." if len(name) > 55 else name
                st.write(f"**{display_name}**")
                st.write(f"Brand: {brand}")
                st.write(f"⭐ Rating: {rating} | Reviews: {review_count}")
                
                with st.expander("View Details", expanded=False):
                    st.write(f"**Name:** {name}")
                    st.write(f"**Brand:** {brand}")
                    st.write(f"**Category:** {category}")
                    st.write(f"**Rating:** {rating}")
                    st.write(f"**Reviews:** {review_count}")
                    st.write(f"**Description / Purpose:** {description}")

# ---------------- RULE ENGINE ----------------
st.subheader("📌 Recommendations")

if product_name.strip() != "":
    results = keyword_search(data, product_name, top_n=20)
    if results.empty:
        st.info(f"😅 Oops… we couldn’t find '{product_name}', here are some other popular picks!")
        show_products(data.sample(20))
    else:
        st.success(f"🔎 You searched for '{product_name}' – here’s what we found for you!")
        show_products(results, top_n=20)
elif user_id == 0:
    st.success("👋 Welcome! Check out our top-rated products curated just for you!")
    results = get_top_rated_items(data, top_n=20)
    show_products(results, top_n=20)
else:
    st.success("🎉 Hey there! We picked these products based on your taste ❤️")
    results = hybrid_recommendation_filtering(data, item_name=None, target_user_id=user_id, top_n=20)
    if results.empty:
        st.info("Hmm… no personalized recommendations found, but here are some top picks!")
        show_products(get_top_rated_items(data, top_n=20), top_n=20)
    else:
        show_products(results, top_n=20)

st.markdown("---")
st.caption("💡 Internship Project: E-Commerce | AI Recommendation System")




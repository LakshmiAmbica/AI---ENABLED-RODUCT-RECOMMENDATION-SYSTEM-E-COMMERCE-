import streamlit as st
import pandas as pd
import re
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

# ---------------- CSS STYLING ----------------
st.markdown("""
<style>
body { background-color: #f5f5f5; color: #000000; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
[data-testid="stSidebar"] { background-color: #ffffff; color: #000000; padding: 15px; border-radius: 15px; }
div[data-baseweb="select"], div[role="textbox"] input { border-radius: 10px !important; border: 2px solid #ff6600 !important; background-color: #fff8f0 !important; padding: 8px !important; transition: all 0.3s ease; }
div[data-baseweb="select"]:hover, div[role="textbox"] input:hover { border-color: #ff3300 !important; box-shadow: 0 0 12px rgba(255,102,0,0.5); }
.image-box { height: 260px; width: 100%; display: flex; align-items: center; justify-content: center; overflow: hidden; border-radius: 15px; background-color: #ffffff; margin-bottom: 12px; transition: transform 0.3s ease, box-shadow 0.3s ease, border 0.3s ease; border: 2px solid transparent; }
.image-box:hover { transform: scale(1.05); box-shadow: 0 12px 25px rgba(255,102,0,0.7); border: 2px solid #ff6600; background-color: #fff3e6; }
.image-box img { max-height: 100%; max-width: 100%; object-fit: contain; }
.stExpanderHeader, .stExpander { background-color: #ffffff; color: #000000; }
.stMarkdown p, .stMarkdown div { color: #000000; }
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

# ---------------- SMART KEYWORD SEARCH ----------------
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

# ---------------- DYNAMIC DESCRIPTION ----------------
def generate_description(name, category):
    if not category or str(category).lower() == "nan":
        category = "general use"
    return f"The {name} is a high-quality {category} product designed for excellent performance, perfect for daily use."

# ---------------- DISPLAY PRODUCTS (20 ITEMS) ----------------
def show_products(results):
    cols = st.columns(4)  # 4 x 5 = 20 items
    for i, (_, product) in enumerate(results.head(20).iterrows()):
        with cols[i % 4]:
            img_url = product.get("ImageURL")
            if isinstance(img_url, str) and img_url.startswith("http"):
                st.markdown(f'<div class="image-box"><img src="{img_url}"></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="image-box"><img src="https://via.placeholder.com/300"></div>', unsafe_allow_html=True)

            name = product.get("Name", "Unknown Product")
            display_name = name[:55] + "..." if len(name) > 55 else name
            st.write(f"**{display_name}**")
            st.write(f"Brand: {product.get('Brand', 'N/A')}")
            st.write(f"⭐ Rating: {product.get('Rating', 'N/A')} | Reviews: {product.get('ReviewCount', 'N/A')}")

            with st.expander("View Details"):
                st.write(f"**Name:** {name}")
                st.write(f"**Brand:** {product.get('Brand', 'N/A')}")
                st.write(f"**Category:** {product.get('Category', 'N/A')}")
                st.write(f"**Rating:** {product.get('Rating', 'N/A')}")
                st.write(f"**Reviews:** {product.get('ReviewCount', 'N/A')}")
                description = product.get('Description') or generate_description(name, product.get('Category'))
                st.write(f"**Description:** {description}")

# ---------------- RULE ENGINE ----------------
st.subheader("📌 Recommendations")

if product_name.strip() != "":
    results = keyword_search(data, product_name, top_n=20)
    st.success(f"🔎 You searched for '{product_name}' – showing 20 results")
    show_products(results)

elif user_id == 0:
    st.success("👋 Welcome! Top-rated products for you")
    show_products(get_top_rated_items(data, top_n=20))

else:
    st.success("🎉 Personalized recommendations based on your activity")
    results = hybrid_recommendation_filtering(
        data,
        item_name=None,
        target_user_id=user_id,
        top_n=20
    )
    if results.empty:
        show_products(get_top_rated_items(data, top_n=20))
    else:
        show_products(results)

st.markdown("---")
st.caption("💡 Internship Project: E-Commerce | AI Recommendation System")

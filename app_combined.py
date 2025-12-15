import time
import os, re, json, random
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

CATEGORY_MAP = {
    "tops": "tops",
    "bottoms": "bottoms",
    "outerwear": "outerwear",
    "shoes": "shoes",
    "bags": "bags",
    "sunglasses": "accessories",
    "all-body": "dresses"
}

GENDER_MODEL = r"C:\Users\vrit_\DailyDrip FYP\resnet50_gender_model.h5"
CATEGORY_MODEL = r"C:\Users\vrit_\DailyDrip FYP\resnet50_category_model.h5"

CATEGORY_LABELS = [
    "tops", "bottoms", "outerwear", "shoes",
    "bags", "sunglasses", "all-body"
]

# ============================================================
# OLD CONSTANTS REMOVED — KEEP IMG_DIR + METADATA
# ============================================================
BASE_DIR = r"C:\Users\vrit_\FYP\polyvore_outfits"
IMG_DIR  = os.path.join(BASE_DIR, "images")

METADATA_JSON = r"C:\Users\vrit_\FYP\polyvore_outfits\metadata_with_gender.csv.json"

# ============================================================
# LOAD MODELS (NEW)
# ============================================================
@st.cache_resource
def load_gender_model():
    return load_model(GENDER_MODEL)

@st.cache_resource
def load_category_model():
    return load_model(CATEGORY_MODEL)

@st.cache_resource
def load_metadata():
    if os.path.exists(METADATA_JSON):
        with open(METADATA_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def gender_filter_cache(path):
    # Helps avoid predicting same image multiple times
    try:
        img = Image.open(path).convert("RGB")
        label = predict_gender(img)
        return label
    except:
        return "female"
    # ---------- SIMPLE WHITE-OUTLINE SVG ICONS ----------
JACKET_SVG = """
<svg width="120" height="140" viewBox="0 0 120 140" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <path d="M20 40 L40 20 H80 L100 40 L95 120 H25 Z" />
  <path d="M60 20 V120" />
</svg>
"""

TOPS_SVG = """
<svg width="120" height="140" viewBox="0 0 120 140" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <path d="M20 40 L40 20 L80 20 L100 40 L100 120 L20 120 Z" />
  <path d="M40 20 L40 60" />
  <path d="M80 20 L80 60" />
</svg>
"""

PANTS_SVG = """
<svg width="120" height="140" viewBox="0 0 120 140" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <path d="M30 20 H90 L75 120 H60 L45 60 L30 120 H15 Z" />
</svg>
"""

SHOES_SVG = """
<svg width="140" height="70" viewBox="0 0 140 70" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <path d="M10 40 L50 40 L60 20 L100 20 L110 40 L130 40 L130 55 L10 55 Z" />
</svg>
"""

BAGS_SVG = """
<svg width="120" height="120" viewBox="0 0 120 120" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <path d="M20 45 H100 V110 H20 Z" />
  <path d="M40 45 C40 20 80 20 80 45" />
</svg>
"""

ACCESSORIES_SVG = """
<svg width="120" height="120" viewBox="0 0 120 120" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="60" cy="60" r="35" />
  <circle cx="40" cy="60" r="6" />
  <circle cx="80" cy="60" r="6" />
  <circle cx="60" cy="40" r="6" />
</svg>
"""

# ------------------ LOAD METADATA INTO MEMORY ------------------
METADATA = load_metadata()

# ============================================================
# NEW PREDICT FUNCTIONS
# ============================================================
IMG_SIZE = (224, 224)

def is_feminine_skin_exposed(image_path):
    """
    Detects exposed shoulder/chest skin such as strapless / corset / crop tops.
    Blocks these items for male mode.
    """
    try:
        img = Image.open(image_path).convert("RGB").resize((224, 224))
        arr = np.array(img)

        # Inspect top 25% of the image (likely where chest/shoulder appears)
        top_region = arr[:56, :, :]  # 224 * 0.25

        # Average color of that region
        avg = top_region.mean(axis=(0, 1))
        r, g, b = avg

        # Heuristic: light skin-like tones OR very bright exposure
        if (r > 140 and g > 100 and b < 130) or (r > 170 and g > 150):
            return True

        return False
    except Exception:
        return False



# ============================================================
#   FILTER FUNCTION (ML + RULES) — FULL WORKING VERSION
# ============================================================

def filter_paths_by_gender_new(paths, desired_gender):
    keep = []
    for p in paths:
        try:
            iid = os.path.basename(p).replace(".jpg","").strip()
            info = METADATA.get(iid, {})
            item_gender = info.get("gender","female").lower()
            if item_gender != desired_gender:
                continue
            keep.append(p)
        except:
            continue
    return keep



def preprocess(pil_img):
    pil_img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = img_to_array(pil_img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_gender(pil_img):
    model = load_gender_model()
    arr = preprocess(pil_img)
    prob = model.predict(arr, verbose=0)[0][0]
    return "female" if prob < 0.5 else "male"

def predict_category_new(pil_img):
    model = load_category_model()
    arr = preprocess(pil_img)
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CATEGORY_LABELS[idx]

# ============================================================
# KEEP YOUR EXISTING HELPERS (BODY SHAPE + OUTFIT PICKER)
# ============================================================
def determine_body_shape(bust, waist, hip):
    if abs(bust - hip) <= 0.05 * bust and waist <= 0.75 * bust:
        return "Hourglass"
    if hip > bust * 1.05:
        return "Pear (Triangle)"
    if bust > hip * 1.05:
        return "Inverted Triangle"
    return "Rectangle"

def shape_tips(shape, gender="female"):
    g = gender.lower()
    tips_map = {
        "male": {
            "Rectangle": "Structured jackets and fitted shirts add definition.",
            "Inverted Triangle": "Straight-cut pants and layered shirts balance broad shoulders.",
            "Pear (Triangle)": "Dark bottoms and light shirts balance proportions.",
            "Hourglass": "Tailored shirts and tapered trousers highlight your frame."
        },
        "female": {
            "Hourglass": "Fitted dresses, wrap tops, and high-waist skirts flatter your curves.",
            "Pear (Triangle)": "A-line skirts, wide-leg pants, and structured shoulders balance proportions.",
            "Inverted Triangle": "Flowy skirts, bootcut pants, and V-necks create balance.",
            "Rectangle": "Shift dresses, layered outfits, and belts add definition."
        }
    }
    return tips_map.get(g, {}).get(shape, "")

def infer_occasion_from_text(text):
    t = text.lower()
    if re.search(r"\bcampus|class|lecture|uni|library\b", t):  return "campus"
    if re.search(r"\bhangout|weekend|cafe|movie|date|shopping|party\b", t): return "hanging"
    return None


def pick_by_categories(categories, k=1, gender="female"):
    md = METADATA
    cats = set(categories)

    mapped_real_categories = []
    for real, mapped in CATEGORY_MAP.items():
        if mapped in cats:
            mapped_real_categories.append(real)

    pool = []
    gender = gender.lower()
    female_only = {"dress", "dresses", "skirt", "skirts", "heels", "heel"}

    for iid, info in md.items():
        real_cat = str(info.get("semantic_category", "")).lower()
        if real_cat not in mapped_real_categories:
            continue

        item_gender = str(info.get("gender", "female")).lower()
        if item_gender != gender:
            continue

        fp = info.get("path", "")
        if not fp or not os.path.exists(fp) or os.path.getsize(fp) < 1024:
            continue

        # male restriction: skip skirts / dresses / heels
        if gender == "male" and real_cat in female_only:
            continue

        pool.append(fp)

    if len(pool) < k:
        pool = pool * (k // max(len(pool), 1) + 1)

    random.shuffle(pool)
    return pool[:k]



# ============================================================
# assemble_full_outfit — KEEP ORIGINAL
# ============================================================
def assemble_full_outfit(occasion, shape=None, seed_category=None, gender="female", include_outerwear=True):
    bundle = {}
    gender = gender.lower()

    disallowed = ["dress", "skirt", "heels"] if gender == "male" else []

    go_dress = (gender == "female" and (seed_category == "dresses" or occasion == "hanging"))

    if go_dress and "dress" not in disallowed:
        dress = pick_by_categories(["dresses"], 1, gender)
        if dress: bundle["Dress"] = dress[0]
    else:
        top = pick_by_categories(["tops", "shirts"], 1, gender)
        bottom = pick_by_categories(["bottoms", "pants", "trousers", "skirts"], 1, gender)
        if top: bundle["Top"] = top[0]
        if bottom: bundle["Bottom"] = bottom[0]

    if include_outerwear and occasion == "campus":
        ow = pick_by_categories(["outerwear", "jackets"], 1, gender)
        if ow: bundle["Outerwear"] = ow[0]

    shoes = pick_by_categories(["shoes"], 1, gender)
    if shoes: bundle["Shoes"] = shoes[0]

    bag = pick_by_categories(["bags"], 1, gender)
    if bag: bundle["Bag"] = bag[0]

    acc = pick_by_categories(["accessories"], 1, gender)
    if acc: bundle["Accessory"] = acc[0]

    cleaned = {k: v for k, v in bundle.items() if os.path.exists(v) and os.path.getsize(v) > 1024}
    return cleaned



# ============================================================
# SESSION STATE (UNCHANGED)
# ============================================================
ss = st.session_state
ss.setdefault("shape", None)
ss.setdefault("gender_auto", None)
ss.setdefault("occasion_auto", None)
ss.setdefault("pred_label", None)
ss.setdefault("messages", [])

# ============================================================
# UI LAYOUT — KEEP ALL YOUR TABS EXACTLY
# ============================================================
st.title("✨ DailyDrip – AI Fashion Assistant")

tab1, tab2, tab3 = st.tabs([
    "👤 Body Analyzer",
    "💬 AI Stylist Chat",
    "🎲 Random Outfit Generator"
])

# ========================= TAB 1 ============================
with tab1:
    st.header("👤 Body Analyzer")
    c1, c2, c3 = st.columns(3)
    with c1: bust = st.number_input("Bust (cm)", value=90)
    with c2: waist = st.number_input("Waist (cm)", value=70)
    with c3: hip = st.number_input("Hip (cm)", value=95)

    if st.button("Find My Body Shape"):
        shape = determine_body_shape(bust, waist, hip)
        ss.shape = shape
        st.success(f"Your shape is: **{shape}**")
        st.info(shape_tips(shape))

# ============================================================
#               TAB 2 – AI STYLIST CHAT (FIXED + CLEAN)
# ============================================================
with tab2:

    st.header("💬 DailyDrip Smart Stylist")
    st.caption("Chat with the AI stylist — no crashes, always responds.")


    # ----------------------------------------------------------
    # 2) Chat History
    # ----------------------------------------------------------
    if "messages" not in ss:
        ss.messages = [
            {"role": "assistant",
             "content": "Hi gorgeous 💖 Upload a photo or tell me your vibe — colours, items, aesthetic… or say **build outfit**!"}
        ]

    for m in ss.messages:
        st.chat_message(m["role"]).write(m["content"])

   # ------------------- USER MESSAGE INPUT (SAFE) -------------------
user_msg = st.chat_input("Tell me your outfit mood… 🤍")

if user_msg: # Only run the processing block if a message was submitted
    # user_msg is guaranteed to be text now
    user_msg = user_msg.strip()
    msg = user_msg.lower()

    # Save the message
    st.chat_message("user").write(user_msg)
    ss.messages.append({"role":"user","content":user_msg})


    # ----------------------------------------------------------
    # 4) Smart Understanding (NLP)
    # ----------------------------------------------------------
    # ... (all the logic from section 4, 5, and 6 goes inside here) ...
    item_map = {
        "tops": ["top","shirt","tee","blouse","tank"],
        "bottoms": ["pants","jeans","skirt","shorts","trousers"],
        "outerwear": ["jacket","coat","hoodie","blazer"],
        "dresses": ["dress"],
        "shoes": ["shoe","heels","boot","sneaker"],
        "bags": ["bag","purse","tote"],
        "accessories": ["necklace","earring","bracelet","ring"]
    }
    detected_items = [k for k,v in item_map.items() if any(w in msg for w in v)]

    colours = ["black","white","pink","blue","red","green","yellow","brown","beige","cream","grey"]
    detected_colours = [c for c in colours if c in msg]

    aesthetics = {
        "korean": ["korean","k-style"],
        "streetwear": ["street","oversized","baggy"],
        "soft girl": ["soft girl","kawaii","soft aesthetic"],
        "minimalist": ["minimal","clean","simple"],
        "elegant": ["elegant","formal","classy"]
    }
    detected_vibes = [a for a,keys in aesthetics.items() if any(k in msg for k in keys)]

    wants_outfit = any(k in msg for k in ["build outfit","ootd","style me","full outfit"])

    # ----------------------------------------------------------
    # 5) Response Logic
    # ----------------------------------------------------------
    reply = ""
    rec_images = []

    if wants_outfit:
        reply = "Styling a full outfit for you ✨"

        gender = ss.gender_auto or "female"
        occ = ss.occasion_auto or "hanging"

        outfit = assemble_full_outfit(
            occasion=occ,
            shape=ss.shape,
            seed_category=ss.pred_label,
            gender=gender
        )
        rec_images = list(outfit.values())

    elif detected_items:
        cat = detected_items[0]
        reply = f"Here are some lovely **{cat}** ✨"
        rec_images = pick_by_categories([cat], k=6)

    elif detected_colours:
        col = detected_colours[0]
        reply = f"Serving you the prettiest **{col}** pieces 💗"
        rec_images = pick_by_categories(["tops","bottoms","shoes"], k=6)

    elif detected_vibes:
        vibe = detected_vibes[0]
        reply = f"Curating a **{vibe}** aesthetic look ✨"
        cats = ["tops","bottoms","shoes"]
        rec_images = pick_by_categories(cats, k=6)

    else:
        reply = "Here’s something cute for you 💕"
        rec_images = pick_by_categories(["tops","bottoms","shoes"], k=3)

    # ----------------------------------------------------------
    # 6) Show Response
    # ----------------------------------------------------------
    bot = st.chat_message("assistant")
    bot.write(reply)

    if rec_images:
        cols = bot.columns(3)
        for i, p in enumerate(rec_images):
            with cols[i % 3]:
                st.image(p, use_column_width=True)

    ss.messages.append({"role": "assistant", "content": reply})


# ============================================================
#        TAB 3 – SNAPCHAT STYLE RANDOM OUTFIT GENERATOR
# ============================================================
with tab3:

    # --- SIMPLE LIGHT STYLES (NO BLACK BACKGROUND) ---
    st.markdown(
        """
        <style>
        .dd-box {
            background-color: transparent;
            padding: 0px;
            border-radius: 0px;
        }
        .dd-label {
            text-align: center;
            font-weight: bold;
            color: #333;
            margin-top: 6px;
            margin-bottom: 6px;
        }
        .dd-icon-btn {
            text-align: center;
            padding: 12px;
            background: #fafafa;
            border: 1px solid #ddd;
            border-radius: 15px;
            transition: 0.2s ease;
        }
        .dd-icon-btn:hover {
            background: #f0f0f0;
            border-color: #bbb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="dd-box">', unsafe_allow_html=True)
    st.subheader("🎲 Random Outfit Generator")

    # -------------------------------
    # 1) CHOOSE GENDER (WITH RESET)
    # -------------------------------
    gender = st.radio("Choose gender", ["female", "male"], horizontal=True)

    if "last_gender" not in ss:
        ss.last_gender = gender

    # when gender changes, reset all slots
    if ss.last_gender != gender:
        ss.slots = {}
        ss.last_gender = gender
        st.info(f"Switched to **{gender}** — wardrobe refreshed ✨")

    if "slots" not in ss:
        ss.slots = {}

    # -------------------------------
    # Helper: spin one slot
    # -------------------------------
    def spin(name, cats):
        """
        cats = list of semantic_category names, e.g. ['tops','shirts']
        This:
        1. pulls a big pool of items from those categories
        2. filters by gender using your model
        3. shows a quick 'slot machine' animation
        4. saves the final item into ss.slots[name]
        """
        placeholder = st.empty()

        # grab a pool of items (neutral gender here)
        raw_imgs = pick_by_categories(cats, k=40, gender=gender)

        if not raw_imgs:
            placeholder.write("No items found 😢")
            return

        # filter by gender using your model
        gendered = filter_paths_by_gender_new(raw_imgs, gender)

        if not gendered:
            # fallback: if nothing passes filter, use raw list
            gendered = raw_imgs

        # keep up to 12 for animation
        imgs = gendered[:12]

        # slot animation
        for im in imgs:
            placeholder.image(im, use_container_width=True)
            time.sleep(0.07)

        # final choice
        final_img = imgs[-1]
        ss.slots[name] = final_img
        placeholder.image(final_img, use_container_width=True)

    # -------------------------------
    # 2×3 GRID LAYOUT
    # -------------------------------
    row1 = st.columns(3)
    row2 = st.columns(3)

    # ---------- ROW 1 ----------
# Jacket
with row1[0]:
    st.markdown('<div class="dd-icon-btn">', unsafe_allow_html=True)
    ph = st.empty()
    if "Jacket" in ss.slots:
        ph.image(ss.slots["Jacket"], use_container_width=True)
    else:
        ph.markdown(JACKET_SVG, unsafe_allow_html=True)
    st.markdown('<div class="dd-label">Jacket</div>', unsafe_allow_html=True)
    if st.button("Spin Jacket"):
        spin("Jacket", ["outerwear"])  # FIXED
    st.markdown("</div>", unsafe_allow_html=True)

# Tops
with row1[1]:
    st.markdown('<div class="dd-icon-btn">', unsafe_allow_html=True)
    ph = st.empty()
    if "Tops" in ss.slots:
        ph.image(ss.slots["Tops"], use_container_width=True)
    else:
        ph.markdown(TOPS_SVG, unsafe_allow_html=True)
    st.markdown('<div class="dd-label">Tops</div>', unsafe_allow_html=True)
    if st.button("Spin Tops"):
        spin("Tops", ["tops"])  # FIXED
    st.markdown("</div>", unsafe_allow_html=True)

# Pants / Bottoms
with row1[2]:
    st.markdown('<div class="dd-icon-btn">', unsafe_allow_html=True)
    ph = st.empty()
    if "Pants" in ss.slots:
        ph.image(ss.slots["Pants"], use_container_width=True)
    else:
        ph.markdown(PANTS_SVG, unsafe_allow_html=True)
    st.markdown('<div class="dd-label">Pants</div>', unsafe_allow_html=True)

    pants_cats = ["bottoms"]  # FIXED

    # allow skirts ONLY for female mode (if you have skirts)
    if gender == "female":
        pants_cats.append("skirts")

    if st.button("Spin Pants"):
        spin("Pants", pants_cats)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------- ROW 2 ----------
# Shoes
with row2[0]:
    st.markdown('<div class="dd-icon-btn">', unsafe_allow_html=True)
    ph = st.empty()
    if "Shoes" in ss.slots:
        ph.image(ss.slots["Shoes"], use_container_width=True)
    else:
        ph.markdown(SHOES_SVG, unsafe_allow_html=True)
    st.markdown('<div class="dd-label">Shoes</div>', unsafe_allow_html=True)
    if st.button("Spin Shoes"):
        spin("Shoes", ["shoes"])  # FIXED
    st.markdown("</div>", unsafe_allow_html=True)

# Bags
with row2[1]:
    st.markdown('<div class="dd-icon-btn">', unsafe_allow_html=True)
    ph = st.empty()
    if "Bags" in ss.slots:
        ph.image(ss.slots["Bags"], use_container_width=True)
    else:
        ph.markdown(BAGS_SVG, unsafe_allow_html=True)
    st.markdown('<div class="dd-label">Bags</div>', unsafe_allow_html=True)
    if st.button("Spin Bags"):
        spin("Bags", ["bags"])  # FIXED
    st.markdown("</div>", unsafe_allow_html=True)


    # -------------------------------
    # PREVIEW OF ALL SELECTED ITEMS
    # -------------------------------
    st.subheader("👀 Current Look Preview")

    if ss.slots:
        cols = st.columns(len(ss.slots))
        for (name, img_path), col in zip(ss.slots.items(), cols):
            with col:
                st.image(img_path, caption=name, use_container_width=True)
    else:
        st.write("Tap any spin button to start building your look!")

    st.markdown("</div>", unsafe_allow_html=True)


# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("© 2025 DailyDrip | Body Analyzer + Visual Chat + Generator | Multi-output AI (Gender + Occasion).")

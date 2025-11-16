# app.py
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import requests
import io
import os
import re
from google.cloud import vision
from skimage.transform import PiecewiseAffineTransform
from streamlit_image_coordinates import streamlit_image_coordinates as img_coords

# ---- (任意) ブラウザGPS: pip install streamlit-geolocation ----
try:
    from streamlit_geolocation import streamlit_geolocation as geo_comp
    HAS_GEO = True
except Exception:
    HAS_GEO = False

# ========= ページ設定（スマホ表示向け・最初に） =========
st.set_page_config(layout="wide")

# ========= Google Vision OCR =========
def detect_text_google_vision(image_data: bytes) -> str:
    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_data)
    response = client.text_detection(image=image)
    texts = response.text_annotations
    if response.error.message:
        raise Exception(response.error.message)
    return texts[0].description if texts else ""

# ========= Web Mercator =========
def latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, width, height):
    def latlon_to_world(_lat, _lon):
        siny = np.sin(np.deg2rad(_lat))
        siny = np.clip(siny, -0.9999, 0.9999)
        x = 256 * (0.5 + _lon / 360.0)
        y = 256 * (0.5 - np.log((1 + siny) / (1 - siny)) / (4 * np.pi))
        return x, y
    scale = 2 ** zoom
    cx, cy = latlon_to_world(center_lat, center_lon)
    tx, ty = latlon_to_world(lat, lon)
    dx, dy = (tx - cx) * scale, (ty - cy) * scale
    return int(width // 2 + dx), int(height // 2 + dy)

def pixel_to_latlon(px, py, center_lat, center_lon, zoom, width, height):
    scale = 2 ** zoom
    siny = np.sin(np.deg2rad(center_lat))
    siny = np.clip(siny, -0.9999, 0.9999)
    cx = 256 * (0.5 + center_lon / 360.0)
    cy = 256 * (0.5 - np.log((1 + siny) / (1 - siny)) / (4 * np.pi))
    dx = (px - width / 2) / scale
    dy = (py - height / 2) / scale
    wx = cx + dx
    wy = cy + dy
    lon = (wx / 256.0 - 0.5) * 360.0
    z = np.pi * (1 - 2 * (wy / 256.0))
    lat = np.degrees(np.arctan(np.sinh(z)))
    return float(lat), float(lon)

# ========= 見やすい“デカ丸”マーカー =========
def draw_big_marker(img_bgr, x, y, color_bgr, label=None):
    x, y = int(x), int(y)
    cv2.circle(img_bgr, (x, y), 18, (255, 255, 255), 6, lineType=cv2.LINE_AA)   # 白縁
    cv2.circle(img_bgr, (x, y), 14, color_bgr, -1, lineType=cv2.LINE_AA)        # 中身
    cv2.line(img_bgr, (x-20, y), (x+20, y), (255, 255, 255), 3, lineType=cv2.LINE_AA)  # 十字
    cv2.line(img_bgr, (x, y-20), (x, y+20), (255, 255, 255), 3, lineType=cv2.LINE_AA)
    if label is not None:  # ラベル
        cv2.putText(img_bgr, str(label), (x+22, y-16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 4, cv2.LINE_AA)
        cv2.putText(img_bgr, str(label), (x+22, y-16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)

# ========= 表示ユーティリティ =========
def resize_to_height_keep_aspect(img_bgr, target_h):
    h, w = img_bgr.shape[:2]
    if h == 0: return img_bgr
    scale = target_h / h
    new_w = max(1, int(w * scale))
    return cv2.resize(img_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)

def show_side_by_side_same_row(img_left_bgr, caption_left, img_right_bgr, caption_right, target_h=520):
    left_res = resize_to_height_keep_aspect(img_left_bgr, target_h)
    right_res = resize_to_height_keep_aspect(img_right_bgr, target_h)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.image(cv2.cvtColor(left_res, cv2.COLOR_BGR2RGB), caption=caption_left, use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(right_res, cv2.COLOR_BGR2RGB), caption=caption_right, use_container_width=True)

# ========= スタイリング =========
st.markdown("""
<style>
body { background-color: #0f1117; color: #ffffff; }
.stApp { font-family: 'Segoe UI', sans-serif; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #00f9ff; font-family: 'JetBrains Mono', monospace; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.title("イラストマップデジタル化ツール")

# ========= 1. 紙地図アップロード（スマホカメラ対応） =========
st.header("📌 1. イラストマップのアップロード")
shot = st.camera_input("📷 スマホで撮影（または下でファイル選択）")
uploaded_file = shot or st.file_uploader("画像を選択してください", type=["png", "jpg", "jpeg"])
if not uploaded_file:
    st.stop()

image_bytes = uploaded_file.read()
uploaded_file.seek(0)
paper_pil = Image.open(uploaded_file).convert("RGB")
# ---- スマホ帯域・課金対策：長辺1600pxに縮小 ----
paper_pil.thumbnail((1600, 1600))
paper_cv = cv2.cvtColor(np.array(paper_pil), cv2.COLOR_RGB2BGR)
st.image(paper_pil, caption="🖼️ 紙地図（全体）", use_container_width=True)

# ========= 2. OCR→住所→通常地図（原則自動＋キーボードで上書き可） =========
st.header("🔎 2. OCR結果")
try:
    ocr_result = detect_text_google_vision(image_bytes)
except Exception as e:
    st.error(f"OCRエラー: {e}")
    ocr_result = ""

# 編集可能なOCR全文（編集すると候補も更新）
edited_ocr = st.text_area("📄 OCR結果（スクロール可）", value=ocr_result, height=120)

# 行ごと整形
lines = [line.strip() for line in edited_ocr.split("\n") if line.strip()]
# 住所っぽい行を優先（無ければ全行）
raw_candidates = [line for line in lines if re.search(r"[市区町村駅]", line)] or lines

# 重複除去（順序保持）
geo_candidates = []
_seen = set()
for c in raw_candidates:
    if c not in _seen:
        geo_candidates.append(c)
        _seen.add(c)

# ========= state 初期化 =========
for k, v in {
    "map_width": 640, "map_height": 640, "zoom": 16,
    "center_lat": None, "center_lon": None, "digital_cv": None,
    "src_pts": [], "dst_pts": [],
    "pending_left": None, "pending_right": None,
    "curr_lat": None, "curr_lon": None, "curr_px": None, "curr_py": None,
    "history": [],
    "address_input": "",          # キーボード入力欄の値
    "auto_pairs": [],             # ★追加：大量抽出結果を保持
}.items():
    if k not in st.session_state: st.session_state[k] = v

# 原則は自動（先頭候補）
auto_address = geo_candidates[0] if geo_candidates else ""

# 初回のみ、自動候補をテキスト入力にプリセット
if not st.session_state.address_input:
    st.session_state.address_input = auto_address

# 入力UI：自動候補をプリセット、自由に編集OK
c1, c2 = st.columns([4,1])
with c1:
    st.text_input(
        "住所（原則自動入力・キーボードで編集可）",
        key="address_input",
        placeholder="例: 東京都千代田区丸の内1-1-1 など",
        help="初回はOCR先頭候補が自動入力されます。自由に書き換えてOKです。"
    )
with c2:
    # 自動候補に戻す
    if st.button("⟲ 自動に戻す"):
        st.session_state.address_input = auto_address
        st.session_state.digital_cv = None  # 再取得トリガ

# この住所で取得/更新
if st.button("📥 この住所で地図を取得/更新"):
    st.session_state.digital_cv = None  # 再取得トリガ

final_address = st.session_state.address_input
st.caption(f"🧭 使用中の住所: {final_address or '（未入力）'}")

# Maps APIキー（※直書きは削除。環境変数のみから取得）
api_key = os.getenv("GOOGLE_MAPS_API_KEY")
st.text_input("Google API Key（サーバ環境変数から）", value=(api_key or ""), type="password", disabled=True)

# ========= 自動ジオコーディング → roadmap取得（初回 or 更新トリガ時） =========
if final_address and api_key and st.session_state.digital_cv is None:
    try:
        geo_url = f"https://maps.googleapis.com/maps/api/geocode/json?address={final_address}&key={api_key}&components=country:JP"
        geo = requests.get(geo_url, timeout=15).json()
        if geo.get("status") == "OK":
            loc = geo["results"][0]["geometry"]["location"]
            st.session_state.center_lat = float(loc["lat"])
            st.session_state.center_lon = float(loc["lng"])
            st.success(f"🌏 取得: {final_address} → lat {st.session_state.center_lat}, lon {st.session_state.center_lon}")
        else:
            st.warning("住所の自動ジオコーディングに失敗しました。")
    except Exception as e:
        st.error(f"ジオコーディング通信エラー: {e}")

    if st.session_state.center_lat is not None:
        w, h = st.session_state.map_width, st.session_state.map_height
        url = (f"https://maps.googleapis.com/maps/api/staticmap?"
               f"center={st.session_state.center_lat},{st.session_state.center_lon}"
               f"&zoom={st.session_state.zoom}&size={w}x{h}&maptype=roadmap&key={api_key}")
        try:
            map_img = Image.open(io.BytesIO(requests.get(url, timeout=20).content)).convert("RGB")
            st.session_state.digital_cv = cv2.cvtColor(np.array(map_img), cv2.COLOR_RGB2BGR)
            st.image(map_img, caption="🗺️ Googleマップ（取得・全体）", use_container_width=True)
        except Exception as e:
            st.error(f"StaticMap取得エラー: {e}")
elif final_address and not api_key:
    st.warning("Google Maps/Geocoding のAPIキー（環境変数 GOOGLE_MAPS_API_KEY）が設定されていません。")

# ========= 3. 地図パラメータ微調整 =========
st.header("🛠️ 3. 地図パラメータの微調整")
cl, cr = st.columns(2)
with cl:
    st.session_state.map_width = st.number_input("画像幅(px)", 256, 1024, st.session_state.map_width, 64)
with cr:
    st.session_state.map_height = st.number_input("画像高(px)", 256, 1024, st.session_state.map_height, 64)

c1_adj, c2_adj, c3_adj = st.columns(3)
with c1_adj:
    if st.session_state.center_lat is not None:
        st.session_state.center_lat = st.number_input("中心 緯度", value=float(st.session_state.center_lat), format="%.8f")
with c2_adj:
    if st.session_state.center_lon is not None:
        st.session_state.center_lon = st.number_input("中心 経度", value=float(st.session_state.center_lon), format="%.8f")
with c3_adj:
    st.session_state.zoom = st.slider("ズーム（10-20）", 10, 20, st.session_state.zoom)

if st.button("地図を再取得"):
    if st.session_state.center_lat is not None and api_key:
        w, h = st.session_state.map_width, st.session_state.map_height
        url = (f"https://maps.googleapis.com/maps/api/staticmap?"
               f"center={st.session_state.center_lat},{st.session_state.center_lon}"
               f"&zoom={st.session_state.zoom}&size={w}x{h}&maptype=roadmap&key={api_key}")
        try:
            map_img = Image.open(io.BytesIO(requests.get(url, timeout=20).content)).convert("RGB")
            st.session_state.digital_cv = cv2.cvtColor(np.array(map_img), cv2.COLOR_RGB2BGR)
            st.image(map_img, caption="🗺️ Googleマップ（全体）", use_container_width=True)
        except Exception as e:
            st.error(f"StaticMap取得エラー: {e}")

# ========= 4. 自動/手動ランドマーク（大量抽出版：OCR×Geocoding + クリック） =========
if st.session_state.digital_cv is None or st.session_state.center_lat is None:
    st.stop()

st.header("🧩 4. 自動対応付け")
digital_cv = st.session_state.digital_cv
center_lat = st.session_state.center_lat
center_lon = st.session_state.center_lon
zoom = st.session_state.zoom
width = st.session_state.map_width
height = st.session_state.map_height

# ▼▼▼ 追加：左クリック即時現在地設定トグル（既定ON） ▼▼▼
st.checkbox("左クリックで現在地を即設定", key="set_current_on_left_click", value=True)
# ▲▲▲ ここまで追加 ▲▲▲

# --- OCR詳細（単語+BBox）
def detect_words_with_boxes(image_data: bytes):
    try:
        client = vision.ImageAnnotatorClient()
        image = vision.Image(content=image_data)
        res = client.text_detection(image=image)
        if res.error.message:
            st.warning(f"OCR詳細の取得でエラー: {res.error.message}")
            return []
        anns = res.text_annotations
        if not anns or len(anns) <= 1:
            return []
        words = []
        for a in anns[1:]:
            desc = a.description.strip()
            if not desc:
                continue
            vs = a.bounding_poly.vertices
            pts = [(int(v.x), int(v.y)) for v in vs]
            if len(pts) < 4:
                while len(pts) < 4:
                    pts.append(pts[-1])
            cx = int(sum(p[0] for p in pts) / 4.0)
            cy = int(sum(p[1] for p in pts) / 4.0)
            x_min = min(p[0] for p in pts); y_min = min(p[1] for p in pts)
            x_max = max(p[0] for p in pts); y_max = max(p[1] for p in pts)
            words.append({"text": desc, "bbox": pts[:4], "center": (cx, cy), "rect": (x_min,y_min,x_max,y_max)})
        return words
    except Exception as e:
        st.warning(f"OCR詳細取得に失敗: {e}")
        return []

PLACE_HINT_PAT = re.compile(
    r"(駅|小学校|中学校|高校|大学|保育園|幼稚園|病院|医院|クリニック|公園|神社|寺|郵便局|市役所|区役所|図書館|交番|温泉|城|美術館|博物館|体育館|バス停|港|橋|通り|商店街|区|市|町|村|区立|市立)"
)
PLACE_SUFFIXES = ["駅","公園","小学校","中学校","高校","大学","病院","神社","寺","郵便局","市役所","図書館","体育館","美術館","博物館","通り","商店街"]

def normalize_text(t: str):
    t = t.strip()
    t = re.sub(r"[^\w\u3040-\u30FF\u4E00-\u9FFF・ー－\-　\s]", "", t)
    t = re.sub(r"\s+", "", t)
    return t

# 行グルーピング → フレーズ生成（語を横方向に結合）
def build_phrases_from_words(words, max_len=12):
    if not words: return []
    words_sorted = sorted(words, key=lambda w:(w["center"][1], w["center"][0]))
    lines = []
    line_y_tol = 14
    for w in words_sorted:
        cy = w["center"][1]
        placed = False
        for line in lines:
            avg_y = np.mean([ww["center"][1] for ww in line])
            if abs(cy - avg_y) <= line_y_tol:
                line.append(w); placed = True; break
        if not placed:
            lines.append([w])
    phrases = []
    for line in lines:
        line = sorted(line, key=lambda w:w["center"][0])
        texts = [normalize_text(w["text"]) for w in line]
        rects  = [w["rect"] for w in line]
        n = len(line)
        for i in range(n):
            for j in range(i, n):
                t = "".join(texts[i:j+1])
                if len(t) < 2 or len(t) > max_len:
                    continue
                x1 = min(rects[k][0] for k in range(i,j+1))
                y1 = min(rects[k][1] for k in range(i,j+1))
                x2 = max(rects[k][2] for k in range(i,j+1))
                y2 = max(rects[k][3] for k in range(i,j+1))
                cx = int((x1+x2)/2); cy = int((y1+y2)/2)
                phrases.append({"text": t, "center": (cx,cy)})
    return phrases

@st.cache_data(show_spinner=False)
def reverse_geocode_locality(lat, lon, api_key):
    url = f"https://maps.googleapis.com/maps/api/geocode/json?latlng={lat},{lon}&key={api_key}&language=ja"
    try:
        js = requests.get(url, timeout=12).json()
        if js.get("status") != "OK":
            return ""
        comps = js["results"][0].get("address_components", [])
        for want in ["locality","sublocality","administrative_area_level_2"]:
            for c in comps:
                if want in c.get("types", []):
                    return c.get("long_name","")
        return ""
    except Exception:
        return ""

def geocode_text_near_variants(text_variants, api_key, center_lat, center_lon, zoom, broad=False):
    base_scale = 2 ** (16 - int(max(10, min(20, zoom))))
    d = 0.01 * base_scale * (2.5 if broad else 1.0)
    sw_lat, sw_lng = center_lat - d, center_lon - d
    ne_lat, ne_lng = center_lat + d, center_lon + d
    bounds = f"{sw_lat},{sw_lng}|{ne_lat},{ne_lng}"
    for q in text_variants:
        url = (
            "https://maps.googleapis.com/maps/api/geocode/json"
            f"?address={q}&key={api_key}&components=country:JP&bounds={bounds}&language=ja"
        )
        try:
            r = requests.get(url, timeout=12)
            js = r.json()
            if js.get("status") == "OK":
                loc = js["results"][0]["geometry"]["location"]
                return float(loc["lat"]), float(loc["lng"])
        except Exception:
            pass
    return None

def make_query_variants(norm_text, locality_hint=""):
    variants = []
    base = norm_text
    variants.append(base)
    if locality_hint:
        variants.append(locality_hint + base)
        variants.append(locality_hint + " " + base)
    hit_suffix = any(base.endswith(suf) for suf in PLACE_SUFFIXES)
    if not hit_suffix:
        for suf in PLACE_SUFFIXES:
            variants.append(base + suf)
            if locality_hint:
                variants.append(locality_hint + base + suf)
    seen = set(); uniq = []
    for v in variants:
        if v not in seen:
            uniq.append(v); seen.add(v)
    return uniq

def is_near_existing(pairs, new_src, new_dst, th_map=18, th_paper=18):
    for p in pairs:
        sx, sy = p["src"]; dx, dy = p["dst"]
        if (abs(sx - new_src[0]) <= th_map and abs(sy - new_src[1]) <= th_map) or \
           (abs(dx - new_dst[0]) <= th_paper and abs(dy - new_dst[1]) <= th_paper):
            return True
    return False

@st.cache_data(show_spinner=False)
def build_auto_pairs_massive(image_bytes, api_key, center_lat, center_lon, zoom, width, height, paper_w, paper_h,
                             max_pairs=20, relax_filter=True, broad=False):
    words = detect_words_with_boxes(image_bytes)
    phrases = build_phrases_from_words(words, max_len=12)

    def valid_word(w):
        s = normalize_text(w["text"])
        if len(s) < 2: return False
        if re.fullmatch(r"\d+", s): return False
        return True
    word_items = [{"text": normalize_text(w["text"]), "center": w["center"]} for w in words if valid_word(w)]
    phrase_items = [{"text": p["text"], "center": p["center"]} for p in phrases if len(p["text"])>=2]

    cand = []
    seen_tu = set()
    for it in (phrase_items + word_items):
        t = it["text"]; u,v = it["center"]
        if (t,u,v) in seen_tu:
            continue
        seen_tu.add((t,u,v))
        cand.append(it)

    locality_hint = reverse_geocode_locality(center_lat, center_lon, api_key)

    pairs = []
    for it in cand:
        norm = it["text"]
        if not relax_filter:
            if not (PLACE_HINT_PAT.search(norm) or re.search(r"[市区町村]", norm)):
                continue
        u, v = map(int, it["center"])
        u = max(0, min(paper_w - 1, u))
        v = max(0, min(paper_h - 1, v))

        variants = make_query_variants(norm, locality_hint)
        ll = geocode_text_near_variants(variants, api_key, center_lat, center_lon, zoom, broad=broad)
        if ll is None:
            continue
        lat, lon = ll
        x, y = latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, width, height)
        if not (0 <= x < width and 0 <= y < height):
            continue

        if is_near_existing(pairs, (x,y), (u,v), th_map=16, th_paper=16):
            continue

        center_score = 1.0 / (1.0 + ((x - width/2)**2 + (y - height/2)**2) ** 0.5)
        length_bonus = min(len(norm) / 10.0, 0.7)
        phrase_bonus = 0.2 if norm in [p["text"] for p in phrase_items] else 0.0
        score = center_score + length_bonus + phrase_bonus

        pairs.append({
            "src": (float(x), float(y)),
            "dst": (float(u), float(v)),
            "text": norm,
            "score": float(score)
        })

    pairs.sort(key=lambda d: d["score"], reverse=True)
    return pairs[:max_pairs]

# --- 大量抽出UI（プレビュー持続版）
st.markdown("**🧠 対応を抽出**")
auto_cols = st.columns([1,1,1,1])
with auto_cols[0]:
    max_auto = st.number_input("最大件数", 5, 50, 20, 1)
with auto_cols[1]:
    relax = st.checkbox("フィルタ緩める", value=True)
with auto_cols[2]:
    broad = st.checkbox("広域探索", value=False)
with auto_cols[3]:
    show_preview = st.checkbox("プレビュー表示", value=True)

# 抽出ボタン：結果をセッションに保存
if st.button("🔍 自動抽出"):
    with st.spinner("OCR解析とジオコーディング中..."):
        paper_h, paper_w = paper_cv.shape[:2]
        if not api_key:
            st.warning("APIキーが未設定のため、自動抽出を実行できません。")
        else:
            st.session_state.auto_pairs = build_auto_pairs_massive(
                image_bytes, api_key, center_lat, center_lon, zoom, width, height,
                paper_w, paper_h, max_pairs=max_auto, relax_filter=relax, broad=broad
            )
    if not st.session_state.auto_pairs:
        st.warning("自動候補が見つかりませんでした。OCRテキスト/ズーム/中心や緩和オプションを調整してください。")
    else:
        st.success(f"{len(st.session_state.auto_pairs)} 件の候補を抽出しました。『候補を一括追加』で対応点に加えられます。")

# ★プレビューは常に session から参照（ボタン押下後も消えない）
if show_preview and st.session_state.auto_pairs:
    disp_map_prev = digital_cv.copy()
    disp_paper_prev = paper_cv.copy()
    for i, p in enumerate(st.session_state.auto_pairs, 1):
        (x, y) = p["src"]
        (u, v) = p["dst"]
        draw_big_marker(disp_map_prev, x, y, (255, 0, 0), i)
        draw_big_marker(disp_paper_prev, u, v, (0, 255, 0), i)
    show_side_by_side_same_row(
        disp_map_prev, " デジタルマップ ",
        disp_paper_prev, " イラストマップ ",
        target_h=min(420, st.session_state.get("map_height", 640))  # ← スマホ向け
    )

# 一括追加：session の auto_pairs を利用（プレビューは消さない）
if st.session_state.auto_pairs and st.button("✅ 候補を一括追加"):
    st.session_state.history.append((
        list(st.session_state.src_pts), list(st.session_state.dst_pts)
    ))
    for p in st.session_state.auto_pairs:
        st.session_state.src_pts.append([p["src"][0], p["src"][1]])
        st.session_state.dst_pts.append([p["dst"][0], p["dst"][1]])
    st.success("自動候補を対応点として追加しました。")

# --- 手動クリックも残す
st.divider()
st.subheader("🖱️ 手動クリックによる対応追加（任意）")

colL, colR = st.columns(2, gap="large")

with colL:
    st.subheader("Googleマップ")
    img_for_click_L = Image.fromarray(cv2.cvtColor(digital_cv, cv2.COLOR_BGR2RGB))
    clickL = img_coords(img_for_click_L, key="sat", width=img_for_click_L.width, height=img_for_click_L.height)
    disp_map = digital_cv.copy()
    for i, (x, y) in enumerate(st.session_state.src_pts):
        draw_big_marker(disp_map, x, y, (255, 0, 0), i+1)
    if clickL is not None:
        st.session_state.pending_left = (float(clickL["x"]), float(clickL["y"]))

        # 左クリック即・現在地設定（推奨トグルがONなら即時反映）
        if st.session_state.get("set_current_on_left_click", False):
            cx, cy = st.session_state.pending_left
            lat, lon = pixel_to_latlon(cx, cy, center_lat, center_lon, zoom, width, height)
            st.session_state.curr_lat = float(lat)
            st.session_state.curr_lon = float(lon)
            st.session_state.curr_px  = int(cx)
            st.session_state.curr_py  = int(cy)

    if st.session_state.pending_left is not None:
        draw_big_marker(disp_map, *st.session_state.pending_left, (255, 255, 0))

with colR:
    st.subheader("イラストマップ")
    img_for_click_R = Image.fromarray(cv2.cvtColor(paper_cv, cv2.COLOR_BGR2RGB))
    clickR = img_coords(img_for_click_R, key="paper", width=img_for_click_R.width, height=img_for_click_R.height)
    disp_paper = paper_cv.copy()
    for i, (x, y) in enumerate(st.session_state.dst_pts):
        draw_big_marker(disp_paper, x, y, (0, 255, 0), i+1)
    if clickR is not None:
        st.session_state.pending_right = (float(clickR["x"]), float(clickR["y"]))
    if st.session_state.pending_right is not None:
        draw_big_marker(disp_paper, *st.session_state.pending_right, (0, 255, 0))

show_side_by_side_same_row(
    disp_map, " デジタルマップ ",
    disp_paper, " イラストマップ ",
    target_h=min(420, st.session_state.get("map_height", 640))  # ← スマホ向け
)

# 既存のトグル（そのまま）
st.checkbox("クリックを『現在地』として使う", key="use_last_left_as_current", value=False)

cA, cB = st.columns([1,1])
with cA:
    if st.button("➕ この2点をペアに追加"):
        if st.session_state.pending_left is not None and st.session_state.pending_right is not None:
            st.session_state.history.append((
                list(st.session_state.src_pts), list(st.session_state.dst_pts)
            ))
            st.session_state.src_pts.append([*st.session_state.pending_left])
            st.session_state.dst_pts.append([*st.session_state.pending_right])
            st.session_state.pending_left = None
            st.session_state.pending_right = None
            st.success("✅ ペアを追加しました")
        else:
            st.warning("左右どちらもクリックしてください。")
with cB:
    if st.button("↩️ 最後のペアを削除（Undo）"):
        if st.session_state.history:
            prev_src, prev_dst = st.session_state.history.pop()
            st.session_state.src_pts = prev_src
            st.session_state.dst_pts = prev_dst
        elif st.session_state.src_pts:
            st.session_state.src_pts.pop(); st.session_state.dst_pts.pop()

# ========= 5. 現在地の設定（GPS または いつでもクリック） =========
st.header("📍 5. 現在地の設定")
for k, v in {"curr_lat": None, "curr_lon": None, "curr_px": None, "curr_py": None}.items():
    if k not in st.session_state: st.session_state[k] = v

c1_gps, c2_gps = st.columns(2)
with c1_gps:
    if HAS_GEO and st.button("🛰 ブラウザGPSで現在地取得"):
        info = geo_comp()
        if info and "latitude" in info and "longitude" in info:
            st.session_state.curr_lat = float(info["latitude"])
            st.session_state.curr_lon = float(info["longitude"])
            px, py = latlon_to_pixel(st.session_state.curr_lat, st.session_state.curr_lon,
                                     center_lat, center_lon, zoom, width, height)
            st.session_state.curr_px, st.session_state.curr_py = int(px), int(py)
            st.success(f"現在地: lat={st.session_state.curr_lat:.6f}, lon={st.session_state.curr_lon:.6f}")
        else:
            st.warning("位置情報が取得できませんでした。")
with c2_gps:
    if st.session_state.use_last_left_as_current and st.session_state.pending_left is not None:
        cx, cy = st.session_state.pending_left
        lat, lon = pixel_to_latlon(cx, cy, center_lat, center_lon, zoom, width, height)
        st.session_state.curr_lat = lat
        st.session_state.curr_lon = lon
        st.session_state.curr_px = int(cx)
        st.session_state.curr_py = int(cy)
        st.success(f"現在地(クリック): lat={lat:.6f}, lon={lon:.6f}")

# 現在地の可視化
if st.session_state.curr_px is not None and st.session_state.curr_py is not None:
    disp_map_current = digital_cv.copy()
    draw_big_marker(disp_map_current, st.session_state.curr_px, st.session_state.curr_py, (255, 0, 255))
    st.image(cv2.cvtColor(disp_map_current, cv2.COLOR_BGR2RGB),
             caption="📍 Googleマップ（現在地）", use_container_width=True)

# ========= 6. 非線形マッピング & 最終表示 =========
st.header("🧭 6. 現在地表示")
if len(st.session_state.src_pts) < 3:
    st.warning("少なくとも3組以上の対応点が必要です。")
else:
    tf = PiecewiseAffineTransform()
    src = np.array(st.session_state.src_pts, dtype=np.float64)
    dst = np.array(st.session_state.dst_pts, dtype=np.float64)
    if not tf.estimate(src, dst):
        st.error("変換推定に失敗しました。点の分布を見直してください。")
    else:
        if st.session_state.curr_px is None or st.session_state.curr_py is None:
            st.info("現在地が未設定です。GPSまたは左クリック（現在地に使う）で設定してください。")
        else:
            u, v = tf(np.array([[st.session_state.curr_px, st.session_state.curr_py]], dtype=float))[0]
            paper_final = paper_cv.copy()
            draw_big_marker(paper_final, int(u), int(v), (0, 0, 255))
            st.image(cv2.cvtColor(paper_final, cv2.COLOR_BGR2RGB),
                     caption="📍 紙地図（現在地の投影）",
                     use_container_width=True)

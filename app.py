import io, os, tempfile
import numpy as np, pandas as pd, streamlit as st, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.io import loadmat, whosmat
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, f1_score, recall_score

SHEEN, THIN, THICK = 0, 2, 1
CLASSES = [SHEEN, THIN, THICK]
NAMES = ["Sheen", "Thin", "Thick"]
COLORS = ["#4aa3df", "#f2c14e", "#d7263d"]
SEED, N_PCA, N_TREES, PER_CLASS, BLOCK = 42, 10, 300, 2000, 25
HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = {n: os.path.join(HERE, "GMD", "GMD_H", f"GMD_{n[-1]}.mat") for n in ("GMD1", "GMD2")}

st.set_page_config(page_title="كشف التسربات النفطية", page_icon="🛢️", layout="wide")
st.markdown("""<style>
.stApp{background:linear-gradient(180deg,#061a2b,#0b3c5d 60%,#0f5b6e);color:#eef7fa}
.main, [data-testid="stSidebar"]{direction:rtl;text-align:right}
h1,h2,h3,p,label,li{color:#eef7fa!important}
.hero{background:linear-gradient(120deg,#000 0%,#123a52 55%,#f2a93b 130%);border-radius:22px;padding:34px;margin-bottom:18px;box-shadow:0 10px 35px #0008}
.hero h1{font-size:2.3rem;margin:0}
[data-testid="stSidebar"]{background:#04121f}
[data-testid="stMetric"]{background:#ffffff14;border:1px solid #ffffff2b;border-radius:16px;padding:14px}
[data-testid="stMetricValue"],[data-testid="stMetricLabel"] *{color:#ffd27a!important}
.stDownloadButton button{background:#f2a93b;color:#06131f;border:0;border-radius:12px}
.stDownloadButton button p{color:#06131f!important}
[data-testid="stFileUploaderDropzone"] *{color:#0b3c5d!important}
</style>""", unsafe_allow_html=True)

def read_mat(path):
    """Return (cube, labels or None) from a .mat file."""
    if any(len(s) == 3 and s[0] * s[1] > 400_000 for _, s, _ in whosmat(path)):
        raise ValueError("الصورة أكبر من قدرة الموقع المجاني. استعمل GMD_1.mat أو GMD_2.mat.")
    d = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    cubes = [v for v in d.values() if getattr(v, "ndim", 0) == 3]
    maps = [v for v in d.values() if getattr(v, "ndim", 0) == 2 and min(v.shape) > 1]
    if len(cubes) != 1:
        raise ValueError("الملف يجب أن يحتوي على مكعّب فائق الأطياف واحد (3 أبعاد).")
    X = np.nan_to_num(cubes[0].astype(np.float32))
    y = maps[0].astype(int) if len(maps) == 1 and maps[0].shape == X.shape[:2] else None
    return X, y

def false_color(X):
    b = X.shape[2]
    rgb = X[:, :, [int(b*.6), int(b*.3), int(b*.1)]]
    lo, hi = np.percentile(rgb, (2, 98), axis=(0, 1))
    return np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)

def spatial_split(y):
    rows, cols = np.indices(y.shape)
    block = (rows // BLOCK) * (y.shape[1] // BLOCK + 1) + cols // BLOCK
    valid = np.isin(y, CLASSES)
    ids = np.unique(block[valid])
    for s in range(SEED, SEED + 1000):
        rng = np.random.default_rng(s)
        val = np.isin(block, rng.choice(ids, max(1, int(.3 * len(ids))), replace=False))
        tr, va = valid & ~val, valid & val
        if all((y[tr] == c).any() and (y[va] == c).any() for c in CLASSES):
            return tr, va
    raise ValueError("تعذّر تقسيم البيانات مكانيًا.")

def forest(F, y):
    return RandomForestClassifier(n_estimators=N_TREES, random_state=SEED, n_jobs=-1).fit(F, y)

@st.cache_resource(show_spinner="جاري تدريب النموذجين (مرة واحدة فقط)...")
def train(name):
    X, ymap = read_mat(SCENES[name])
    tr, va = spatial_split(ymap)
    ytr = ymap[tr]
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(i, min(PER_CLASS, len(i)), replace=False)
                          for i in (np.flatnonzero(ytr == c) for c in CLASSES)])
    raw = X[tr]
    scaler = StandardScaler().fit(raw)
    pca = PCA(N_PCA, random_state=SEED).fit(scaler.transform(raw))
    proj = lambda Z: pca.transform(scaler.transform(Z))
    Ftr, Fva, ys, yva = proj(raw[idx]), proj(X[va]), ytr[idx], ymap[va]
    rf_a = forest(Ftr, ys)
    best, tuning = None, {}
    for k in range(2, 6):
        km = KMeans(k, n_init=10, random_state=SEED).fit(Ftr[ys != THICK])
        rf = forest(np.hstack([Ftr, km.transform(Ftr).min(1, keepdims=True)]), ys)
        pred = rf.predict(np.hstack([Fva, km.transform(Fva).min(1, keepdims=True)]))
        tuning[k] = f1_score(yva == THICK, pred == THICK, zero_division=0)
        if best is None or tuning[k] > best[0]:
            best = (tuning[k], k, rf, km)
    return dict(proj=proj, rf_a=rf_a, rf_b=best[2], km=best[3], k=best[1], tuning=tuning,
                bands=X.shape[2], n_train=int(tr.sum()), n_val=int(va.sum()), ref=X[::50, ::50].copy())

@st.cache_data(show_spinner=False)
def preview(name):
    return false_color(read_mat(SCENES[name])[0])

def show(fig, name):
    st.pyplot(fig)
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    st.download_button("⬇️ تحميل الصورة", b.getvalue(), f"{name}.png", key=name)
    plt.close(fig)

st.markdown('<div class="hero"><h1>🛢️ كشف التسرّبات النفطية 🌊</h1>'
            '<p>صور فائقة الأطياف • K-Means لكشف الشذوذ • الغابة العشوائية للتصنيف</p></div>',
            unsafe_allow_html=True)

missing = [p for p in SCENES.values() if not os.path.exists(p)]
if missing:
    st.error("ضع ملفي GMD_1.mat و GMD_2.mat داخل المجلد GMD/GMD_H بجانب app.py")
    st.stop()

for col, n in zip(st.columns(2), SCENES):
    col.image(preview(n)[len(preview(n))//4:3*len(preview(n))//4], caption=f"خليج المكسيك — {n} (ألوان زائفة)", use_container_width=True)

with st.sidebar:
    st.header("⚙️ الإعدادات")
    train_on = st.selectbox("درّب النموذج على", list(SCENES))
    source = st.radio("الصورة المراد تحليلها", ["رفع ملف", "مشهد تجريبي"])
    st.markdown("**الألوان**")
    for n, c in zip(["الطبقة اللامعة", "النفط الرقيق", "النفط السميك"], COLORS):
        st.markdown(f'<span style="color:{c}">■</span> {n}', unsafe_allow_html=True)

X = y = None
try:
    if source == "رفع ملف":
        up = st.file_uploader("📤 ارفع صورة فائقة الأطياف (.mat)", type=["mat"])
        if up:
            with tempfile.TemporaryDirectory() as tmp:
                p = os.path.join(tmp, "u.mat")
                with open(p, "wb") as f:
                    f.write(up.getvalue())
                X, y = read_mat(p)
    else:
        X, y = read_mat(SCENES["GMD2" if train_on == "GMD1" else "GMD1"])
except Exception as e:
    st.error(f"تعذّرت قراءة الملف: {e}"); st.stop()

if X is None:
    st.info("ارفع ملفًا، أو اختر «مشهد تجريبي» من القائمة الجانبية."); st.stop()

m = train(train_on)
if X.shape[2] != m["bands"]:
    st.error(f"النموذج يحتاج إلى {m['bands']} حزمة، والملف يحتوي على {X.shape[2]}."); st.stop()
if np.array_equal(X[::50, ::50], m["ref"]):
    st.warning("هذه هي صورة التدريب نفسها، فالنتائج ستكون متفائلة ولا تصلح للتقييم.")

H, W = X.shape[:2]
F = m["proj"](X.reshape(-1, X.shape[2]))
score = m["km"].transform(F).min(1, keepdims=True)
preds = {"A": m["rf_a"].predict(F).reshape(H, W),
         "B": m["rf_b"].predict(np.hstack([F, score])).reshape(H, W)}
cmap = ListedColormap(["black"] + COLORS)
def paint(a):
    return np.select([a == c for c in CLASSES], [1, 2, 3], 0)
legend = [Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)]

st.header("١. فحص البيانات")
a, b, c = st.columns(3)
a.metric("الأبعاد", f"{H} × {W}"); b.metric("عدد الحزم", X.shape[2]); c.metric("K المختار", m["k"])

st.header("٢ و٣. التدريب والضبط")
st.write(f"بكسلات التدريب: {m['n_train']} — بكسلات التحقق: {m['n_val']}")
st.bar_chart(pd.DataFrame({"F1 (thick)": list(m["tuning"].values())},
                          index=[f"K={k}" for k in m["tuning"]]), color="#f2a93b")

st.header("٤. خرائط التنبؤ")
panels = [("False color", None)]
if y is not None: panels.append(("Reference", paint(y)))
panels += [("Anomaly score", score.reshape(H, W)), ("Model A", paint(preds["A"])), ("Model B", paint(preds["B"]))]
fig, ax = plt.subplots(1, len(panels), figsize=(3.2*len(panels), 6))
for axis, (title, img) in zip(ax, panels):
    if title == "False color": axis.imshow(false_color(X))
    elif title == "Anomaly score": fig.colorbar(axis.imshow(img, cmap="inferno", vmax=np.percentile(img, 99.5)), ax=axis, shrink=.6)
    else: axis.imshow(img, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    axis.set_title(title); axis.axis("off")
fig.legend(handles=legend, loc="lower center", ncol=3)
show(fig, "maps")

st.subheader("نسبة كل فئة حسب التنبؤ (%)")
st.dataframe(pd.DataFrame({f"Model {k}": [round(100*float((p == cl).mean()), 2) for cl in CLASSES]
                           for k, p in preds.items()}, index=NAMES))

st.header("٥ و٦. تحليل الأخطاء والنتائج")
valid = None if y is None else np.isin(y, CLASSES)
if valid is None or not valid.any():
    st.info("لا توجد خريطة مرجعية في الملف، لذلك لا يمكن حساب المقاييس.")
    st.stop()
t = y[valid]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
rows = []
for axis, (name, p) in zip(ax, preds.items()):
    p = p[valid]
    cm = confusion_matrix(t, p, labels=CLASSES)
    axis.imshow(cm, cmap="YlGnBu"); axis.set_title(f"Model {name}")
    axis.set_xticks(range(3), NAMES); axis.set_yticks(range(3), NAMES)
    axis.set_xlabel("Predicted"); axis.set_ylabel("True")
    for i in range(3):
        for j in range(3):
            axis.text(j, i, cm[i, j], ha="center", color="white" if cm[i, j] > cm.max()/2 else "black")
    rows.append({"Model": name,
                 "Recall %": 100*recall_score(t == THICK, p == THICK, zero_division=0),
                 "F1 %": 100*f1_score(t == THICK, p == THICK, zero_division=0),
                 "False alarm %": 100*np.mean(p[t != THICK] == THICK) if (t != THICK).any() else 0.0})
plt.tight_layout()
res = pd.DataFrame(rows).round(2)
for col, r in zip(st.columns(2), rows):
    col.subheader(f"Model {r['Model']}")
    for k in ("Recall %", "F1 %", "False alarm %"):
        col.metric(k, f"{r[k]:.2f}")
show(fig, "confusion")
st.download_button("⬇️ تحميل جدول النتائج CSV", res.to_csv(index=False), "results.csv")
diff = res["F1 %"][1] - res["F1 %"][0]
if diff > 0: st.success(f"درجة الشذوذ حسّنت F1 بمقدار {diff:.2f} نقطة.")
else: st.warning(f"درجة الشذوذ لم تحسّن F1 (الفرق {diff:.2f} نقطة).")

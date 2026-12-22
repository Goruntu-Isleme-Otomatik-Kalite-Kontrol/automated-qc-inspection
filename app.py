from datetime import datetime, timezone
import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.cache_signature import cache_policy
from src.pipeline import (
    Inspector,
    get_nn_reference_from_config,
    get_statistical_reference_from_config,
    reference_cache_status,
)
from src.registry import hmi_categories
from src.hmi import CV_SLIDER, NN_SLIDER, inspect_for_hmi
from src.nn_detector import ResNetPatchFeatureExtractor

st.set_page_config(
    page_title="Otomatik Kalite Kontrol (v2.0.0)",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #151C2C;
        border: 1px solid #263248;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.85rem;
    }
    div[data-testid="stImage"] img {
        border: 1px solid #2D3748;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Kategoriler configs/categories.yaml'dan gelir; iki yöntemin config'i hazır olanlar listelenir
OBJECTS = {c.display_label: c.name for c in hmi_categories()}

METHODS = {
    "Hibrit Yapay Zeka (OpenCV + ResNet-18)": "nn",
    "Klasik Görüntü İşleme (CIE LAB İstatistiksel)": "cv",
}


@st.cache_resource
def get_feature_extractor() -> ResNetPatchFeatureExtractor:
    """ResNet-18 modelini bellekte bir kez yükler ve tekrar kullanır."""
    return ResNetPatchFeatureExtractor()


@st.cache_data
def load_yaml_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_reference_cache(cfg: dict) -> Path:
    """Referans önbelleğini döndürür; yoksa (veya v2.1 ayarlarıyla uyumsuzsa) train/good görüntülerinden oluşturur."""
    paths = cfg["paths"]
    cache_path = Path(paths["reference_cache"])
    model_cfg = cfg.get("model", {})
    is_nn = model_cfg.get("type") == "nn_resnet"

    # Eski config'lerde mevcut dosya kullanılır (v2.1'de imza kontrolü); `cache_policy: strict`
    # config'lerde yalnızca veri, ağırlık, ön işleme ve algoritma imzası eşleşen önbellek kabul edilir
    needs_extractor = is_nn and cache_policy(cfg) == "strict"
    usable, _ = reference_cache_status(cfg, get_feature_extractor() if needs_extractor else None)
    if usable:
        return cache_path

    stale = cache_path.exists()
    ref_dir = Path(paths["reference_dir"])
    if not ref_dir.exists():
        reason = (
            "farklı ön işleme ayarlarıyla oluşturulmuş (uyumsuz)" if stale else "bulunamadı"
        )
        raise FileNotFoundError(
            f"Referans önbellek dosyası {reason}: {cache_path}. "
            f"Oluşturmak için sağlam eğitim görüntüleri gerekli: {ref_dir}"
        )

    message = (
        f"Önbellek mevcut ayarlarla uyumsuz; `{ref_dir}` klasöründen yeniden oluşturuluyor..."
        if stale
        else f"İlk kullanım: `{ref_dir}` klasöründen referans model oluşturuluyor..."
    )
    with st.spinner(message):
        if is_nn:
            get_nn_reference_from_config(cfg, get_feature_extractor(), use_cache=False)
        else:
            get_statistical_reference_from_config(cfg, use_cache=False)
    return cache_path


def load_ground_truth_vis(
    bgr_img: np.ndarray, image_path: Path | None, category: str
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """MVTec test görüntüsü için gerçek kusur maskesini ve yeşil konturlu görselini döndürür."""
    if image_path is None:
        return None, None

    h, w = bgr_img.shape[:2]
    if category == "good":
        gt_mask = np.zeros((h, w), dtype=np.uint8)
        gt_vis = bgr_img.copy()
        return gt_mask, gt_vis

    gt_path = image_path.parent.parent.parent / "ground_truth" / category / f"{image_path.stem}_mask.png"
    if not gt_path.exists():
        return None, None

    gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt_mask is None:
        return None, None

    if gt_mask.shape[:2] != (h, w):
        gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt_mask > 127).astype(np.uint8) * 255
    gt_vis = bgr_img.copy()
    green_overlay = np.zeros_like(gt_vis)
    green_overlay[:, :] = (0, 220, 0)
    mask_bool = gt_bin > 0
    gt_vis[mask_bool] = cv2.addWeighted(gt_vis, 0.55, green_overlay, 0.45, 0)[mask_bool]

    contours, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gt_vis, contours, -1, (0, 255, 0), max(2, int(round(w / 350.0))))
    return gt_bin, gt_vis


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Tahmin maskesi ile gerçek maske arasındaki piksel IoU (%) ve Dice (%) değerlerini hesaplar."""
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0

    intersection = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    denom_dice = pred_b.sum() + gt_b.sum()

    if union == 0:
        return 100.0, 100.0

    iou = (intersection / union) * 100.0
    dice = (2.0 * intersection / denom_dice) * 100.0 if denom_dice > 0 else 0.0
    return float(iou), float(dice)


@st.cache_resource(show_spinner=False)
def get_inspector(config_path: str, _cfg: dict, config_mtime: float, cache_mtime: float) -> Inspector:
    """Config başına referansı bir kez yükler; config veya önbellek dosyası değişince yeniden yükler."""
    is_nn = _cfg.get("model", {}).get("type") == "nn_resnet"
    return Inspector(_cfg, extractor=get_feature_extractor() if is_nn else None)


def run_single_image_inspection(
    bgr_img: np.ndarray,
    cfg: dict,
    config_path: str,
    threshold_override: float,
    heatmap_alpha: float = 0.45,
) -> dict:
    """Tek bir görüntüyü benchmark ile aynı yoldan (src.pipeline.Inspector) denetler.

    Ön işleme config'teki ayarların tamamını (merkezleme, CLAHE, dönme hizalaması) kullanır;
    ısı haritası, maske ve kutular tam dönüşümle (v3) orijinal görüntüye taşınır.
    Süreler ayrı ölçülür: referans (önbellek kontrolü/yükleme), çıkarım, OOD kontrolü, görselleştirme.
    """
    t0 = time.perf_counter()
    cache_path = ensure_reference_cache(cfg)
    inspector = get_inspector(
        config_path, cfg, Path(config_path).stat().st_mtime, cache_path.stat().st_mtime
    )
    reference_ms = (time.perf_counter() - t0) * 1000.0

    output = inspect_for_hmi(bgr_img, inspector, threshold_override, heatmap_alpha)
    output["timings_ms"]["reference"] = reference_ms
    output["timings_ms"]["total"] += reference_ms
    output["latency_ms"] = output["timings_ms"]["total"]
    output["config"] = config_path
    return output


def render_inspection_block(
    title: str,
    method_tag: str,
    bgr_img: np.ndarray,
    output: dict,
    obj_key: str,
    image_label: str,
    gt_mask: np.ndarray | None,
    gt_vis: np.ndarray | None,
    selected_cat: str | None,
) -> None:
    """Tek bir denetim yönteminin durum şeridini, metriklerini, görsellerini ve kanıt indirme butonlarını çizer."""
    st.markdown(f"### {title}")

    status = output["status"]
    if status == "INVALID":
        st.warning(
            f"⚠️ **GEÇERSİZ GÖRÜNTÜ (INVALID):** Yüklenen fotoğraf `{obj_key}` kategorisine ait değil "
            f"(Yabancı alan oranı: %{output.get('defect_ratio', 0.0) * 100:.0f}). Lütfen uygun bir ürün fotoğrafı seçin."
        )
    elif status == "FAIL":
        st.error(
            f"❌ **HATALI ÜRÜN TESPİT EDİLDİ (FAIL):** Ürün yüzeyinde **{len(output['boxes'])} adet** kusurlu bölge bulundu."
        )
    else:
        st.success("✅ **KALİTE KONTROLDEN GEÇTİ (PASS):** Ürün yüzeyinde kusur tespit edilmedi.")

    has_gt = gt_mask is not None and gt_vis is not None and status != "INVALID"
    cols_metric = st.columns(5 if has_gt else 4)
    cols_metric[0].metric("Karar (Status)", status)
    cols_metric[1].metric("Tespit Edilen Kusur", f"{len(output['boxes'])} adet")
    cols_metric[2].metric("En Yüksek Skor", f"{output['max_score']:.3f}")
    cols_metric[3].metric("İşlem Süresi (toplam)", f"{output['latency_ms']:.1f} ms")
    t = output.get("timings_ms")
    if t:
        st.caption(
            f"Süre ayrıntısı: referans {t['reference']:.1f} ms · çıkarım {t['inference']:.1f} ms · "
            f"OOD kontrolü {t['ood']:.1f} ms · görselleştirme {t['render']:.1f} ms"
        )

    iou_val, dice_val = None, None
    if has_gt:
        iou_val, dice_val = compute_mask_metrics(output["pred_mask"], gt_mask)
        if selected_cat == "good":
            cols_metric[4].metric("Piksel Doğruluğu", "Sağlam Örnek" if status == "PASS" else "Yanlış Alarm")
        else:
            cols_metric[4].metric("Anlık IoU / Dice", f"%{iou_val:.1f} / %{dice_val:.1f}")

    img_cols = st.columns(4 if has_gt else 3)
    with img_cols[0]:
        st.image(
            cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB),
            caption="1. Orijinal Giriş Görüntüsü",
            use_container_width=True,
        )
    with img_cols[1]:
        st.image(
            cv2.cvtColor(output["heatmap_vis"], cv2.COLOR_BGR2RGB),
            caption="2. Anomali Isı Haritası (Heatmap)",
            use_container_width=True,
        )
        st.caption("🔵 Normal Doku  |  🟡 Sınır Bölge  |  🔴 Yüksek Anomali")
    with img_cols[2]:
        st.image(
            cv2.cvtColor(output["result_vis"], cv2.COLOR_BGR2RGB),
            caption=f"3. Nihai Karar & Kusur Konumu ({status})",
            use_container_width=True,
        )
    if has_gt:
        with img_cols[3]:
            gt_caption = (
                "4. Gerçek Maske (Sağlam Ürün - Kusur Yok)"
                if selected_cat == "good"
                else "4. Gerçek Kusur Maskesi (Ground Truth)"
            )
            st.image(
                cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB),
                caption=gt_caption,
                use_container_width=True,
            )

    # İzlenebilirlik & Kanıt Paketi İndirme
    ok, png_buf = cv2.imencode(".png", output["result_vis"])
    report_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "product_category": obj_key,
        "sample_label": image_label,
        "method": method_tag,
        "status": status,
        "defect_count": len(output["boxes"]),
        "bounding_boxes_xywh": [list(b) for b in output["boxes"]],
        "max_anomaly_score": round(output["max_score"], 4),
        "latency_ms": round(output["latency_ms"], 2),
        "timings_ms": {k: round(v, 2) for k, v in output.get("timings_ms", {}).items()},
        "coords": output.get("coords"),
        "threshold": output.get("threshold"),
        "config": output.get("config"),
        "pixel_iou_pct": round(iou_val, 2) if (iou_val is not None and selected_cat != "good") else None,
        "pixel_dice_pct": round(dice_val, 2) if (dice_val is not None and selected_cat != "good") else None,
    }
    json_bytes = json.dumps(report_payload, indent=2, ensure_ascii=False).encode("utf-8")

    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 3.6])
    if ok:
        dl_col1.download_button(
            label="📥 İşaretli Görseli İndir (.png)",
            data=png_buf.tobytes(),
            file_name=f"qc_{obj_key}_{method_tag}_{status.lower()}.png",
            mime="image/png",
            key=f"dl_img_{method_tag}_{image_label}",
        )
    dl_col2.download_button(
        label="📄 Denetim Kaydını İndir (.json)",
        data=json_bytes,
        file_name=f"qc_{obj_key}_{method_tag}_{status.lower()}.json",
        mime="application/json",
        key=f"dl_json_{method_tag}_{image_label}",
    )


# ==================== UI LAYOUT ====================
st.title("🔍 Endüstriyel Otomatik Kalite Kontrol Sistemi (v2.0.0)")
st.caption(
    "Klasik İstatistiksel Görüntü İşleme (CIE LAB) ile Hibrit Derin Öğrenme (OpenCV + ResNet-18 Patch Memory Bank) Karşılaştırmalı Denetim Platformu"
)

tab_inspect, tab_benchmark = st.tabs(
    ["🧪 Canlı Denetim & Görsel Teşhis", "📊 Benchmark Raporu (Kategori × Yöntem)"]
)

with tab_inspect:
    st.sidebar.header("⚙️ Denetim Ayarları")
    selected_obj_label = st.sidebar.selectbox("1. Ürün Kategorisi", list(OBJECTS.keys()))
    obj_key = OBJECTS[selected_obj_label]

    compare_mode = st.sidebar.checkbox("⚖️ İki Yöntemi Yan Yana Karşılaştır", value=False)

    cfg_nn_path = f"configs/{obj_key}_nn.yaml"
    cfg_cv_path = f"configs/{obj_key}_cv.yaml"
    cfg_nn = load_yaml_config(cfg_nn_path)
    cfg_cv = load_yaml_config(cfg_cv_path)

    if compare_mode:
        nn_thresh = st.sidebar.slider(
            "Hibrit AI Eşiği (anomaly_threshold)",
            min_value=NN_SLIDER[0],
            max_value=NN_SLIDER[1],
            value=float(cfg_nn["inspection"].get("anomaly_threshold", 0.50)),
            step=0.01,
        )
        cv_thresh = st.sidebar.slider(
            "Klasik CV Eşiği (std_multiplier)",
            min_value=CV_SLIDER[0],
            max_value=CV_SLIDER[1],
            value=float(cfg_cv["inspection"].get("std_multiplier", 3.1)),
            step=0.1,
        )
    else:
        selected_method_label = st.sidebar.selectbox("2. Denetim Yöntemi", list(METHODS.keys()))
        method_key = METHODS[selected_method_label]
        if method_key == "nn":
            threshold_val = st.sidebar.slider(
                "Anomali Eşik Değeri (anomaly_threshold)",
                min_value=NN_SLIDER[0],
                max_value=NN_SLIDER[1],
                value=float(cfg_nn["inspection"].get("anomaly_threshold", 0.50)),
                step=0.01,
            )
        else:
            threshold_val = st.sidebar.slider(
                "Standart Sapma Çarpanı (std_multiplier)",
                min_value=CV_SLIDER[0],
                max_value=CV_SLIDER[1],
                value=float(cfg_cv["inspection"].get("std_multiplier", 3.1)),
                step=0.1,
            )

    heatmap_alpha = st.sidebar.slider(
        "Isı Haritası Saydamlığı (Alpha)",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05,
    )

    st.sidebar.divider()
    source_mode = st.sidebar.radio(
        "3. Görüntü Kaynağı", ["MVTec Test Veri Setinden Seç", "Bilgisayardan Fotoğraf Yükle"]
    )

    bgr_image = None
    image_label = ""
    selected_file_path: Path | None = None
    selected_cat_name: str | None = None

    if source_mode == "MVTec Test Veri Setinden Seç":
        test_root = Path(cfg_nn["paths"]["test_root_dir"])
        categories = sorted([d.name for d in test_root.iterdir() if d.is_dir()]) if test_root.is_dir() else []
        if not categories:
            # Sekmenin geri kalanı (ve benchmark sekmesi) çalışmaya devam eder
            st.sidebar.warning(f"Test görüntüleri bulunamadı: `{test_root}`. Fotoğraf yükleyerek devam edebilirsiniz.")
        else:
            selected_cat_name = st.sidebar.selectbox("Test Alt Klasörü (Kusur Tipi)", categories)
            cat_dir = test_root / selected_cat_name
            image_files = sorted(list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpg")))
            selected_file_path = st.sidebar.selectbox(
                "Test Fotoğrafı", image_files, format_func=lambda p: p.name
            )
            if selected_file_path:
                bgr_image = cv2.imread(str(selected_file_path))
                image_label = f"{obj_key} / {selected_cat_name} / {selected_file_path.name}"
    else:
        uploaded_file = st.sidebar.file_uploader(
            "PNG veya JPG dosyası yükleyin", type=["png", "jpg", "jpeg"]
        )
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            image_label = uploaded_file.name

    if bgr_image is not None:
        try:
            st.subheader(f"İncelenen Örnek: `{image_label}`")
            gt_mask, gt_vis = load_ground_truth_vis(bgr_image, selected_file_path, selected_cat_name or "")

            if compare_mode:
                out_nn = run_single_image_inspection(bgr_image, cfg_nn, cfg_nn_path, nn_thresh, heatmap_alpha)
                render_inspection_block(
                    "🧠 Hibrit Yapay Zeka (OpenCV + ResNet-18 Patch Memory Bank)",
                    "nn_resnet",
                    bgr_image,
                    out_nn,
                    obj_key,
                    image_label,
                    gt_mask,
                    gt_vis,
                    selected_cat_name,
                )
                st.divider()
                out_cv = run_single_image_inspection(bgr_image, cfg_cv, cfg_cv_path, cv_thresh, heatmap_alpha)
                render_inspection_block(
                    "📐 Klasik Görüntü İşleme (CIE LAB İstatistiksel Referans)",
                    "statistical_cv",
                    bgr_image,
                    out_cv,
                    obj_key,
                    image_label,
                    gt_mask,
                    gt_vis,
                    selected_cat_name,
                )
            else:
                active_cfg = cfg_nn if method_key == "nn" else cfg_cv
                active_tag = "nn_resnet" if method_key == "nn" else "statistical_cv"
                active_title = (
                    "🧠 Hibrit Yapay Zeka (OpenCV + ResNet-18)"
                    if method_key == "nn"
                    else "📐 Klasik Görüntü İşleme (CIE LAB İstatistiksel)"
                )
                active_path = cfg_nn_path if method_key == "nn" else cfg_cv_path
                output = run_single_image_inspection(bgr_image, active_cfg, active_path, threshold_val, heatmap_alpha)
                render_inspection_block(
                    active_title,
                    active_tag,
                    bgr_image,
                    output,
                    obj_key,
                    image_label,
                    gt_mask,
                    gt_vis,
                    selected_cat_name,
                )
        except FileNotFoundError as exc:
            # Örn. eğitim görüntüleri olmadan referans önbelleği oluşturulamıyor
            st.error(f"Denetim çalıştırılamadı: {exc}")

with tab_benchmark:
    st.subheader("Klasik CV vs. Hibrit ResNet-18 Karşılaştırma Sonuçları")
    published = Path("results/benchmark_summary.csv")
    sources = {"Yayımlanmış tablo (results/benchmark_summary.csv)": published}
    for run_dir in sorted(Path("results/runs").glob("*/summary.csv"), reverse=True):
        sources[f"Sürümlü çalıştırma: {run_dir.parent.name}"] = run_dir
    source_label = st.selectbox("Sonuç kaynağı", list(sources.keys()))
    summary_path = sources[source_label]
    if summary_path != published:
        st.caption(
            "Sürümlü çalıştırma (`python -m src.evaluate --all`): koordinat sürümü, cihaz ve ortam bilgisi "
            "klasördeki `environment.json` dosyasında. v2 ve v3 IoU/Dice değerleri birbiriyle karşılaştırılmamalı."
        )

    if summary_path.exists():
        df = pd.read_csv(summary_path)
        nn_df = df[df["config"].str.endswith("_nn")]
        cv_df = df[df["config"].str.endswith("_cv")]

        avg_nn_f1 = float(nn_df["f1_pct"].mean()) if not nn_df.empty else 0.0
        avg_cv_f1 = float(cv_df["f1_pct"].mean()) if not cv_df.empty else 0.0
        f1_gain = avg_nn_f1 - avg_cv_f1
        avg_nn_fps = float(nn_df["fps"].mean()) if not nn_df.empty else 0.0
        avg_nn_iou = float(nn_df["mean_iou_pct"].mean()) if not nn_df.empty else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Ortalama Hibrit F1", f"%{avg_nn_f1:.2f}", delta=f"+{f1_gain:.2f} puan (Klasik CV'ye göre)")
        k2.metric("Ortalama Klasik CV F1", f"%{avg_cv_f1:.2f}")
        k3.metric("Ortalama Piksel IoU (Hibrit)", f"%{avg_nn_iou:.2f}")
        k4.metric("Ortalama Hibrit Hız", f"{avg_nn_fps:.1f} FPS")

        st.markdown("---")
        st.dataframe(df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**F1-Score (%) ve Piksel IoU (%) Karşılaştırması**")
            chart_df = df.set_index("config")[["f1_pct", "mean_iou_pct"]]
            chart_df.columns = ["F1-Score (%)", "Mean IoU (%)"]
            st.bar_chart(chart_df, stack=False)
        with c2:
            st.markdown("**İşlem Hızı Karşılaştırması (FPS)**")
            fps_df = df.set_index("config")[["fps"]]
            fps_df.columns = ["Throughput (FPS)"]
            st.bar_chart(fps_df)
    else:
        st.warning(
            "Henüz `results/benchmark_summary.csv` dosyası oluşturulmamış. "
            "Terminalde `python -m src.evaluate --all` komutunu çalıştırın."
        )
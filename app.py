"""Meine Stadt. Meine Idee. – draw ideas on a photo of a public place."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit_drawable_canvas as drawable_canvas

from classifier import EXPECTED_CLASSES, classify_crop, load_model, read_labels
from image_processing import (
    annotate_regions,
    composite_canvas,
    find_drawings,
    prepare_for_canvas,
    white_background_crop,
)
from project_store import (
    PROJECTS_DB,
    add_comment,
    describe_project,
    load_comments,
    load_projects,
    save_project,
    toggle_like,
)
from ui_theme import apply_app_theme, render_editor_step, render_page_header


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "keras_model.h5"
LABELS_PATH = ROOT / "model" / "labels.txt"

st.set_page_config(page_title="Meine Stadt, meine Idee", page_icon="🏙️", layout="wide")
apply_app_theme()

def photo_canvas(
    *,
    background_image: Image.Image,
    fill_color: str,
    stroke_width: int,
    stroke_color: str,
    update_streamlit: bool,
    height: int,
    width: int,
    drawing_mode: str,
    key: str,
):
    """Canvas with the uploaded photo as its Fabric background."""
    return drawable_canvas.st_canvas(
        fill_color=fill_color,
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color="#eee",
        background_image=background_image,
        update_streamlit=update_streamlit,
        height=height,
        width=width,
        drawing_mode=drawing_mode,
        initial_drawing=None,
        display_toolbar=True,
        point_display_radius=3,
        key=key,
    )


def _submit_comment(project_id: str, voter_id: str, author_key: str, body_key: str) -> None:
    try:
        add_comment(
            project_id,
            st.session_state.get(body_key, ""),
            st.session_state.get(author_key, ""),
            PROJECTS_DB,
        )
    except ValueError as exc:
        st.session_state["project_comment_error"] = str(exc)
    else:
        st.session_state[body_key] = ""
        st.session_state["project_comment_success"] = project_id


def _toggle_project_analysis(project_id: str) -> None:
    key = "project_analysis_open_id"
    if st.session_state.get(key) == project_id:
        st.session_state.pop(key, None)
    else:
        st.session_state[key] = project_id


def _project_difference_text(project: dict) -> str:
    singular = {
        "Bäume": "Baum",
        "Beete": "Beet",
        "Fahrradständer": "Fahrradständer",
        "Bänke": "Bank",
    }
    additions = []
    for label in EXPECTED_CLASSES:
        count = int(project["counts"].get(label, 0))
        if count:
            noun = label if count != 1 else singular.get(label, label)
            additions.append(f"{count} {noun}")
    if not additions:
        return "Im Entwurf wurden keine zusätzlichen Objekte erkannt."
    return "Hinzugefügt: " + " · ".join(additions)


def render_comparison(project: dict, container_key: str) -> None:
    with st.container(border=True, key=container_key):
        st.markdown('<div class="comparison-heading">Vorher-Nachher-Vergleich</div>', unsafe_allow_html=True)
        st.caption("So verändert der Vorschlag den ausgewählten Ort.")
        before_column, arrow_column, after_column = st.columns([1, 0.12, 1], vertical_alignment="center")
        with before_column:
            st.html('<span class="comparison-label">VORHER</span>')
            st.image(project["original_png"], use_container_width=True)
        with arrow_column:
            st.html('<div class="comparison-arrow" aria-hidden="true">→</div>')
        with after_column:
            st.html('<span class="comparison-label">NACHHER</span>')
            st.image(project["annotated_png"], use_container_width=True)
        st.markdown(f'<div class="comparison-card-note">{escape(_project_difference_text(project))}</div>', unsafe_allow_html=True)


def render_project_cards(projects: list[dict]) -> None:
    for row_start in range(0, len(projects), 2):
        card_columns = st.columns(2)
        for column, project in zip(card_columns, projects[row_start : row_start + 2]):
            with column:
                description_preview = project["description"].split(".", 1)[0].strip()
                # Start previews show the unboxed draft; classification outlines stay in analysis.
                image_data = b64encode(project["edited_png"]).decode("ascii")
                project_url = f"?projekt={project['id']}"
                location_label = project["location"] or "Ort nicht angegeben"
                card_html = f"""
                    <a class="city-project-card" href="{project_url}" aria-label="Projekt {escape(project['title'])} öffnen">
                      <div class="project-card-visual">
                        <img src="data:image/png;base64,{image_data}" alt="Entwurf: {escape(project['title'])}">
                        <div class="project-card-overlay">
                          <span class="project-location">📍 {escape(location_label)}</span>
                          <h3>{escape(project['title'])}</h3>
                        </div>
                        <span class="project-card-open" aria-hidden="true">↗</span>
                      </div>
                      <div class="project-card-copy">
                        <p>{escape(description_preview)}</p>
                        <span class="project-card-link">Projekt ansehen <b>→</b></span>
                      </div>
                    </a>
                """
                column.html(card_html)


def show_project_details(project: dict, voter_id: str) -> None:
    if st.button("← Zurück zum Start", key=f"back_to_projects_{project['id']}"):
        st.query_params.pop("projekt", None)
        st.session_state.pop("project_analysis_open_id", None)
        st.rerun()

    submitted_at = datetime.fromisoformat(project["created_at"]).astimezone()
    render_page_header(
        "PROJEKTDETAILS",
        project["title"],
        f'{project["location"] or "Ort nicht angegeben"} · Eingereicht am {submitted_at:%d.%m.%Y um %H:%M}',
        "🌿",
    )

    st.image(project["annotated_png"], caption="Projektbild · Entwurf", width=560)

    like_column, analysis_column = st.columns([1, 2])
    like_label = "♥ Gefällt dir nicht mehr" if project["liked_by_viewer"] else "♡ Gefällt mir"
    if like_column.button(f'{like_label} · {project["like_count"]}', key=f'detail_like_{project["id"]}'):
        toggle_like(project["id"], voter_id, PROJECTS_DB)
        st.rerun()

    analysis_is_open = st.session_state.get("project_analysis_open_id") == project["id"]
    analysis_column.button(
        "Analyse schließen" if analysis_is_open else "⌕  Analyse starten",
        key=f'open_analysis_{project["id"]}',
        use_container_width=True,
        on_click=_toggle_project_analysis,
        args=(project["id"],),
    )

    if analysis_is_open:
        st.subheader("Das wurde dem Ort hinzugefügt")
        render_comparison(project, f"detail_comparison_{project['id']}")
        st.html(
            f'<div class="project-description-strip"><span class="leaf">🌿</span>'
            f'<span><strong>{escape(_project_difference_text(project))}</strong><br>{escape(project["description"])}</span></div>'
        )
        metric_columns = st.columns(len(EXPECTED_CLASSES))
        for column, label in zip(metric_columns, EXPECTED_CLASSES):
            column.metric(label, project["counts"].get(label, 0))

    if analysis_is_open and project["items"]:
        with st.expander("Erkannte Objekte und Positionen", expanded=analysis_is_open):
            for item in project["items"]:
                st.write(
                    f'{item["number"]}. {item["label"]} · Konfidenz '
                    f'{item["confidence"]:.0%} · {item["position"]} · {item["size"]}'
                )

    st.subheader(f'Kommentare ({project["comment_count"]})')
    comments = load_comments(project["id"], PROJECTS_DB)
    if comments:
        for comment in comments:
            comment_date = datetime.fromisoformat(comment["created_at"]).astimezone()
            st.markdown(f'**{comment["author"]}** · {comment_date:%d.%m.%Y %H:%M}')
            st.write(comment["body"])
    else:
        st.caption("Noch keine Kommentare. Teile einen freundlichen und konstruktiven Gedanken.")

    error = st.session_state.pop("project_comment_error", None)
    if error:
        st.error(error)
    success_for = st.session_state.pop("project_comment_success", None)
    if success_for == project["id"]:
        st.success("Dein Kommentar wurde hinzugefügt.")

    author_key = f"comment_author_{project['id']}"
    body_key = f"comment_body_{project['id']}"
    st.text_input("Name (optional)", key=author_key, max_chars=80)
    st.text_area("Kommentar", key=body_key, max_chars=2000, height=90)
    st.button(
        "Kommentar hinzufügen",
        key=f"add_comment_{project['id']}",
        on_click=_submit_comment,
        args=(project["id"], voter_id, author_key, body_key),
    )


def show_start_page(voter_id: str) -> None:
    render_page_header(
        "GEMEINSAM GESTALTEN",
        "Projektübersicht",
        "Klicke ein Projektbild an, um seine Reaktionen und den Entwurf zu entdecken.",
        "🏙️",
    )
    projects = load_projects(PROJECTS_DB, voter_id)
    selected_id = st.query_params.get("projekt")
    if selected_id:
        selected = next((item for item in projects if item["id"] == selected_id), None)
        if selected is not None:
            show_project_details(selected, voter_id)
            return
        st.query_params.pop("projekt", None)

    if not projects:
        st.info("Es gibt noch keine Projekte. Wechsle zu „Eigene Projekte“, um einen Vorschlag einzureichen.")
        return

    location_query = st.text_input(
        "Projekte nach Ortsnamen suchen",
        placeholder="Zum Beispiel: Marktplatz oder Stadtpark",
        key="project_location_search",
    ).strip()
    if location_query:
        normalized_query = location_query.casefold()
        visible_projects = [
            project for project in projects
            if normalized_query in project["location"].casefold()
        ]
        project_word = "Projekt" if len(visible_projects) == 1 else "Projekte"
        st.caption(f'{len(visible_projects)} {project_word} für „{location_query}“')
    else:
        visible_projects = projects
        st.caption("Beliebteste Projekte" if visible_projects else "")

    if visible_projects:
        render_project_cards(visible_projects)
    elif location_query:
        st.info(f'Für „{location_query}“ wurden keine Projekte gefunden.')


if st.session_state.pop("open_projects_after_submit", False):
    st.session_state["main_navigation"] = "Start"
legacy_navigation = st.session_state.get("main_navigation")
if legacy_navigation == "Projektübersicht":
    st.session_state["main_navigation"] = "Start"
elif legacy_navigation == "Idee einreichen":
    st.session_state["main_navigation"] = "Eigene Projekte"
elif legacy_navigation == "Analyse":
    st.session_state["main_navigation"] = "Eigene Projekte"
if st.query_params.get("projekt") and "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = "Start"

with st.sidebar:
    st.html(
        "<div class='sidebar-brand'><div class='sidebar-brand-icon'>🏙️</div>"
        "<div>Meine Stadt,<br>meine Idee<small>GEMEINSAM GESTALTEN</small></div></div>"
    )
    selected_page = st.radio(
        "Navigation",
        ["Start", "Eigene Projekte"],
        key="main_navigation",
        format_func=lambda page: {
            "Start": "⌂   Start",
            "Eigene Projekte": "▥   Eigene Projekte",
        }[page],
    )

if selected_page == "Start":
    voter_id = st.session_state.setdefault("project_voter_id", uuid4().hex)
    show_start_page(voter_id)
    st.stop()

# Completely rebuilt proposal editor. The homepage above remains unchanged.
st.title("🌱 Eigene Projekte")
st.write("Lade ein Foto eines öffentlichen Ortes hoch, zeichne deine Idee ein und lass sie auswerten.")

@st.cache_resource(show_spinner="KI-Modell wird geladen …")
def cached_model(model_path: str, model_mtime_ns: int):
    return load_model(model_path)

st.subheader("1 · Foto und Ort")
image_source = st.radio("Wie möchtest du dein Bild hinzufügen?", ["Bild hochladen", "Foto aufnehmen"], horizontal=True, key="new_editor_source")
uploaded = st.file_uploader("Foto auswählen", type=["png", "jpg", "jpeg", "webp"], key="new_editor_upload") if image_source == "Bild hochladen" else st.camera_input("Foto aufnehmen", key="new_editor_camera")
location_name = st.text_input("Wo ist dieser Ort?", placeholder="Zum Beispiel: Stadtpark, Spielplatz oder Straßenname", max_chars=120, key="new_editor_location")
if uploaded is None:
    st.info("Wähle zuerst ein Foto aus oder nimm eines auf.")
    st.stop()
if not location_name.strip():
    st.info("Bitte gib den Ort an.")
try:
    original_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except (UnidentifiedImageError, OSError, ValueError):
    st.error("Die Datei konnte nicht als Bild gelesen werden.")
    st.stop()

canvas_image, canvas_width, canvas_height = prepare_for_canvas(original_image)
original_array = np.asarray(canvas_image)
st.subheader("2 · Deine Idee zeichnen")
st.caption("Markiere neue Dinge deutlich im Bild. Du kannst Farbe, Strichbreite und Werkzeug einstellen.")
tool_label = st.selectbox("Werkzeug", ["Freihand", "Rechteck", "Kreis"], key="new_editor_tool")
tool_map = {"Freihand":"freedraw", "Rechteck":"rect", "Kreis":"circle"}
col1, col2 = st.columns(2)
stroke = col1.slider("Strichbreite", 2, 35, 8, key="new_editor_stroke")
color = col2.color_picker("Farbe", "#e53935", key="new_editor_color")
if st.button("Zeichnung löschen", key="new_editor_reset"):
    st.session_state["new_editor_reset_n"] = st.session_state.get("new_editor_reset_n", 0) + 1
    st.rerun()
canvas_result = photo_canvas(
    background_image=canvas_image, fill_color="rgba(0,0,0,0)",
    stroke_width=stroke, stroke_color=color, update_streamlit=True,
    height=canvas_height, width=canvas_width, drawing_mode=tool_map[tool_label],
    key=f"rebuilt_canvas_{sha256(uploaded.getvalue()).hexdigest()[:14]}_{st.session_state.get('new_editor_reset_n',0)}",
)
if canvas_result.image_data is None:
    st.stop()
canvas_rgba = np.asarray(canvas_result.image_data, dtype=np.uint8)
try:
    composite = composite_canvas(original_array, canvas_rgba)
    boxes = find_drawings(original_array, composite)
except (ValueError, cv2.error) as exc:
    st.error(f"Zeichnung konnte nicht verarbeitet werden: {exc}")
    st.stop()
if not boxes:
    st.caption("Zeichne mindestens eine Idee ein, damit die Auswertung starten kann.")
    st.stop()

st.subheader("3 · Vorher und Nachher")
before, after = st.columns(2)
before.image(canvas_image, caption="Original", use_container_width=True)
after.image(composite, caption="Dein Entwurf", use_container_width=True)

st.subheader("4 · Erkennung und Beschreibung")
try:
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError("Modelldatei oder labels.txt fehlt im Ordner model.")
    labels = read_labels(LABELS_PATH)
    model = cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    output_shape = model.output_shape[0] if isinstance(model.output_shape, list) else model.output_shape
    if output_shape[-1] != len(EXPECTED_CLASSES):
        raise ValueError("Das Modell hat nicht die erwartete Anzahl von Klassen.")
except Exception as exc:
    st.error(f"Die KI-Auswertung kann nicht geladen werden: {exc}")
    st.stop()

results, failures = [], []
scale_x, scale_y = original_image.width/canvas_width, original_image.height/canvas_height
for number, (x,y,w,h) in enumerate(boxes, start=1):
    try:
        crop = white_background_crop(canvas_rgba, (x,y,w,h))
        label, confidence = classify_crop(model, crop, labels)
        results.append({"number":number,"label":label,"confidence":confidence,"position":f"x {round(x*scale_x)}, y {round(y*scale_y)} px","size":f"{round(w*scale_x)} × {round(h*scale_y)} px","box":(x,y,w,h),"classification_image":crop})
    except Exception as exc:
        failures.append(f"Bereich {number}: {exc}")
counts = Counter(item["label"] for item in results)
annotated = annotate_regions(composite, results)
st.image(annotated, caption="Erkannte Ergänzungen", use_container_width=True)
if counts:
    st.write("**Ergebnis nach Kategorien**")
    st.columns(len(EXPECTED_CLASSES))
    for label in EXPECTED_CLASSES:
        st.metric(label, counts.get(label,0))
    try:
        suggested_title, suggested_description = describe_project(dict(counts))
    except ValueError:
        suggested_title, suggested_description = "Stadtidee", "Ein Vorschlag zur Verbesserung dieses Ortes."
    # Add a simple, readable summary based on the model's detections.
    detail = ", ".join(f"{n} × {label}" for label,n in counts.items())
    generated_description = f"An diesem Ort ({location_name.strip()}) wurden folgende Ergänzungen vorgeschlagen: {detail}. {suggested_description}"
    st.markdown("**Automatische Beschreibung**")
    st.write(generated_description)
    st.subheader("5 · Vorschlag einreichen")
    project_title = st.text_input("Titel des Projekts", value=suggested_title, key="new_editor_title")
    if st.button("Projekt veröffentlichen", type="primary", key="new_editor_submit"):
        if not location_name.strip():
            st.error("Bitte gib den Ort an.")
        elif not results:
            st.error("Es konnte nichts erkannt werden.")
        else:
            try:
                save_project(title=project_title, description=generated_description, counts=dict(counts), items=results, original=original_image, edited=composite, annotated=annotated, database=PROJECTS_DB, location=location_name.strip())
                st.success("Dein Vorschlag wurde gespeichert!")
                st.session_state["open_projects_after_submit"] = True
                st.rerun()
            except Exception as exc:
                st.error(f"Speichern fehlgeschlagen: {exc}")
else:
    st.warning("Die markierten Bereiche konnten nicht klassifiziert werden.")
if failures:
    st.caption("Einige Bereiche konnten nicht ausgewertet werden: " + "; ".join(failures))

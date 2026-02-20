from __future__ import annotations
import os
import json
from dataclasses import dataclass, asdict
from typing import Optional, List

import pandas as pd
import streamlit as st

try:
    import yaml
except Exception:
    yaml = None

APP_TITLE = "Manual Annotation Helper!"
DEFAULT_LINK_COL = "link"
DEFAULT_LABEL_COL = "label"
DEFAULT_ID_COL   = "id"  # only if tiktok video will this be used; otherwise ignored
CHECKPOINT_SUFFIX = ".checkpoint.json"

@dataclass
class ProjectConfig:
    project_name: str = "default_project"
    csv_path: Optional[str] = None
    link_column: str = DEFAULT_LINK_COL
    label_columns: List[str] = None  # type: ignore
    prompts: List[str] = None  # type: ignore
    labels: List[str] = None  # type: ignore
    id_column: str = DEFAULT_ID_COL

    def ensure_defaults(self):
        if self.label_columns is None:
            self.label_columns = [DEFAULT_LABEL_COL]
        if self.prompts is None:
            self.prompts = []
        if self.labels is None or len(self.labels) == 0:
            self.labels = ["A", "B", "C"]

@dataclass
class Checkpoint:
    index: int = 0

# helper functions 

def load_yaml_profile(file_bytes: bytes) -> ProjectConfig:
    if yaml is None:
        return ProjectConfig()
    data = yaml.safe_load(file_bytes.decode("utf-8"))
    cfg = ProjectConfig(
        project_name=data.get("project_name", "default_project"),
        link_column=data.get("link_column", DEFAULT_LINK_COL),
        label_columns=data.get("label_columns", []),
        prompts=data.get("prompts", []),
        labels=data.get("labels", ["A", "B", "C"]),
    )
    cfg.ensure_defaults()
    return cfg


def checkpoint_path(project_name: str, csv_path: Optional[str]) -> str:
    base = project_name
    if csv_path:
        base = f"{project_name}_{os.path.basename(csv_path)}"
    return base + CHECKPOINT_SUFFIX


def load_checkpoint(project_name: str, csv_path: Optional[str]) -> Checkpoint:
    p = checkpoint_path(project_name, csv_path)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return Checkpoint(index=int(data.get("index", 0)))
        except Exception:
            return Checkpoint()
    return Checkpoint()


def save_checkpoint(project_name: str, csv_path: Optional[str], ckpt: Checkpoint) -> None:
    p = checkpoint_path(project_name, csv_path)
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(asdict(ckpt), f)
    except Exception:
        pass


def safe_write_csv(df: pd.DataFrame, out_path: str) -> None:
    tmp = out_path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_path)


def derive_output_path(in_path: str) -> str:
    root, ext = os.path.splitext(in_path)
    if ext.lower() != ".csv":
        ext = ".csv"
    return f"{root}_labeled{ext}"

# video rendering stuff
from streamlit.components.v1 import html as st_html

# prefers TikTok embedding if user provides a tiktok_id
# if external_only is True, do not attempt any embed
# update this height to 
def render_video(tiktok_id: Optional[str] = None, url: str = "", *, height: int = 700, external_only: bool = False):
    if external_only:
        st.warning("External viewing mode is ON. Use the button below to open the video in a new tab.")
        return

    style = "max-width:380px; margin:auto; border-radius:12px;"

    if tiktok_id and str(tiktok_id).strip().isdigit():
        tid = str(tiktok_id).strip()
        iframe = (
            f"<iframe src='https://www.tiktok.com/embed/v2/{tid}' "
            f"width='100%' height='{height}' allow='autoplay; encrypted-media' "
            f"allowfullscreen style='{style}'></iframe>"
        )
        st_html(iframe, height=height)
        return

    # if tiktok video but no id, try to embed anyways via url
    if "tiktok.com" in (url or ""):
        embed = (
            f"<blockquote class='tiktok-embed' cite='{url}' style='{style}'><section></section></blockquote>"
            "<script async src='https://www.tiktok.com/embed.js'></script>"
        )
        st_html(embed, height=height)
        return

    # non-tiktoks
    if not url:
        st.info("No URL available for this row.")
        return

    if any(h in url for h in ["youtube.com/watch", "youtu.be/"]) or url.lower().endswith((".mp4", ".webm", ".mov", ".m4v")):
        st.video(url)
        return

    st_html(
        f"<iframe src='{url}' width='100%' height='{height}' allow='autoplay; encrypted-media' allowfullscreen style='{style}'></iframe>",
        height=height,
    )
    st.caption("If the embed is blocked, use the button below to open in a new tab.")

# app logic stuff
def init_session():
    if "df" not in st.session_state:
        st.session_state.df = None
    if "row_index" not in st.session_state:
        st.session_state.row_index = 0
    if "source_mode" not in st.session_state:
        st.session_state.source_mode = None
    if "save_path" not in st.session_state:
        st.session_state.save_path = None
    if "cfg" not in st.session_state:
        st.session_state.cfg = ProjectConfig()
    if "external_mode" not in st.session_state:
        st.session_state.external_mode = False

def load_dataframe(csv_path: Optional[str], uploaded_csv) -> Optional[pd.DataFrame]:
    if csv_path:
        df = pd.read_csv(csv_path)
        st.session_state.source_mode = "path"
        st.session_state.save_path = derive_output_path(csv_path)
        return df
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        st.session_state.source_mode = "upload"
        st.session_state.save_path = None
        return df
    return None

def ensure_columns(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    if label_col not in df.columns:
        df[label_col] = ""
    return df

def first_unlabeled_index(df: pd.DataFrame, label_cols: List[str]) -> int:
    for col in label_cols:
        if df[col].isna().all() or (df[col] == "").all():
            return 0
        else:
            return int(df.index[(df[col].isna()) | (df[col] == "")][0])


def next_unlabeled_index(df: pd.DataFrame, label_cols: List[str], start_idx: int) -> Optional[int]:
    mask = df[label_cols].isna().all(axis=1) | (df[label_cols] == "").all(axis=1)
    later = mask[mask.index > start_idx]
    true_indices = later.index[later]
    if len(true_indices) > 0:
        return int(true_indices[0])
    return None

def persist(df: pd.DataFrame):
    if st.session_state.source_mode == "path" and st.session_state.save_path:
        safe_write_csv(df, st.session_state.save_path)

def apply_label(label: str, col_idx: int):
    df = st.session_state.df
    cfg = st.session_state.cfg
    i = st.session_state.row_index
    if df is None or not (0 <= i < len(df)):
        return
    # Apply label to only the specific column
    df.at[i, cfg.label_columns[col_idx]] = label
    persist(df)
    
    # Check if all columns are filled for this row
    all_filled = all(
        pd.notna(df.at[i, col]) and df.at[i, col] != "" 
        for col in cfg.label_columns
    )
    
    if all_filled:
        # All columns filled, move to next unlabeled row
        next_idx = next_unlabeled_index(df, cfg.label_columns, i)
        if next_idx is None:
            save_checkpoint(cfg.project_name, cfg.csv_path if st.session_state.source_mode == "path" else None, Checkpoint(index=i))
            st.success("All rows are labeled. 🎉")
            return
        st.session_state.row_index = next_idx
        save_checkpoint(cfg.project_name, cfg.csv_path if st.session_state.source_mode == "path" else None, Checkpoint(index=next_idx))
    
    st.rerun()

def reset_row_labels():
    df = st.session_state.df
    cfg = st.session_state.cfg
    i = st.session_state.row_index
    if df is None:
        return
    for col in cfg.label_columns:
        df.at[i, col] = ""
    persist(df)

def undo_last_annotation():
    df = st.session_state.df
    cfg = st.session_state.cfg
    i = st.session_state.row_index
    if df is None or i <= 0:
        return
    # Go to previous row
    prev_idx = max(0, i - 1)
    st.session_state.row_index = prev_idx
    # Clear labels for that previous row
    for col in cfg.label_columns:
        df.at[prev_idx, col] = ""
    persist(df)

def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎛️", layout="wide")
    init_session()

    with st.sidebar:
        st.header("Project Settings")
        yaml_file = st.file_uploader("YAML profile (optional)", type=["yaml","yml"])
        if yaml_file is not None:
            cfg = load_yaml_profile(yaml_file.getvalue())
        else:
            cfg = ProjectConfig()
            cfg.ensure_defaults()

        cfg.project_name = st.text_input("Project name", value=cfg.project_name)
        cfg.link_column  = st.text_input("Link column", value=cfg.link_column)
        cfg.id_column    = st.text_input("ID column (TikTok nueric ID)", value=cfg.id_column)
        label_columns_text = st.text_input("Label columns (comma-separated)", value=", ".join(cfg.label_columns))
        
        cfg.label_columns = [x.strip() for x in label_columns_text.split(",") if x.strip()]

        prompts_text = st.text_area("Prompts (comma-separated)", value=", ".join(cfg.prompts))
        prompts = [x.strip() for x in prompts_text.split(",") if x.strip()]
        if prompts:
            cfg.prompts = prompts

        labels_text = st.text_area("Labels (comma-separated)", value=", ".join(cfg.labels))
        labels = [x.strip() for x in labels_text.split(",") if x.strip()]
        if labels:
            cfg.labels = labels
        st.session_state.cfg = cfg

        st.subheader("Data Source")
        csv_path = st.text_input("CSV file path (local)", value="", placeholder="/path/to/videos.csv")
        uploaded_csv = st.file_uploader("…or upload CSV", type=["csv"])

        st.checkbox("Prefer external viewing (no embeds)", value=st.session_state.external_mode, key="external_mode")

        if st.button("Load / Reload CSV", type="primary"):
            try:
                df = load_dataframe(csv_path, uploaded_csv)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                df = None
            if df is not None:
                if cfg.link_column not in df.columns and cfg.id_column not in df.columns:
                    st.error(f"Neither link column '{cfg.link_column}' nor ID column '{cfg.id_column}' found. Columns: {list(df.columns)}")
                else:
                    for label_col in cfg.label_columns:
                        df = ensure_columns(df, label_col)
                    st.session_state.df = df
                    cfg.csv_path = csv_path or None
                    ckpt = load_checkpoint(cfg.project_name, cfg.csv_path if st.session_state.source_mode == "path" else None)
                    start = first_unlabeled_index(df, cfg.label_columns)
                    if 0 <= ckpt.index < len(df):
                        if df.loc[ckpt.index, cfg.label_columns].isna().all() or (df.loc[ckpt.index, cfg.label_columns] == "").all():
                            start = ckpt.index
                        else:
                            nu = next_unlabeled_index(df, cfg.label_columns, ckpt.index)
                            if nu is not None:
                                start = nu
                    st.session_state.row_index = start
                    st.success("CSV loaded.")
                    st.rerun()

        st.markdown("---")
        if st.button("Reset checkpoint"):
            save_checkpoint(cfg.project_name, csv_path or None, Checkpoint(index=0))
            st.session_state.row_index = 0
            st.info("Checkpoint reset to 0.")

    df = st.session_state.df
    cfg = st.session_state.cfg

    if df is None:
        st.info("Load a CSV from the sidebar to begin.")
        st.stop()

    i = max(0, min(int(st.session_state.row_index), len(df) - 1))
    st.session_state.row_index = i

    tiktok_id = None
    if cfg.id_column in df.columns and pd.notna(df.at[i, cfg.id_column]):
        tiktok_id = str(df.at[i, cfg.id_column]).strip()

    url = str(df.at[i, cfg.link_column]) if (cfg.link_column in df.columns and pd.notna(df.at[i, cfg.link_column])) else ""

    description = ""
    if "video_description" in df.columns and pd.notna(df.at[i, "video_description"]):
        description = str(df.at[i, "video_description"])

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown(f"**Row:** {i+1} / {len(df)}  •  **Label columns:** `{', '.join(cfg.label_columns)}`   •  **TikTok ID:** {tiktok_id}")

        render_video(tiktok_id=tiktok_id, url=url, external_only=st.session_state.external_mode)

        open_col1, open_col2 = st.columns(2)
        if url:
            if open_col1.button("Open URL in new tab"):
                st.markdown(f"<script>window.open('{url}', '_blank')</script>", unsafe_allow_html=True)
        if tiktok_id:
            tt_url = f"https://www.tiktok.com/video/{tiktok_id}"
            if open_col2.button("Open on TikTok"):
                st.markdown(f"<script>window.open('{tt_url}', '_blank')</script>", unsafe_allow_html=True)

    with right:
        
        if description:
            st.markdown("**Description:**")
            st.write(description)
        
        if cfg.prompts:
            for i, prompt in enumerate(cfg.prompts):
                current_value = df.at[st.session_state.row_index, cfg.label_columns[i]] if pd.notna(df.at[st.session_state.row_index, cfg.label_columns[i]]) else ""
                status = f" ✓ ({current_value})" if current_value else " ☐"
                st.markdown(f"{i+1}. {prompt}{status}")
                cols = st.columns(2)
                for k, lab in enumerate(cfg.labels):
                    is_selected = lab == current_value
                    if is_selected:
                        cols[k % 2].markdown(
                            f"<button style='width: 100%; padding: 6px; background-color: #1f77e8; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 16px;'>{lab}</button>",
                            unsafe_allow_html=True
                        )
                    else:
                        if cols[k % 2].button(lab, key=f"label_{i}_btn_{k}", use_container_width=True):
                            apply_label(lab, i)

        nav1, nav2, nav3 = st.columns(3)
        # if nav1.button("⟸ Prev", disabled=(i <= 0)):
        #     reset_row_labels()
        #     st.session_state.row_index = max(0, i - 1)
        #     st.rerun()
        if nav2.button("Skip ➜"):
            nu = next_unlabeled_index(df, cfg.label_columns, i)
            if nu is None:
                st.success("No more unlabeled rows after this one.")
            else:
                st.session_state.row_index = nu
                save_checkpoint(cfg.project_name, cfg.csv_path if st.session_state.source_mode == "path" else None, Checkpoint(index=nu))
                st.rerun()
        if nav3.button("Undo last"):
            undo_last_annotation()
            st.rerun()

        st.markdown("---")
        if st.session_state.source_mode == "path" and st.session_state.save_path:
            if st.button("Force Save to Disk"):
                persist(df)
                st.success(f"Saved to {st.session_state.save_path}")
        else:
            st.download_button(
                label="Download labeled CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="labeled.csv",
                mime="text/csv",
            )

if __name__ == "__main__":
    main()

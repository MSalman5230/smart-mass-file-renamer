import streamlit as st
import pandas as pd
import os
from renamer_logic import RenamerLogic

st.set_page_config(page_title="Smart Mass File Renamer", layout="wide")

st.title("📂 Smart Mass File Renamer")

# Sidebar Configuration
st.sidebar.header("Configuration")
base_url = st.sidebar.text_input("Ollama Host", value="http://localhost:11434")
batch_size = st.sidebar.number_input("Batch Size", min_value=1, max_value=50, value=10, step=1)
model_name = st.sidebar.text_input("Model Name", value="gemma3")

# Main Input
col1, col2 = st.columns(2)
with col1:
    target_dir = st.text_input("Target Directory", placeholder="C:/path/to/files")
with col2:
    prompt = st.text_area("Renaming Instruction", placeholder="e.g. Rename these to indicate they are holiday photos from 2023")

if 'renamer' not in st.session_state:
    st.session_state.renamer = None

if 'file_data' not in st.session_state:
    st.session_state.file_data = pd.DataFrame(columns=["Original Name", "Suggested Name"])

def load_files():
    if not target_dir or not os.path.isdir(target_dir):
        st.error("Please enter a valid directory.")
        return
    
    logic = RenamerLogic(base_url)
    # logic.client = ollama.Client(host=base_url) 
    # Actually, let's update the logic class to accept model name in generate call
    # For now, we will hot-patch the client in the logic instance if needed or just re-instantiate.
    
    files = logic.get_files(target_dir)
    if not files:
        st.warning("No files found in directory.")
        return

    # Initial dataframe
    df = pd.DataFrame({"Original Name": files, "Suggested Name": files}) 
    st.session_state.file_data = df
    st.success(f"Loaded {len(files)} files.")

def generate_suggestions():
    if st.session_state.file_data.empty:
        st.warning("Load files first.")
        return
    
    original_files = st.session_state.file_data["Original Name"].tolist()
    
    with st.spinner(f"Generating names for {len(original_files)} files (Batch size: {batch_size})..."):
        logic = RenamerLogic(base_url)
        # Pass the model name from the sidebar
        results = logic.generate_new_names(original_files, prompt, batch_size, model=model_name)
    # Update dataframe
    new_data = []
    for orig in original_files:
        new_data.append({"Original Name": orig, "Suggested Name": results.get(orig, orig)})
    
    st.session_state.file_data = pd.DataFrame(new_data)
    st.success("Suggestions generated!")

# Buttons
btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])

with btn_col1:
    if st.button("Load Files"):
        load_files()

with btn_col2:
    if st.button("Generate Suggestions"):
        generate_suggestions()

# Data Editor
st.divider()
st.subheader("Preview & Edit")

edited_df = st.data_editor(
    st.session_state.file_data,
    width="stretch",
    column_config={
        "Original Name": st.column_config.TextColumn(disabled=True),
        "Suggested Name": st.column_config.TextColumn("Suggested Name (Editable)")
    }
)

# Apply
if st.button("Apply Renames"):
    if edited_df.empty:
        st.warning("No data to apply.")
    else:
        mapping = dict(zip(edited_df["Original Name"], edited_df["Suggested Name"]))
        logic = RenamerLogic(base_url)
        results = logic.rename_files(target_dir, mapping)
        
        st.write("### Results")
        result_df = pd.DataFrame(results, columns=["Original", "New", "Status"])
        st.dataframe(result_df)
        
        # specific logic to reload? 
        # Ideally we clear the state or reload the dir
        if st.button("Reload Directory"):
             load_files()

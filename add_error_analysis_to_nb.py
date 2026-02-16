import nbformat as nbf
import os

nb_path = 'notebooks/israeli_experiment_categorized.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Define new cells
md_cell = nbf.v4.new_markdown_cell("""
## 🕵️‍♂️ 5. Error Analysis (The "Mistake Report")

In this section, we zoom in on the specific cases where the **Advanced Agent** failed. We categorize these failures to understand how to improve the system.

Common error types:
- **False Positive**: Matched a "Made-up" entity to a real one.
- **Missed Match**: Failed to find a real entity despite it being in the DB.
- **Ambiguity**: Got confused between two similar entities.
""")

code_cell = nbf.v4.new_code_cell("""
# Filter for mistakes made by the Advanced Agent
mistakes = results_df[
    (results_df['method'] == 'Advanced Agent') & 
    (results_df['is_correct'] == False)
].copy()

if not mistakes.empty:
    # Add true name for context
    id_to_name = master_df.set_index('id')['name'].to_dict()
    mistakes['True Name'] = mistakes['true_id'].map(lambda x: id_to_name.get(x, \"🆕 (NEW Entity)\"))
    
    print(f\"⚠️ Found {len(mistakes)} mistakes by the Advanced Agent.\")
    
    # Select columns for readability
    report = mistakes[['category', 'input', 'True Name', 'pred_id', 'time_ms']]
    report.columns = ['Category', 'Dirty Input', 'Master Name (Truth)', 'Agent Prediction (ID)', 'Latency (ms)']
    
    display(report)
else:
    print(\"🏆 PERFECT! The Advanced Agent made zero mistakes in this run.\")
""")

# Append cells
nb.cells.extend([md_cell, code_cell])

# Save back
with open(nb_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Successfully added Error Analysis section to {nb_path}")

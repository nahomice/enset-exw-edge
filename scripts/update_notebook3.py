import json
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

nb_path = Path("c:/Users/Nahom W/Desktop/project/Research/enset-exw-edge/notebooks/03_results_figures.ipynb")
nb = nbformat.read(nb_path, as_version=4)

# Create the new markdown cell for multi-model benchmark
md_source = """## 0. Edge Architecture Benchmark & Comparison Suite (`results/models_comparison`)

We evaluated 6 model architectures on our enset dataset under FPGA hardware and mobile INT8 constraints:
- **`nano`**: ultra-lightweight variant (~14k params, width 0.5) for extreme resource constraints
- **`small`**: balanced compact variant (~29k params, width 0.75) with highest appearance shift robustness
- **`base`**: standard baseline (~50k params, width 1.0)
- **`wide`**: capacity-boosted variant (~107k params, width 1.5)
- **`k5`**: 5×5 depthwise separable convolutions (~54k params) for wide spatial venation context
- **`deep`**: 5-stage architecture with feature refinement stage (~71k params)"""

code_source = """# Load multi-model benchmark results
comparison_file = REPO_ROOT / 'results/models_comparison/comparison_summary.json'
if comparison_file.exists():
    with open(comparison_file) as f:
        comp_data = json.load(f)
    comp_df = pd.DataFrame(comp_data)
    print("=== MULTI-MODEL EDGE BENCHMARK SUMMARY ===")
    display(comp_df[['model', 'params', 'mflops', 'int8_kb', 'epochs', 'val_acc', 'test_int8_f1', 'int8_drop_pp', 'shift_int8_f1', 'farm_auc', 'latency_ms', 'bit_exact']])
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    
    # 1. Parameter budget vs INT8 Macro-F1
    axes[0].scatter(comp_df['params'] / 1000, comp_df['test_int8_f1'], color='#2563eb', s=120, zorder=5)
    for _, r in comp_df.iterrows():
        axes[0].annotate(r['model'], (r['params'] / 1000 + 1.2, r['test_int8_f1'] - 0.2), fontsize=10, fontweight='bold')
    axes[0].axvline(200, color='#ef4444', linestyle='--', label='FPGA Budget (200k)')
    axes[0].set_title('Parameters (k) vs Test INT8 Macro-F1 (%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Parameter Count (kilo-params)')
    axes[0].set_ylabel('INT8 Test Macro-F1 (%)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # 2. In-distribution vs Domain-Shift Macro-F1
    x_indices = np.arange(len(comp_df))
    w = 0.35
    axes[1].bar(x_indices - w/2, comp_df['test_int8_f1'], width=w, label='Test (In-domain)', color='#10b981')
    axes[1].bar(x_indices + w/2, comp_df['shift_int8_f1'], width=w, label='Test Shift (Appearance)', color='#f59e0b')
    axes[1].set_xticks(x_indices)
    axes[1].set_xticklabels(comp_df['model'], fontweight='bold')
    axes[1].set_ylim(70, 100)
    axes[1].set_title('Robustness: Test vs Shift Macro-F1', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('INT8 Macro-F1 (%)')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].legend()
    
    # 3. Latency vs Models
    axes[2].bar(comp_df['model'], comp_df['latency_ms'], color='#6366f1')
    axes[2].set_title('Edge Inference Latency (ms / tile)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Milliseconds per Tile')
    axes[2].grid(True, alpha=0.3, axis='y')
    for i, lat in enumerate(comp_df['latency_ms']):
        axes[2].text(i, lat + 0.005, f"{lat:.3f} ms", ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.show()"""

new_md_cell = nbformat.v4.new_markdown_cell(md_source)
new_code_cell = nbformat.v4.new_code_cell(code_source)

# Insert after cell 1 (setup cell)
nb.cells.insert(2, new_md_cell)
nb.cells.insert(3, new_code_cell)

# Update cell 1 to use results/models_comparison/small or base if desired, or keep npy_run
# In cell 1 (index 1), let's ensure RESULTS_DIR points to small or base if preferred, or npy_run fallback
setup_cell = nb.cells[1]
setup_cell.source = setup_cell.source.replace(
    "RESULTS_DIR = REPO_ROOT / 'results/npy_run'",
    "# You can inspect any model: 'results/models_comparison/small', 'wide', 'nano', 'k5', or 'npy_run'\n"
    "RESULTS_DIR = REPO_ROOT / 'results/models_comparison/small' if (REPO_ROOT / 'results/models_comparison/small').exists() else REPO_ROOT / 'results/npy_run'"
)

# Execute the notebook
ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
repo_dir = Path("c:/Users/Nahom W/Desktop/project/Research/enset-exw-edge")
ep.preprocess(nb, {'metadata': {'path': str(repo_dir)}})

# Save executed notebook
nbformat.write(nb, nb_path)
print("Successfully executed and updated 03_results_figures.ipynb with 0 errors!")

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os

def execute_notebook(notebook_filename):
    print(f"Executing {notebook_filename}...")
    with open(notebook_filename, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    
    try:
        ep.preprocess(nb, {'metadata': {'path': os.getcwd()}})
        print("Notebook executed successfully.")
    except Exception as e:
        print(f"Error executing the notebook: {e}")
        raise e
        
    with open(notebook_filename, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook to {notebook_filename}")

if __name__ == '__main__':
    execute_notebook('churn_prediction.ipynb')

"""
utils/visualizer.py
────────────────────
Generates charts from a pandas DataFrame using natural language.

HOW IT WORKS:
  1. Describe the DataFrame to Groq (columns, dtypes, sample rows)
  2. Ask Groq to write matplotlib Python code for the requested chart
  3. Execute the generated code in a sandboxed environment
  4. Capture the matplotlib figure as a base64-encoded PNG image
  5. Return the image + the generated code (so students can inspect it!)

WHY THIS APPROACH?
  This is exactly what LIDA does under the hood — ask an LLM to write
  visualization code, then execute it. By doing it directly we avoid
  SDK dependency issues and the pipeline is fully visible and teachable.
"""

import io
import os
import base64
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — required when no display is available
import matplotlib.pyplot as plt

from utils.llm import call_groq


def generate_chart(df: pd.DataFrame, query: str) -> dict:
    """
    Generate a matplotlib chart from a DataFrame based on a natural language query.

    Parameters
    ----------
    df    : pandas DataFrame (from uploaded CSV or Excel)
    query : natural language chart request, e.g. "bar chart of sales by region"

    Returns
    -------
    {
        "image_base64" : str   — base64-encoded PNG image
        "code"         : str   — the Python code Groq generated
        "error"        : str | None
    }
    """
    # Describe the dataframe so Groq knows what it's working with
    df_info = (
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Columns: {', '.join(df.columns.tolist())}\n"
        f"Data types:\n{df.dtypes.to_string()}\n\n"
        f"First 5 rows:\n{df.head().to_string()}"
    )

    prompt = f"""You are a Python data visualization expert.

Dataset info:
{df_info}

Write Python matplotlib code to: {query}

STRICT RULES:
- The dataframe is already loaded as variable `df`
- matplotlib is already imported as `plt`
- Do NOT import pandas or load any file
- Do NOT call plt.show()
- Start with: plt.figure(figsize=(10, 6))
- End with: plt.tight_layout()
- Handle missing values with df.dropna() where needed
- Return ONLY raw Python code — no explanation, no markdown fences"""

    try:
        # Step 1: Ask Groq to write the chart code
        code = call_groq(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,   # low temperature = more deterministic code
        )

        # Step 2: Strip markdown fences if the model adds them
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0].strip()
        elif "```" in code:
            code = code.split("```")[1].split("```")[0].strip()

        # Step 3: Execute the generated code
        plt.close("all")
        exec(code, {"df": df, "plt": plt})   # sandboxed — only df and plt are available

        # Step 4: Save figure to a bytes buffer and encode as base64
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        buf.seek(0)
        image_b64 = base64.b64encode(buf.read()).decode("utf-8")
        plt.close("all")

        return {"image_base64": image_b64, "code": code, "error": None}

    except Exception as e:
        plt.close("all")
        return {"image_base64": None, "code": None, "error": str(e)}

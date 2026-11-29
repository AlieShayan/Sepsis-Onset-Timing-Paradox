#!/usr/bin/env python3
"""build_clean_supplementary_pdf.py

Builds a flawless, publication-grade LaTeX and PDF for Additional File 1 (Supplementary Material).
Ensures zero column collisions, landscape orientation for wide tables, and perfect typography.
"""
import os
import subprocess
import re
from pathlib import Path

REPO_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[1]))
SUBMISSION_DIR = Path(os.environ.get("SEPSIS_SUBMISSION_DIR", REPO_ROOT))
MD_PATH = REPO_ROOT / "manuscript" / "supplementary_material.md"
TEX_PATH = SUBMISSION_DIR / "Additional_file_1_Supplementary_Material.tex"
PDF_PATH = SUBMISSION_DIR / "Additional_file_1_Supplementary_Material.pdf"
DOCX_PATH = SUBMISSION_DIR / "Additional_file_1_Supplementary_Material.docx"

def main():
    print("1. Generating DOCX via pandoc...")
    cmd_docx = ["pandoc", str(MD_PATH), "-o", str(DOCX_PATH)]
    subprocess.check_call(cmd_docx)
    print(f"Saved DOCX to {DOCX_PATH}")

    print("2. Generating raw LaTeX via pandoc...")
    cmd = [
        "pandoc",
        str(MD_PATH),
        "-s",
        "--top-level-division=section",
        "-o", "/tmp/raw_supp.tex"
    ]
    subprocess.check_call(cmd)

    with open("/tmp/raw_supp.tex", "r", encoding="utf-8") as f:
        tex = f.read()

    print("3. Enhancing LaTeX formatting...")
    # Add packages to preamble
    packages_to_add = """
\\usepackage[margin=1in]{geometry}
\\usepackage{pdflscape}
\\usepackage{booktabs}
\\usepackage{tabularx}
\\usepackage{array}
\\usepackage{makecell}
\\usepackage{microtype}
\\usepackage{caption}
\\captionsetup{font=small,labelfont=bf}
\\DeclareUnicodeCharacter{2003}{\\hspace{1em}}
\\DeclareUnicodeCharacter{2013}{--}
\\DeclareUnicodeCharacter{2014}{---}
"""
    tex = tex.replace("\\usepackage{amsmath,amssymb}", "\\usepackage{amsmath,amssymb}" + packages_to_add)

    # Clean up unicode characters and math mode en-dashes
    tex = tex.replace("\u2003", "\\hspace{1em}")
    tex = tex.replace("D=0–15", "D=0\\text{--}15")
    tex = tex.replace("0–15", "0\\text{--}15")

    # Clean up long identifiers in table cells and lists to allow line breaking
    tex = tex.replace(
        "\\texttt{prediction\\_candidate\\_cohort}",
        "\\texttt{prediction\\_\\allowbreak candidate\\_\\allowbreak cohort}"
    )
    tex = tex.replace(
        "\\texttt{canonical\\_test\\_predictions}",
        "\\texttt{canonical\\_\\allowbreak test\\_\\allowbreak predictions}"
    )
    tex = tex.replace(
        "\\texttt{prescriptions.startdate}",
        "\\texttt{prescriptions.\\allowbreak startdate}"
    )
    tex = tex.replace(
        "\\texttt{reports/manifest/time\\_truncation\\_invariance\\_audit.json}",
        "\\texttt{reports/\\allowbreak manifest/\\allowbreak time\\_truncation\\_\\allowbreak invariance\\_\\allowbreak audit.json}"
    )

    # Header line-break enhancements for wide tables
    tex = tex.replace(")AUROC", ")\\newline AUROC")
    tex = tex.replace(")AUPRC", ")\\newline AUPRC")
    tex = tex.replace("CalibrationSlope", "Calibration\\newline Slope")
    tex = tex.replace("Score(\\(\\text{BS}", "Score\\newline (\\(\\text{BS}")
    tex = tex.replace("\\%(Uncal", "\\%\\newline (Uncal")
    tex = tex.replace("\\Delta\\text{AUROC}\\)(\\(", "\\Delta\\text{AUROC}\\)\\newline (\\(")

    # Split by longtable to identify wide tables
    parts = tex.split("\\begin{longtable}")
    new_parts = [parts[0]]

    for i, part in enumerate(parts[1:]):
        subparts = part.split("\\end{longtable}", 1)
        table_body = subparts[0]
        remainder = subparts[1] if len(subparts) > 1 else ""

        # Preceding context
        preceding = parts[i][-500:] if i < len(parts) else ""

        # Count columns
        col_count = table_body.count(">{\\raggedright") + table_body.count(">{\\centering") + table_body.count(">{\\raggedleft")

        # Determine if this table needs landscape
        is_table_s1a = "Table S1A" in preceding or "Complete Cohort Inclusion" in preceding
        is_table_s2 = "Table S2" in preceding or "Complete Model Discrimination" in preceding or "Table S2" in table_body
        is_wide = (
            col_count >= 7 or
            is_table_s1a or
            is_table_s2 or
            "Table S3A" in table_body or
            "Table S4" in table_body or
            "Table S2" in table_body or
            "Table S1" in table_body or
            "Table S1" in preceding or
            col_count == 5
        )

        if is_table_s1a:
            # Re-proportion Table S1A columns so Column 6 has 36% width
            old_s1a_cols = (
                ">{\\raggedright\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1429}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1786}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1786}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1786}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1786}}\n"
                "  >{\\raggedright\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.1429}}"
            )
            new_s1a_cols = (
                ">{\\raggedright\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.16}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.08}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.14}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.14}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.12}}\n"
                "  >{\\raggedright\\arraybackslash}p{(\\linewidth - 10\\tabcolsep) * \\real{0.36}}"
            )
            if old_s1a_cols in table_body:
                table_body = table_body.replace(old_s1a_cols, new_s1a_cols)

        if is_table_s2:
            # Re-proportion Table S2 columns so Column 1 has 15% width and numerical columns fit cleanly
            old_s2_cols = (
                ">{\\raggedright\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0741}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.0926}}"
            )
            new_s2_cols = (
                ">{\\raggedright\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.15}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.09}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.085}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.09}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.085}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.09}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.085}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.09}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.075}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.085}}\n"
                "  >{\\centering\\arraybackslash}p{(\\linewidth - 20\\tabcolsep) * \\real{0.075}}"
            )
            if old_s2_cols in table_body:
                table_body = table_body.replace(old_s2_cols, new_s2_cols)

        if is_wide:
            font_size = "\\scriptsize" if (col_count >= 7 or is_table_s1a) else "\\footnotesize"
            enhanced_table = (
                "\n\\begin{landscape}\n" +
                font_size + "\n" +
                "\\setlength{\\tabcolsep}{3pt}\n" +
                "\\renewcommand{\\arraystretch}{0.95}\n" +
                "\\begin{longtable}" + table_body + "\\end{longtable}\n" +
                "\\end{landscape}\n"
            )
        else:
            enhanced_table = (
                "\\begin{longtable}" + table_body + "\\end{longtable}"
            )

        new_parts.append(enhanced_table + remainder)

    final_tex = "".join(new_parts)

    # Write out enhanced tex
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write(final_tex)

    print(f"Saved enhanced LaTeX to {TEX_PATH}")

    # Compile with pdflatex
    print("4. Compiling PDF via pdflatex...")
    cmd1 = ["pdflatex", "-interaction=nonstopmode", "Additional_file_1_Supplementary_Material.tex"]
    subprocess.check_call(cmd1, cwd=str(SUBMISSION_DIR))
    subprocess.check_call(cmd1, cwd=str(SUBMISSION_DIR))

    print(f"Successfully generated clean PDF: {PDF_PATH}")

if __name__ == "__main__":
    main()
